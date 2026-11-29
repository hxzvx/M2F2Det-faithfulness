"""
Training extension 6: a TRAINED image-only referee - a linear head on frozen CLIP ViT-L/14 embeddings
(the "universal fake detector" recipe of Ojha et al., CVPR 2023), trained on DD-VQA and tested on TriDF and
Celeb-DF next to the off-the-shelf Effort referee.   CPU, ~1-3 min.

Models (PyTorch, Adam, early stopping on a validation split of whole source-video groups):
  LIN   linear layer 768 -> 1  (the standard linear probe)
  MLP   768 -> 64 -> 1         (small non-linear head, for comparison)
Training data: the DD-VQA training-split embeddings if given (--train), tested on the untouched 144 test images;
otherwise 5-fold cross-validation on the 144 test images (grouped by source video) for the in-domain number, and a
model trained on all 144 for the transfer.
Reported: AUC with a bootstrap interval, accuracy at 0.5, Effort's AUC on the same images and the paired difference.
Also writes the new referee's scores in the same format as the Effort files (clip_probe_<NAME>.json), so it can be
used by fusion_check2.py / learned_fusion.py later.
Outputs (new folder): clip_probe_results.json, clip_probe_summary.txt, clip_probe_curves.png, clip_probe_<NAME>.json

Usage (from the code folder):
  python clip_probe.py --source DDVQA=<clip_DDVQA.npz> [--train DDVQAtrain=<clip_DDVQAtrain.npz>] \
      --target TriDF=<clip_TriDF.npz> --target CelebDF=<clip_CelebDF.npz> \
      --effort DDVQA=<effort_DDVQA.json> --effort TriDF=... --effort CelebDF=... --out ../results/clip_probe
"""
import os
import json
import argparse

import numpy as np
import torch
import torch.nn as nn

from train_common import auc, source_groups, group_folds, logit, PALETTE, setup_matplotlib

torch.set_num_threads(4)


def load(spec):
    name, path = spec.split('=', 1)
    Z = np.load(path, allow_pickle=True)
    imgs = [str(x) for x in Z['images']]
    return {'name': name, 'imgs': imgs, 'X': Z['E'].astype(np.float32),
            'y': np.array([0 if os.path.basename(f).startswith('5') else 1 for f in imgs])}


def head(kind, d):
    return nn.Linear(d, 1) if kind == 'LIN' else nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(.2),
                                                                nn.Linear(64, 1))


def train(kind, X, y, groups, seed=0, epochs=600, patience=60):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    g = rng.permutation(np.unique(groups))
    va_g = set(g[:max(1, int(round(.2 * len(g))))])
    va = np.array([x in va_g for x in groups])
    mu, sd = X[~va].mean(0), X[~va].std(0) + 1e-6
    xt, yt = torch.tensor((X[~va] - mu) / sd), torch.tensor(y[~va], dtype=torch.float32)
    xv, yv = torch.tensor((X[va] - mu) / sd), torch.tensor(y[va], dtype=torch.float32)
    net = head(kind, X.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-3)
    lossf = nn.functional.binary_cross_entropy_with_logits
    best, state, wait, curve = 1e9, None, 0, []
    for _ in range(epochs):
        net.train()
        opt.zero_grad()
        loss = lossf(net(xt).squeeze(-1), yt)
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            ot, ov = net(xt).squeeze(-1), net(xv).squeeze(-1)
            lt, lv = float(lossf(ot, yt)), float(lossf(ov, yv))
        curve.append([lt, lv, auc(ot.numpy(), y[~va]), auc(ov.numpy(), y[va])])
        if lv < best - 1e-4:
            best, wait, state = lv, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(state)
    net.eval()

    def predict(Xn, own_stats=False):
        m, s = (Xn.mean(0), Xn.std(0) + 1e-6) if own_stats else (mu, sd)
        with torch.no_grad():
            return torch.sigmoid(net(torch.tensor((Xn - m) / s)).squeeze(-1)).numpy()
    return predict, np.array(curve)


def boot_auc(s, y, s2=None, n=1000):
    rng = np.random.default_rng(0)
    v, d = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        v.append(auc(s[i], y[i]))
        if s2 is not None:
            d.append(v[-1] - auc(s2[i], y[i]))
    ci = lambda x: [round(float(np.nanpercentile(x, 2.5)), 3), round(float(np.nanpercentile(x, 97.5)), 3)]
    return ci(v), (ci(d) if s2 is not None else None)


def report(p, D, eff):
    y = D['y']
    r = {'n': len(y), 'auc': round(auc(p, y), 3), 'acc@0.5': round(100 * float(((p > .5) == y).mean()), 1)}
    e = None
    if eff is not None:
        stem = lambda f: os.path.splitext(os.path.basename(f))[0]
        if all(stem(f) in eff for f in D['imgs']):
            e = logit([eff[stem(f)]['p_fake'] for f in D['imgs']])
            r['effort_auc'] = round(auc(e, y), 3)
    r['auc_ci95'], r['minus_effort_ci95'] = boot_auc(p, y, e)
    if e is not None:
        r['minus_effort'] = round(r['auc'] - r['effort_auc'], 3)
    return r


def main(a):
    src = load(a.source)
    tr = load(a.train) if a.train else None
    targets = [load(t) for t in (a.target or [])]
    eff = {s.split('=', 1)[0]: json.load(open(s.split('=', 1)[1])) for s in (a.effort or [])}
    os.makedirs(a.out, exist_ok=True)
    R, curves, scores = {}, {}, {}
    src_groups = source_groups([os.path.basename(f) for f in src['imgs']])
    for kind in ['LIN', 'MLP']:
        R[kind] = {}
        if tr is not None:
            g = source_groups([os.path.basename(f) for f in tr['imgs']])
            predict, curves[kind] = train(kind, tr['X'], tr['y'], g)
            p_src = predict(src['X'])
            R[kind]['design'] = f"trained on {len(tr['y'])} DD-VQA training-split images; tested on the {len(src['y'])} test images"
        else:
            p_src = np.zeros(len(src['y']))
            f = group_folds(src_groups, 5, np.random.default_rng(0))
            for j in range(5):
                tri, tei = np.where(f != j)[0], np.where(f == j)[0]
                predict_j, cv = train(kind, src['X'][tri], src['y'][tri], src_groups[tri], seed=j)
                p_src[tei] = predict_j(src['X'][tei])
                if j == 0:
                    curves[kind] = cv
            predict, _ = train(kind, src['X'], src['y'], src_groups)
            R[kind]['design'] = '5-fold grouped cross-validation on the 144 DD-VQA test images; transfer model trained on all 144'
        R[kind][src['name']] = report(p_src, src, eff.get(src['name']))
        scores.setdefault(src['name'], {})[kind] = p_src
        for D in targets:
            for mode, own in [('train_stats', False), ('label_free', True)]:
                p = predict(D['X'], own)
                R[kind][f"{D['name']}_{mode}"] = report(p, D, eff.get(D['name']))
                if mode == 'label_free':
                    scores.setdefault(D['name'], {})[kind] = p
    for name, sc in scores.items():
        D = src if name == src['name'] else next(t for t in targets if t['name'] == name)
        with open(os.path.join(a.out, f'clip_probe_{name}.json'), 'w') as f:
            json.dump({os.path.splitext(os.path.basename(i))[0]: {'p_fake': float(p)} for i, p in zip(D['imgs'], sc['LIN'])}, f)
    R['epochs'] = {k: len(v) for k, v in curves.items()}
    with open(os.path.join(a.out, 'clip_probe_results.json'), 'w') as f:
        json.dump(R, f, indent=2)
    L = ['TRAINED CLIP LINEAR-PROBE REFEREE vs EFFORT (AUC, 95% bootstrap interval)', '']
    for kind in ['LIN', 'MLP']:
        L.append(f"{kind}: {R[kind]['design']}")
        for k, r in R[kind].items():
            if k == 'design':
                continue
            eff_s = (f"  Effort {r['effort_auc']:.3f}  difference {r['minus_effort']:+.3f} {r['minus_effort_ci95']}"
                     if 'effort_auc' in r else '')
            L.append(f"  {k:22} AUC {r['auc']:.3f} {r['auc_ci95']}  acc@0.5 {r['acc@0.5']:.1f}%{eff_s}")
        L.append('')
    txt = '\n'.join(L)
    print(txt)
    with open(os.path.join(a.out, 'clip_probe_summary.txt'), 'w') as f:
        f.write(txt + '\n')
    plt = setup_matplotlib()
    if plt is not None:
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
        for kind, c in [('LIN', PALETTE['navy']), ('MLP', PALETTE['mid'])]:
            cv = curves[kind]
            e = np.arange(1, len(cv) + 1)
            ax[0].plot(e, cv[:, 0], color=c, lw=1.6, label=f'{kind} train')
            ax[0].plot(e, cv[:, 1], color=c, lw=1.6, ls='--', label=f'{kind} validation')
            ax[1].plot(e, cv[:, 2], color=c, lw=1.6)
            ax[1].plot(e, cv[:, 3], color=c, lw=1.6, ls='--')
        ax[0].set(xlabel='epoch', ylabel='binary cross-entropy', title='Loss')
        ax[1].set(xlabel='epoch', ylabel='AUC', title='AUC')
        ax[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, 'clip_probe_curves.png'), dpi=200)
    print(f'wrote {a.out}/clip_probe_results.json, clip_probe_summary.txt, clip_probe_curves.png, clip_probe_<NAME>.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True, help='DDVQA=clip_DDVQA.npz (the 144 test images)')
    p.add_argument('--train', help='optional DD-VQA training split: NAME=clip_....npz')
    p.add_argument('--target', action='append')
    p.add_argument('--effort', action='append', help='NAME=effort_....json for the comparison')
    p.add_argument('--out', default='../results/clip_probe')
    main(p.parse_args())
