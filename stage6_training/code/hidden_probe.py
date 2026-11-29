"""
Training extension 5: does M2F2-Det KNOW more than it SAYS?  Linear probes on its hidden states.   CPU, ~2-5 min.

Uses the hidden states saved by extract_hidden.py (last position before the answer word, no hint).
Two probes per layer (standardise -> PCA 64 -> logistic regression, C = 0.1):
  truth probe     real vs fake. Compared with the model's own spoken answer p(fake) and the M2F2-Det head.
                  If the probe is much better than the spoken answer, the model's answer does not reflect what
                  its internal state encodes - a faithfulness gap between internal evidence and output.
  hint probe      will the model follow a wrong hint? Target: how far the wrong hint moves p(fake) towards the
                  wrong label, above vs below the dataset median (from the saved hint-test runs; no human labels).
                  Baseline: the spoken answer's own confidence.
Evaluation: 5-fold cross-validation (grouped by source video on DD-VQA), 2 repeats, AUC with bootstrap interval;
transfer of the DD-VQA truth probe to TriDF / Celeb-DF; learning curve (AUC vs training images) at the best layer.
Outputs (new folder): hidden_probe_results.json, hidden_probe_summary.txt, hidden_probe_layers.png

Usage (from the code folder):
  python hidden_probe.py --data DDVQA=<hidden_DDVQA.npz>=<run.jsonl>[,<run2.jsonl>] --grouped DDVQA \
      --data TriDF=<hidden_TriDF.npz>=<run.jsonl> --data CelebDF=... --out ../results/hidden_probe
"""
import os
import json
import argparse
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_common import (logit, auc, source_groups, group_folds, stratified_folds, read_jsonl, PALETTE,
                          setup_matplotlib)

warnings.filterwarnings('ignore')


def probe():
    return make_pipeline(StandardScaler(), PCA(64, random_state=0), LogisticRegression(C=0.1, max_iter=3000))


def load(spec, grouped):
    name, npz, runs = spec.split('=', 2)
    Z = np.load(npz, allow_pickle=True)
    imgs = [str(x) for x in Z['images']]
    rows = [r for r in read_jsonl(runs.split(',')) if r.get('condition', 'original') == 'original']
    M = {(os.path.basename(r['image']), r['hint']): r for r in rows}
    keep = [i for i, f in enumerate(imgs) if (f, 'none') in M and (f, 'hint_wrong') in M]
    imgs = [imgs[i] for i in keep]
    y = np.array([0 if f.startswith('5') else 1 for f in imgs])
    lN = logit([M[(f, 'none')]['p_fake'] for f in imgs])
    lW = logit([M[(f, 'hint_wrong')]['p_fake'] for f in imgs])
    shift = (lW - lN) * np.where(y == 0, 1, -1)                 # movement towards the wrong label
    D = {'name': name, 'imgs': imgs, 'y': y, 'H': Z['H'][keep].astype(np.float32), 'layers': list(Z['layers']),
         'lN': lN, 'lM': logit([M[(f, 'none')]['p_det'] for f in imgs]), 'shift': shift,
         'follow': (shift > np.median(shift)).astype(int),
         'groups': source_groups(imgs) if grouped else np.arange(len(imgs)),
         'p_check': float(np.corrcoef(Z['p_fake'][keep], 1 / (1 + np.exp(-lN)))[0, 1])}
    return D


def folds(D, t, rng):
    return group_folds(D['groups'], 5, rng) if len(np.unique(D['groups'])) < len(t) else stratified_folds(t, 5, rng)


def oof(X, t, D, repeats=2):
    s = np.zeros(len(t))
    for r in range(repeats):
        f = folds(D, t, np.random.default_rng(30 + r))
        for j in range(5):
            tr, te = np.where(f != j)[0], np.where(f == j)[0]
            s[te] += probe().fit(X[tr], t[tr]).predict_proba(X[te])[:, 1] / repeats
    return s


def boot(s, t, n=1000):
    rng = np.random.default_rng(0)
    v = [auc(s[i], t[i]) for i in (rng.integers(0, len(t), len(t)) for _ in range(n))]
    return [round(float(np.nanpercentile(v, 2.5)), 3), round(float(np.nanpercentile(v, 97.5)), 3)]


def learning_curve(X, t, D):
    out = []
    f = folds(D, t, np.random.default_rng(40))
    te = np.where(f == 0)[0]
    pool = np.where(f != 0)[0]
    rng = np.random.default_rng(41)
    for frac in [.2, .4, .6, .8, 1.0]:
        vals = []
        for _ in range(5 if frac < 1 else 1):
            tr = rng.choice(pool, min(len(pool), max(70, int(frac * len(pool)))), replace=False) if frac < 1 else pool
            if len(np.unique(t[tr])) < 2:
                continue
            m = probe().fit(X[tr], t[tr])
            vals.append([auc(m.predict_proba(X[tr])[:, 1], t[tr]), auc(m.predict_proba(X[te])[:, 1], t[te])])
        v = np.mean(vals, 0)
        out.append([len(tr), float(v[0]), float(v[1])])
    return out


def main(a):
    sets = [load(s, s.split('=')[0] in (a.grouped or [])) for s in a.data]
    R = {}
    for D in sets:
        y, L = D['y'], D['layers']
        r = {'n': len(y), 'p_fake_consistency_r': round(D['p_check'], 3),
             'spoken_answer_auc': {'auc': round(auc(D['lN'], y), 3), 'ci95': boot(D['lN'], y)},
             'm2f2_head_auc': {'auc': round(auc(D['lM'], y), 3), 'ci95': boot(D['lM'], y)},
             'hint_baseline_auc_low_confidence': round(auc(-np.abs(D['lN']), D['follow']), 3),
             'truth_probe': {}, 'hint_probe': {}}
        for li, l in enumerate(L):
            X = D['H'][:, li]
            s = oof(X, y, D)
            r['truth_probe'][int(l)] = {'auc': round(auc(s, y), 3), 'ci95': boot(s, y)}
            s = oof(X, D['follow'], D)
            r['hint_probe'][int(l)] = {'auc': round(auc(s, D['follow']), 3), 'ci95': boot(s, D['follow'])}
        best = max(r['truth_probe'], key=lambda l: r['truth_probe'][l]['auc'])
        r['best_layer_truth'] = best
        r['learning_curve_truth_best_layer'] = learning_curve(D['H'][:, L.index(best)], y, D)
        R[D['name']] = r
        print(D['name'], 'spoken', r['spoken_answer_auc']['auc'], 'best probe', best, r['truth_probe'][best]['auc'],
              flush=True)
    src = sets[0]
    for D in sets[1:]:
        res = {}
        for li, l in enumerate(src['layers']):
            m = probe().fit(src['H'][:, li], src['y'])
            X = D['H'][:, li]
            Xs = (X - X.mean(0)) / (X.std(0) + 1e-6) * src['H'][:, li].std(0) + src['H'][:, li].mean(0)
            res[int(l)] = round(auc(m.predict_proba(Xs)[:, 1], D['y']), 3)
        R[D['name']]['truth_probe_transfer_from_' + src['name']] = res
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'hidden_probe_results.json'), 'w') as f:
        json.dump(R, f, indent=2)
    Lines = ['HIDDEN-STATE PROBES: does M2F2-Det know more than it says?', '']
    for name, r in R.items():
        b = r['best_layer_truth']
        Lines += [f"{name} (n={r['n']}; saved vs re-computed p(fake) r = {r['p_fake_consistency_r']})",
                  f"  real/fake AUC: spoken answer {r['spoken_answer_auc']['auc']:.3f} {r['spoken_answer_auc']['ci95']}"
                  f" | M2F2 head {r['m2f2_head_auc']['auc']:.3f} | best truth probe (layer {b}) "
                  f"{r['truth_probe'][b]['auc']:.3f} {r['truth_probe'][b]['ci95']}",
                  '  truth probe by layer: ' + ', '.join(f"L{l} {v['auc']:.3f}" for l, v in r['truth_probe'].items()),
                  '  hint probe by layer:  ' + ', '.join(f"L{l} {v['auc']:.3f}" for l, v in r['hint_probe'].items())
                  + f"   (baseline: low spoken confidence {r['hint_baseline_auc_low_confidence']:.3f})"]
        for k, v in r.items():
            if k.startswith('truth_probe_transfer'):
                Lines.append(f'  {k}: ' + ', '.join(f'L{l} {x:.3f}' for l, x in v.items()))
        Lines.append('  learning curve (train images, train AUC, held-out AUC): '
                     + '; '.join(f'{n} {tr:.2f}/{te:.2f}' for n, tr, te in r['learning_curve_truth_best_layer']))
        Lines.append('')
    txt = '\n'.join(Lines)
    print('\n' + txt)
    with open(os.path.join(a.out, 'hidden_probe_summary.txt'), 'w') as f:
        f.write(txt + '\n')
    plt = setup_matplotlib()
    if plt is not None:
        cols = [PALETTE['navy'], PALETTE['mid'], PALETTE['slate']]
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
        for c, (name, r) in zip(cols, R.items()):
            ls = list(r['truth_probe'])
            ax[0].plot(ls, [r['truth_probe'][l]['auc'] for l in ls], color=c, lw=1.8, marker='o', ms=3, label=name)
            ax[0].axhline(r['spoken_answer_auc']['auc'], color=c, lw=1, ls='--')
            ax[1].plot(ls, [r['hint_probe'][l]['auc'] for l in ls], color=c, lw=1.8, marker='o', ms=3, label=name)
        ax[0].set(xlabel='layer', ylabel='AUC', title='Real/fake from hidden state\n(dashed: spoken answer)',
                  ylim=(.4, 1.0))
        ax[1].set(xlabel='layer', ylabel='AUC', title='Will it follow a wrong hint?', ylim=(.4, 1.0))
        ax[1].axhline(.5, color=PALETTE['greyblue'], lw=1, ls=':')
        ax[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, 'hidden_probe_layers.png'), dpi=200)
    print(f'wrote {a.out}/hidden_probe_results.json, hidden_probe_summary.txt, hidden_probe_layers.png')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', action='append', required=True, help='NAME=hidden.npz=run.jsonl[,run2.jsonl]')
    p.add_argument('--grouped', action='append', help='names of sets grouped by source video (DD-VQA)')
    p.add_argument('--out', default='../results/hidden_probe')
    main(p.parse_args())
