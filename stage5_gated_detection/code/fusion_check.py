"""
Using the probes better: hint-cancelled midpoint, probe gap, fusion with one or two referees.   CPU, ~2 min per dataset.

Signals per image (all saved already):
  pR, pF   explainer p(fake) under probe R ("...I think it is real") and probe F ("...fake")
  mid      (logit pR + logit pF) / 2   : the two hints push in opposite directions, so the midpoint cancels them
  gap      |logit pF - logit pR|       : how far one sentence moves the model (small = stable)
  ref      Effort logit;  ens = (Effort logit + GenD logit) / 2
Systems (each ranks the test images by confidence; answering the top x% gives coverage x):
  REF          Effort alone, confidence |p - t| with t set on the labelled images   <- baseline to beat
  ENS          Effort + GenD averaged
  FUSE         logistic regression on [mid, Effort] fitted on the 10 + 10 labelled images
  FUSE+S       FUSE, but images with gap <= median gap of the labelled images are ranked first
  ENS-FUSE+S   logistic regression on [mid, Effort, GenD], stable images first
Reported per system: AURC (area under the risk-coverage curve, lower = better) and, at 20/30/40/50% coverage,
accuracy, balanced accuracy (mean of real and fake accuracy) and the accuracy on each class; for every system the
paired difference to REF on the same draw (95% interval over 500 draws, each also resampling its test images).
Selection rule to avoid overfitting: choose the variant on TriDF, then check it unchanged on Celeb-DF and DD-VQA.

Usage (from the code folder):
  python fusion_check.py --name TriDF --main <run.jsonl> --stab <stability.jsonl> \
      --ref-json ../../stage4_new_datasets_and_referees/results/effort/effort_TriDF_ours.json --ref2-json ../../stage4_new_datasets_and_referees/results/gend/gend_TriDF_ours.json \
      --out ../results/fusion_check
  (without --ref-json the M2F2-Det head is the referee; without --ref2-json ENS systems are skipped)
"""
import os
import json
import argparse
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings('ignore')
SEED, DRAWS = 0, 500
LEVELS = [20, 30, 40, 50]


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def best_cut(s, y):
    u = np.unique(s)
    c = np.concatenate([[u[0] - 1e-6], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-6]])
    return c[int(np.argmax([((s > x).astype(int) == y).mean() for x in c]))]


def order_of(conf, rng, first=None):
    """indices from most to least confident; if `first` is given, those images come first"""
    keys = (rng.random(len(conf)), -conf) if first is None else (rng.random(len(conf)), -conf, ~first)
    return np.lexsort(keys)


def curve_stats(order, ans, y):
    corr = (ans == y)[order]
    n = len(y)
    out = {'aurc': 100 * float(np.mean(np.cumsum(1 - corr) / np.arange(1, n + 1)))}
    for lev in LEVELS:
        k = int(round(lev / 100 * n))
        idx = order[:k]
        yy, aa = y[idx], ans[idx]
        out[f'acc@{lev}'] = 100 * float((aa == yy).mean())
        ar = 100 * float((aa == yy)[yy == 0].mean()) if (yy == 0).any() else np.nan
        af = 100 * float((aa == yy)[yy == 1].mean()) if (yy == 1).any() else np.nan
        out[f'real@{lev}'], out[f'fake@{lev}'] = ar, af
        out[f'bal@{lev}'] = float(np.nanmean([ar, af]))
    return out


def fit_lr(X, y):
    m = LogisticRegression(C=1.0)
    m.fit(X, y)
    return m


def one_draw(D, cal, test, rng, has2):
    y, yc = D['y'][test], D['y'][cal]
    res = {}
    # REF
    t = best_cut(D['ref'][cal], yc)
    res['REF'] = curve_stats(order_of(np.abs(D['ref'][test] - t), rng), (D['ref'][test] > t).astype(int), y)
    stable_thr = np.median(D['gap'][cal])
    stable = D['gap'][test] <= stable_thr
    # FUSE / FUSE+S
    Xc, Xt = np.c_[D['mid'][cal], D['ref'][cal]], np.c_[D['mid'][test], D['ref'][test]]
    mu, sd = Xc.mean(0), Xc.std(0) + 1e-6
    q = fit_lr((Xc - mu) / sd, yc).predict_proba((Xt - mu) / sd)[:, 1]
    ans, conf = (q > 0.5).astype(int), np.abs(q - 0.5)
    res['FUSE'] = curve_stats(order_of(conf, rng), ans, y)
    res['FUSE+S'] = curve_stats(order_of(conf, rng, first=stable), ans, y)
    if has2:
        t2 = best_cut(D['ens'][cal], yc)
        res['ENS'] = curve_stats(order_of(np.abs(D['ens'][test] - t2), rng), (D['ens'][test] > t2).astype(int), y)
        Xc, Xt = np.c_[D['mid'][cal], D['ref'][cal], D['ref2'][cal]], np.c_[D['mid'][test], D['ref'][test], D['ref2'][test]]
        mu, sd = Xc.mean(0), Xc.std(0) + 1e-6
        q = fit_lr((Xc - mu) / sd, yc).predict_proba((Xt - mu) / sd)[:, 1]
        res['ENS-FUSE+S'] = curve_stats(order_of(np.abs(q - 0.5), rng, first=stable), (q > 0.5).astype(int), y)
    return res


def main(a):
    read = lambda fs: [json.loads(l) for f in fs for l in open(f) if l.strip()]
    rows = [r for r in read(a.main) if r['condition'] == 'original']
    stab = {r['image']: r for r in read(a.stab) if r['condition'] == 'original' and r.get('hint') == 'hint_right'}
    M = {(r['image'], r['hint']): r for r in rows}
    imgs = sorted(i for i in stab if (i, 'none') in M and (i, 'hint_wrong') in M)
    y = np.array([1 if stab[i]['truth'] == 'fake' else 0 for i in imgs])
    wrong = np.array([M[(i, 'hint_wrong')]['p_fake'] for i in imgs])
    right = np.array([stab[i]['p_fake'] for i in imgs])
    pF, pR = np.where(y == 1, right, wrong), np.where(y == 1, wrong, right)
    D = {'y': y, 'mid': (logit(pR) + logit(pF)) / 2, 'gap': np.abs(logit(pF) - logit(pR))}
    load = lambda f: logit([json.load(open(f))[os.path.splitext(i)[0]]['p_fake'] for i in imgs])
    D['ref'] = load(a.ref_json) if a.ref_json else logit([M[(i, 'none')]['p_det'] for i in imgs])
    has2 = bool(a.ref2_json)
    if has2:
        D['ref2'] = load(a.ref2_json)
        D['ens'] = (D['ref'] + D['ref2']) / 2
    n = len(y)
    allidx = np.arange(n)
    fi, ri = np.where(y == 1)[0], np.where(y == 0)[0]
    draw_rng, b_rng, rng = np.random.default_rng(SEED), np.random.default_rng(SEED + 1), np.random.default_rng(SEED + 7)
    per = {}
    for _ in range(DRAWS):
        cal = np.concatenate([draw_rng.choice(fi, 10, replace=False), draw_rng.choice(ri, 10, replace=False)])
        test = np.setdiff1d(allidx, cal)
        test = test[b_rng.integers(0, len(test), len(test))]          # resample the test images (interval covers both)
        for s, v in one_draw(D, cal, test, rng, has2).items():
            per.setdefault(s, []).append(v)
    systems = list(per)
    keys = list(per['REF'][0])
    res = {'name': a.name, 'n': n, 'referee': a.ref_json or 'M2F2-Det head', 'referee2': a.ref2_json, 'systems': {}}
    for s in systems:
        res['systems'][s] = {}
        for k in keys:
            v = np.array([d[k] for d in per[s]], float)
            entry = {'mean': round(float(np.nanmean(v)), 2)}
            if s != 'REF':
                dv = v - np.array([d[k] for d in per['REF']], float)
                entry['diff_vs_REF'] = round(float(np.nanmean(dv)), 2)
                entry['diff_ci95'] = [round(float(np.nanpercentile(dv, 2.5)), 2), round(float(np.nanpercentile(dv, 97.5)), 2)]
            res['systems'][s][k] = entry
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f'fusion_{a.name}.json')
    with open(path, 'w') as f:
        json.dump(res, f, indent=2)
    show = ['aurc', 'acc@30', 'bal@30', 'acc@40', 'bal@40', 'real@40']
    L = [f"== {a.name} | n={n} | referee: {res['referee']} | second referee: {a.ref2_json} | 20 labels, {DRAWS} draws",
         'Mean value, and for each system the difference to REF with its 95% interval (AURC: lower is better).',
         f"{'system':12}" + ''.join(f'{k:>27}' for k in show)]
    for s in systems:
        cells = []
        for k in show:
            e = res['systems'][s][k]
            cells.append(f"{e['mean']:.1f}" if s == 'REF' else f"{e['mean']:.1f} ({e['diff_vs_REF']:+.1f} [{e['diff_ci95'][0]:+.1f},{e['diff_ci95'][1]:+.1f}])")
        L.append(f'{s:12}' + ''.join(f'{c:>27}' for c in cells))
    txt = '\n'.join(L)
    print(txt)
    with open(os.path.join(a.out, f'fusion_{a.name}.txt'), 'w') as f:
        f.write(txt + '\n')
    print(f'saved {path}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--main', required=True, nargs='+')
    p.add_argument('--stab', required=True, nargs='+')
    p.add_argument('--ref-json', default=None)
    p.add_argument('--ref2-json', default=None)
    p.add_argument('--out', default='../results/fusion_check')
    main(p.parse_args())
