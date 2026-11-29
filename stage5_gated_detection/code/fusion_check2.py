"""
Second round of fixes, all fixed in advance (choose on TriDF, confirm unchanged on Celeb-DF).   CPU, ~3 min per run.

Signals: mid = (logit pR + logit pF)/2 (hint-cancelled probe midpoint); referee logits of Effort, GenD, Xception,
UCF and the M2F2-Det head. Every referee is standardised with the mean and SD of the labelled images.
Systems (each ranks the test images; answering the top x% gives coverage x):
  REF       Effort alone                                            (baseline)
  ENS2      Effort + GenD, raw logits averaged                      (best system of the first round)
  ENS5      all five referees, standardised and averaged
  FUSE2     logistic regression on [mid, Effort, GenD], fitted on the labelled images
  FUSE5     logistic regression on [mid, ENS5]
  *-BAL     same scores, but the most confident "real" and "fake" verdicts are answered in equal numbers
Reported: AURC (lower = better) and accuracy / balanced accuracy / real-image accuracy at 30% and 40% coverage,
with the paired difference to REF and its 95% interval (500 draws, each also resampling its test images).

Usage (from the code folder):
  python fusion_check2.py --name TriDF --main <run.jsonl> --stab <stability.jsonl> --labels 10 \
      --refs effort=../../stage4_new_datasets_and_referees/results/effort/effort_TriDF_ours.json gend=../../stage4_new_datasets_and_referees/results/gend/gend_TriDF_ours.json \
             xception=../../stage4_new_datasets_and_referees/results/dfb/xception_TriDF_ours.json ucf=../../stage4_new_datasets_and_referees/results/dfb/ucf_TriDF_ours.json \
      --out ../results/fusion_check2
  (the M2F2-Det head is always added from the run file as "m2f2")
"""
import os
import json
import argparse
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression

from fusion_check import logit, best_cut, curve_stats, LEVELS

warnings.filterwarnings('ignore')
SEED, DRAWS = 0, 500


def ranked(conf, rng):
    return np.lexsort((rng.random(len(conf)), -conf))


def ranked_balanced(conf, ans, rng):
    """alternate between the most confident 'fake' and the most confident 'real' verdicts"""
    o = ranked(conf, rng)
    f, r = [i for i in o if ans[i] == 1], [i for i in o if ans[i] == 0]
    out = []
    for i in range(max(len(f), len(r))):
        if i < len(f):
            out.append(f[i])
        if i < len(r):
            out.append(r[i])
    return np.array(out)


def lr_prob(Xc, yc, Xt):
    mu, sd = Xc.mean(0), Xc.std(0) + 1e-6
    m = LogisticRegression(C=1.0).fit((Xc - mu) / sd, yc)
    return m.predict_proba((Xt - mu) / sd)[:, 1]


def one_draw(D, names, cal, test, rng):
    y, yc = D['y'][test], D['y'][cal]
    z = {k: (D[k] - D[k][cal].mean()) / (D[k][cal].std() + 1e-6) for k in names}
    ens5 = np.mean([z[k] for k in names], axis=0)
    res = {}

    def thr_system(score):
        t = best_cut(score[cal], yc)
        return (score[test] > t).astype(int), np.abs(score[test] - t)

    for name, score in [('REF', D['effort']), ('ENS2', (D['effort'] + D['gend']) / 2), ('ENS5', ens5)]:
        ans, conf = thr_system(score)
        res[name] = curve_stats(ranked(conf, rng), ans, y)
        if name != 'REF':
            res[name + '-BAL'] = curve_stats(ranked_balanced(conf, ans, rng), ans, y)
    for name, X in [('FUSE2', np.c_[D['mid'], D['effort'], D['gend']]), ('FUSE5', np.c_[D['mid'], ens5])]:
        q = lr_prob(X[cal], yc, X[test])
        ans, conf = (q > 0.5).astype(int), np.abs(q - 0.5)
        res[name] = curve_stats(ranked(conf, rng), ans, y)
        res[name + '-BAL'] = curve_stats(ranked_balanced(conf, ans, rng), ans, y)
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
    D = {'y': y, 'mid': (logit(pR) + logit(pF)) / 2, 'm2f2': logit([M[(i, 'none')]['p_det'] for i in imgs])}
    for spec in a.refs:
        k, path = spec.split('=', 1)
        J = json.load(open(path))
        D[k] = logit([J[os.path.splitext(i)[0]]['p_fake'] for i in imgs])
    names = [k.split('=')[0] for k in a.refs] + ['m2f2']
    n = len(y)
    allidx = np.arange(n)
    fi, ri = np.where(y == 1)[0], np.where(y == 0)[0]
    draw_rng, b_rng, rng = np.random.default_rng(SEED), np.random.default_rng(SEED + 1), np.random.default_rng(SEED + 7)
    per = {}
    for _ in range(DRAWS):
        cal = np.concatenate([draw_rng.choice(fi, a.labels, replace=False), draw_rng.choice(ri, a.labels, replace=False)])
        test = np.setdiff1d(allidx, cal)
        test = test[b_rng.integers(0, len(test), len(test))]
        for s, v in one_draw(D, names, cal, test, rng).items():
            per.setdefault(s, []).append(v)
    keys = list(per['REF'][0])
    res = {'name': a.name, 'n': n, 'labelled_images': 2 * a.labels, 'referees': names, 'systems': {}}
    for s in per:
        res['systems'][s] = {}
        for k in keys:
            v = np.array([d[k] for d in per[s]], float)
            e = {'mean': round(float(np.nanmean(v)), 2)}
            if s != 'REF':
                dv = v - np.array([d[k] for d in per['REF']], float)
                e['diff_vs_REF'] = round(float(np.nanmean(dv)), 2)
                e['diff_ci95'] = [round(float(np.nanpercentile(dv, 2.5)), 2), round(float(np.nanpercentile(dv, 97.5)), 2)]
            res['systems'][s][k] = e
    os.makedirs(a.out, exist_ok=True)
    tag = f'{a.name}_{2 * a.labels}labels'
    with open(os.path.join(a.out, f'fusion2_{tag}.json'), 'w') as f:
        json.dump(res, f, indent=2)
    show = ['aurc', 'acc@30', 'bal@30', 'acc@40', 'bal@40', 'real@40']
    L = [f"== {a.name} | n={n} | {2 * a.labels} labelled images | referees: {', '.join(names)} | {DRAWS} draws",
         'Mean value; for other systems also the difference to REF (Effort alone) and its 95% interval. AURC: lower is better.',
         f"{'system':11}" + ''.join(f'{k:>27}' for k in show)]
    for s in per:
        cells = []
        for k in show:
            e = res['systems'][s][k]
            cells.append(f"{e['mean']:.1f}" if s == 'REF' else f"{e['mean']:.1f} ({e['diff_vs_REF']:+.1f} [{e['diff_ci95'][0]:+.1f},{e['diff_ci95'][1]:+.1f}])")
        L.append(f'{s:11}' + ''.join(f'{c:>27}' for c in cells))
    txt = '\n'.join(L)
    print(txt + '\n')
    with open(os.path.join(a.out, f'fusion2_{tag}.txt'), 'w') as f:
        f.write(txt + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--main', required=True, nargs='+')
    p.add_argument('--stab', required=True, nargs='+')
    p.add_argument('--refs', required=True, nargs='+', help='NAME=path; must include effort= and gend=')
    p.add_argument('--labels', type=int, default=10, help='labelled images per class (10 -> 20 images)')
    p.add_argument('--out', default='../results/fusion_check2')
    main(p.parse_args())
