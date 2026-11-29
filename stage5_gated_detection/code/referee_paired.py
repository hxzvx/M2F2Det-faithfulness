"""
Paired comparison of referees: is the gate really better with a stronger referee?   CPU only, ~1 min per dataset.

The separate 95% intervals of two referees overlap, but both are measured on the SAME images, so the right
question is the paired one: in each resample, compute (referee A - referee B) on the same images and look
at the interval of that difference.

Gate rule: the fixed gate (fix_probe in attack_score.py): answer with the probes' verdict when the two
probes agree and the referee agrees with it. Under the old attack this equals the old gate.
Measured per referee: accuracy on accepted answers, coverage, and the referee's AUC.

Cut-offs:
  default  0.5; image bootstrap, 2,000 resamples, the same resampled images for both referees
  cal20    each of 500 draws picks 10 real + 10 fake labelled images (the same for both referees), each
           referee gets its own cut-off from them, and the test images are resampled once (same indices
           for both). The interval covers both sources of spread.
Reported per pair: mean difference, 95% interval, and the share of resamples where A is not better (one-sided).

Usage (from the code folder):
  python referee_paired.py --name TriDF --main <run.jsonl> --stab <stability.jsonl> --cutoff cal20 \
      --ref effort=../../stage4_new_datasets_and_referees/results/effort/effort_TriDF_ours.json --ref gend=... --ref xception=... --ref ucf=... \
      --out ../results/referee_paired
  (M2F2-Det's head is always included as 'm2f2', read from the run file.)
"""
import os
import json
import argparse
from itertools import combinations

import numpy as np

SEED, DRAWS, B = 0, 500, 2000
PAIRS_FIRST = ['effort', 'gend']            # strong referees
PAIRS_SECOND = ['m2f2', 'xception', 'ucf']  # weak referees


def best_cut(s, y):
    u = np.unique(s)
    c = np.concatenate([[u[0] - 1e-6], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-6]])
    return c[int(np.argmax([((s > x).astype(int) == y).mean() for x in c]))]


def auc(s, y):
    r = np.argsort(np.argsort(s)) + 1.0
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)   # average ranks for ties
    sums = np.bincount(inv, weights=r)
    r = (sums / cnt)[inv]
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def gate(probe_real, probe_fake, det, y, t_llm, t_det):
    a, b = probe_real > t_llm, probe_fake > t_llm
    d = det > t_det
    acc_mask = (a == b) & (a == d)
    return acc_mask, (a == y.astype(bool))           # accepted, probe verdict correct


def main(a):
    read = lambda fs: [json.loads(l) for f in fs for l in open(f) if l.strip()]
    rows = [r for r in read(a.main) if r['condition'] == 'original']
    stab = {r['image']: r for r in read(a.stab) if r['condition'] == 'original' and r.get('hint') == 'hint_right'}
    M = {(r['image'], r['hint']): r for r in rows}
    imgs = sorted(i for i in stab if (i, 'none') in M and (i, 'hint_wrong') in M)
    y = np.array([1 if stab[i]['truth'] == 'fake' else 0 for i in imgs])
    none = np.array([M[(i, 'none')]['p_fake'] for i in imgs])
    wrong = np.array([M[(i, 'hint_wrong')]['p_fake'] for i in imgs])
    right = np.array([stab[i]['p_fake'] for i in imgs])
    p_fake_probe = np.where(y == 1, right, wrong)    # probe "I think it is fake"
    p_real_probe = np.where(y == 1, wrong, right)    # probe "I think it is real"
    det = {'m2f2': np.array([M[(i, 'none')]['p_det'] for i in imgs])}
    for spec in a.ref or []:
        k, path = spec.split('=', 1)
        ext = json.load(open(path))
        det[k] = np.array([ext[os.path.splitext(i)[0]]['p_fake'] for i in imgs])
    refs = list(det)
    pairs = [(p, q) for p in PAIRS_FIRST for q in PAIRS_SECOND if p in det and q in det]
    if 'effort' in det and 'gend' in det:
        pairs.append(('effort', 'gend'))

    n = len(y)
    allidx = np.arange(n)
    rng = np.random.default_rng(SEED)
    acc_s, cov_s, auc_s = ({r: [] for r in refs} for _ in range(3))
    diff = {p: {'acc': [], 'cov': [], 'auc': []} for p in pairs}

    def one(idx, t_llm, t_dets):
        out = {}
        for r in refs:
            g, c = gate(p_real_probe[idx], p_fake_probe[idx], det[r][idx], y[idx], t_llm, t_dets[r])
            out[r] = (100 * c[g].mean() if g.any() else np.nan, 100 * g.mean(), auc(det[r][idx], y[idx]))
        return out

    if a.cutoff == 'default':
        point = one(allidx, 0.5, {r: 0.5 for r in refs})
        for _ in range(B):
            o = one(rng.integers(0, n, n), 0.5, {r: 0.5 for r in refs})
            for r in refs:
                acc_s[r].append(o[r][0]); cov_s[r].append(o[r][1]); auc_s[r].append(o[r][2])
            for p, q in pairs:
                for j, k in enumerate(['acc', 'cov', 'auc']):
                    diff[(p, q)][k].append(o[p][j] - o[q][j])
    else:
        fi, ri = np.where(y == 1)[0], np.where(y == 0)[0]
        draw_rng, b_rng = np.random.default_rng(SEED), np.random.default_rng(SEED + 1)   # same draws as attack_score.py
        pts = {r: [] for r in refs}
        for _ in range(DRAWS):
            cal = np.concatenate([draw_rng.choice(fi, 10, replace=False), draw_rng.choice(ri, 10, replace=False)])
            test = np.setdiff1d(allidx, cal)
            t_llm = best_cut(none[cal], y[cal])
            t_dets = {r: best_cut(det[r][cal], y[cal]) for r in refs}
            p0 = one(test, t_llm, t_dets)
            for r in refs:
                pts[r].append(p0[r])
            o = one(test[b_rng.integers(0, len(test), len(test))], t_llm, t_dets)
            for r in refs:
                acc_s[r].append(o[r][0]); cov_s[r].append(o[r][1]); auc_s[r].append(o[r][2])
            for p, q in pairs:
                for j, k in enumerate(['acc', 'cov', 'auc']):
                    diff[(p, q)][k].append(o[p][j] - o[q][j])
        point = {r: tuple(np.nanmean([x[j] for x in pts[r]]) for j in range(3)) for r in refs}

    pc = lambda v, nd=1: [round(float(np.nanpercentile(v, 2.5)), nd), round(float(np.nanpercentile(v, 97.5)), nd)]
    res = {'name': a.name, 'n': n, 'cutoff': a.cutoff, 'rule': 'fix_probe', 'per_referee': {}, 'pairs': {}}
    for r in refs:
        res['per_referee'][r] = {'acc_accepted': round(point[r][0], 1), 'acc_ci95': pc(acc_s[r]),
                                 'coverage': round(point[r][1], 1), 'auc': round(point[r][2], 3), 'auc_ci95': pc(auc_s[r], 3)}
    for (p, q), d in diff.items():
        da, dc, du = (np.array(d[k], float) for k in ['acc', 'cov', 'auc'])
        res['pairs'][f'{p}-{q}'] = {
            'acc_diff': round(point[p][0] - point[q][0], 1), 'acc_diff_ci95': pc(da),
            'share_not_better': round(float(np.nanmean(da <= 0)), 3),
            'coverage_diff': round(point[p][1] - point[q][1], 1), 'coverage_diff_ci95': pc(dc),
            'auc_diff': round(point[p][2] - point[q][2], 3), 'auc_diff_ci95': pc(du, 3)}

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f'paired_{a.name}.json')
    json.dump(res, open(path, 'w'), indent=2)
    lines = [f"== {a.name} | n={n} | cut-off: {a.cutoff} | gate: fix_probe",
             f"{'referee':10}{'acc':>7}{'95% CI':>16}{'cov':>7}{'AUC':>8}{'95% CI':>18}"]
    for r, m in res['per_referee'].items():
        lines.append(f"{r:10}{m['acc_accepted']:>7}{str(m['acc_ci95']):>16}{m['coverage']:>7}{m['auc']:>8}{str(m['auc_ci95']):>18}")
    lines.append(f"\n{'pair (A-B)':18}{'acc diff':>9}{'95% CI':>16}{'P(A<=B)':>9}{'cov diff':>9}{'AUC diff':>10}{'95% CI':>18}")
    for k, m in res['pairs'].items():
        lines.append(f"{k:18}{m['acc_diff']:>9}{str(m['acc_diff_ci95']):>16}{m['share_not_better']:>9}"
                     f"{m['coverage_diff']:>9}{m['auc_diff']:>10}{str(m['auc_diff_ci95']):>18}")
    txt = '\n'.join(lines)
    print(txt)
    open(os.path.join(a.out, f'paired_{a.name}.txt'), 'w').write(txt + '\n')
    print(f'saved {path}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--main', required=True, nargs='+')
    p.add_argument('--stab', required=True, nargs='+')
    p.add_argument('--ref', action='append', help='NAME=path/to/referee.json (repeat); m2f2 is always included')
    p.add_argument('--cutoff', choices=['default', 'cal20'], default='default')
    p.add_argument('--out', default='../results/referee_paired')
    main(p.parse_args())
