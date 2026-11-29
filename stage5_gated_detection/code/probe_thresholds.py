"""
Can the class collapse of the recalibrated gate be fixed?   CPU only, ~1 min per dataset.

Problem: after 20-label recalibration on TriDF / Celeb-DF, one shared explainer threshold t_llm is set from the
no-hint answers, whose p(fake) is near zero for almost every image. The threshold becomes tiny, both probes then
say "fake" for most images, and the gate accepts real images only when the referee is also wrong
(accuracy on accepted real images ~2%).

Variants, all on the same random calibration draws (k real + k fake labelled images, the rest is the test set):
  A        current gate: shared t_llm from the no-hint answers; accept if probe R = probe F = referee; answer = probe verdict
  B        per-probe thresholds: t_R from probe R's own answers, t_F from probe F's; same accept rule and answer
  C        referee-led: accept if probe R = probe F (per-probe thresholds); answer = the referee's verdict
  REF      referee alone, its most confident images at the SAME coverage as each variant (the strongest baseline)
Labels k = 10 (20 images, as in the report) and k = 25 (50 images).

Reported (mean over draws): coverage, accuracy on accepted images with a 95% interval (each draw also resamples
its test images), coverage and accuracy for each true class, precision of "fake" / "real" answers, fakes caught,
balanced selective accuracy = mean of the two class accuracies.

Usage (from the code folder): same arguments as extra_checks.py, e.g.
  python probe_thresholds.py --name TriDF --main <run.jsonl> --stab <stability.jsonl> \
      --pdet-json ../../stage4_new_datasets_and_referees/results/effort/effort_TriDF_ours.json --out ../results/probe_thresholds
"""
import os
import json
import argparse

import numpy as np

SEED, DRAWS = 0, 500
VARIANTS = ['A', 'B', 'C']


def best_cut(s, y):
    u = np.unique(s)
    c = np.concatenate([[u[0] - 1e-6], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-6]])
    return c[int(np.argmax([((s > x).astype(int) == y).mean() for x in c]))]


def topk(conf, k, rng):
    order = np.lexsort((rng.random(len(conf)), -conf))
    m = np.zeros(len(conf), bool)
    m[order[:k]] = True
    return m


def stats(mask, ans, y):
    s = {'coverage': 100 * mask.mean(),
         'acc': 100 * (ans == y)[mask].mean() if mask.any() else np.nan}
    for cls, v in [('real', 0), ('fake', 1)]:
        c = y == v
        s[f'cov_{cls}'] = 100 * mask[c].mean()
        s[f'acc_{cls}'] = 100 * (ans == y)[mask & c].mean() if (mask & c).any() else np.nan
        said = mask & (ans == v)
        s[f'prec_{cls}'] = 100 * (y[said] == v).mean() if said.any() else np.nan
    s['fakes_caught'] = 100 * (mask & (ans == 1) & (y == 1)).sum() / max(1, (y == 1).sum())
    s['bal_acc'] = np.nanmean([s['acc_real'], s['acc_fake']])
    return s


def one_draw(D, cal, test, rng, b_rng):
    y, yc = D['y'][test], D['y'][cal]
    t_shared = best_cut(D['none'][cal], yc)
    t_R, t_F = best_cut(D['pR'][cal], yc), best_cut(D['pF'][cal], yc)
    t_det = best_cut(D['pD'][cal], yc)
    det = (D['pD'][test] > t_det).astype(int)
    conf = np.abs(D['pD'][test] - t_det)
    vR_s, vF_s = (D['pR'][test] > t_shared).astype(int), (D['pF'][test] > t_shared).astype(int)
    vR, vF = (D['pR'][test] > t_R).astype(int), (D['pF'][test] > t_F).astype(int)
    rules = {'A': ((vR_s == vF_s) & (vR_s == det), vR_s),
             'B': ((vR == vF) & (vR == det), vR),
             'C': (vR == vF, det)}
    out, corr = {}, {}
    for v, (m, ans) in rules.items():
        out[v] = stats(m, ans, y)
        corr[v] = (ans == y)[m].astype(int)
        out[f'REF@{v}'] = stats(topk(conf, int(m.sum()), rng), det, y)
    boot = {v: (100 * c[b_rng.integers(0, len(c), len(c))].mean() if len(c) else np.nan) for v, c in corr.items()}
    out['_thr'] = {'t_shared': float(t_shared), 't_R': float(t_R), 't_F': float(t_F), 't_det': float(t_det)}
    return out, boot


def main(a):
    read = lambda fs: [json.loads(l) for f in fs for l in open(f) if l.strip()]
    rows = [r for r in read(a.main) if r['condition'] == 'original']
    stab = {r['image']: r for r in read(a.stab) if r['condition'] == 'original' and r.get('hint') == 'hint_right'}
    M = {(r['image'], r['hint']): r for r in rows}
    imgs = sorted(i for i in stab if (i, 'none') in M and (i, 'hint_wrong') in M)
    y = np.array([1 if stab[i]['truth'] == 'fake' else 0 for i in imgs])
    wrong = np.array([M[(i, 'hint_wrong')]['p_fake'] for i in imgs])
    right = np.array([stab[i]['p_fake'] for i in imgs])
    D = {'y': y, 'none': np.array([M[(i, 'none')]['p_fake'] for i in imgs]),
         'pF': np.where(y == 1, right, wrong),          # probe "I think it is fake"
         'pR': np.where(y == 1, wrong, right)}          # probe "I think it is real"
    if a.pdet_json:
        ext = json.load(open(a.pdet_json))
        D['pD'] = np.array([ext[os.path.splitext(i)[0]]['p_fake'] for i in imgs])
    else:
        D['pD'] = np.array([M[(i, 'none')]['p_det'] for i in imgs])
    n = len(y)
    allidx = np.arange(n)
    fi, ri = np.where(y == 1)[0], np.where(y == 0)[0]
    res = {'name': a.name, 'n': n, 'referee': a.pdet_json or 'M2F2-Det head', 'by_labels': {}}
    for k in [10, 25]:
        if k >= min(len(fi), len(ri)) - 5:
            continue
        draw_rng, b_rng, rng = np.random.default_rng(SEED), np.random.default_rng(SEED + 1), np.random.default_rng(SEED + 7)
        per, boots, thr = {}, {v: [] for v in VARIANTS}, []
        for _ in range(DRAWS):
            cal = np.concatenate([draw_rng.choice(fi, k, replace=False), draw_rng.choice(ri, k, replace=False)])
            test = np.setdiff1d(allidx, cal)
            o, b = one_draw(D, cal, test, rng, b_rng)
            thr.append(o.pop('_thr'))
            for key, s in o.items():
                per.setdefault(key, []).append(s)
            for v in VARIANTS:
                boots[v].append(b[v])
        agg = {key: {m: round(float(np.nanmean([s[m] for s in L])), 1) for m in L[0]} for key, L in per.items()}
        for v in VARIANTS:
            bb = np.array(boots[v], float)
            agg[v]['acc_ci95'] = [round(float(np.nanpercentile(bb, 2.5)), 1), round(float(np.nanpercentile(bb, 97.5)), 1)]
        agg['median_thresholds'] = {t: round(float(np.median([d[t] for d in thr])), 4) for t in thr[0]}
        res['by_labels'][str(2 * k)] = agg

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f'probe_thresholds_{a.name}.json')
    with open(path, 'w') as f:
        json.dump(res, f, indent=2)
    L = [f"== {a.name} | n={n} | referee: {res['referee']}"]
    hdr = (f"{'system':10}{'cov':>6}{'acc':>7}{'95% CI':>15}{'cov_real':>9}{'cov_fake':>9}{'acc_real':>9}{'acc_fake':>9}"
           f"{'bal_acc':>8}{'prec_fake':>10}{'prec_real':>10}{'fakes%':>8}")
    for lab, agg in res['by_labels'].items():
        L += ['', f'-- {lab} labelled images | median thresholds: {agg["median_thresholds"]}', hdr]
        for key in ['A', 'REF@A', 'B', 'REF@B', 'C', 'REF@C']:
            m = agg[key]
            L.append(f"{key:10}{m['coverage']:>6}{str(m['acc']):>7}{str(m.get('acc_ci95', '')):>15}{m['cov_real']:>9}"
                     f"{m['cov_fake']:>9}{str(m['acc_real']):>9}{str(m['acc_fake']):>9}{str(m['bal_acc']):>8}"
                     f"{str(m['prec_fake']):>10}{str(m['prec_real']):>10}{m['fakes_caught']:>8}")
    txt = '\n'.join(L)
    print(txt)
    with open(os.path.join(a.out, f'probe_thresholds_{a.name}.txt'), 'w') as f:
        f.write(txt + '\n')
    print(f'saved {path}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--main', required=True, nargs='+')
    p.add_argument('--stab', required=True, nargs='+')
    p.add_argument('--pdet-json', default=None)
    p.add_argument('--out', default='../results/probe_thresholds')
    main(p.parse_args())
