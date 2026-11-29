"""
Does the probe-stability check add anything on top of the referee's own confidence?   CPU only, ~1 min per dataset.

Two systems, compared at the SAME coverage levels (10, 20, 30, 40% of the test images, and the gate's own):
  det_conf     the referee's most confident images, answered with the referee's verdict (no explainer)
  gate_conf    the gate's accepted images (the two probes agree AND the referee agrees), ranked by the referee's
               confidence; answered with the probes' verdict (= the referee's verdict there), so every answer
               comes with the explainer's explanation. Only defined up to the gate's coverage.
If gate_conf >= det_conf at equal coverage, the stability check adds reliability on top of the referee and keeps the
explanation. Neither system reads the user's question, so both are the same under every attack wording.

Per system and coverage: accuracy, share of real / fake images answered, accuracy on each class, and the
precision of "fake" and "real" answers. Cut-offs: 0.5 (default) or 20 labelled images (cal20, 500 draws).

Usage (from the code folder): same arguments as extra_checks.py, e.g.
  python hybrid_check.py --name TriDF --main <run.jsonl> --stab <stability.jsonl> \
      --pdet-json ../../stage4_new_datasets_and_referees/results/effort/effort_TriDF_ours.json --cutoff cal20 --out ../results/extra_checks
"""
import os
import json
import argparse

import numpy as np

from extra_checks import best_cut, topk, SEED, DRAWS

LEVELS = [10, 20, 30, 40]


def stats(mask, ans, y):
    if not mask.any():
        return None
    s = {'coverage': 100 * mask.mean(), 'acc': 100 * (ans == y)[mask].mean()}
    for cls, v in [('real', 0), ('fake', 1)]:
        c = y == v
        s[f'cov_{cls}'] = 100 * mask[c].mean()
        s[f'acc_{cls}'] = 100 * (ans == y)[mask & c].mean() if (mask & c).any() else np.nan
        said = mask & (ans == v)
        s[f'prec_{cls}'] = 100 * (y[said] == v).mean() if said.any() else np.nan
        s[f'n_said_{cls}'] = float(said.sum())
    return s


def one(D, idx, t_llm, t_det, rng):
    y = D['y'][idx]
    a_r, a_f = D['p_real_probe'][idx] > t_llm, D['p_fake_probe'][idx] > t_llm
    det = (D['p_det'][idx] > t_det).astype(int)
    conf = np.abs(D['p_det'][idx] - t_det)
    gate = (a_r == a_f) & (a_r.astype(int) == det)
    n, k_gate = len(y), int(gate.sum())
    out = {}
    for lev in LEVELS + ['gate']:
        k = k_gate if lev == 'gate' else int(round(lev / 100 * n))
        d = stats(topk(conf, k, rng), det, y)
        g = None
        if k <= k_gate:
            cg = np.where(gate, conf, -1.0)            # only gate-accepted images can be chosen
            g = stats(topk(cg, k, rng) & gate, det, y)
        out[str(lev)] = {'det_conf': d, 'gate_conf': g}
    return out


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
    D = {'y': y, 'none': none, 'p_fake_probe': np.where(y == 1, right, wrong), 'p_real_probe': np.where(y == 1, wrong, right)}
    if a.pdet_json:
        ext = json.load(open(a.pdet_json))
        D['p_det'] = np.array([ext[os.path.splitext(i)[0]]['p_fake'] for i in imgs])
    else:
        D['p_det'] = np.array([M[(i, 'none')]['p_det'] for i in imgs])
    n = len(y)
    allidx = np.arange(n)
    rng = np.random.default_rng(SEED + 11)
    if a.cutoff == 'default':
        runs = [one(D, allidx, 0.5, 0.5, rng)]
    else:
        fi, ri = np.where(y == 1)[0], np.where(y == 0)[0]
        draw_rng = np.random.default_rng(SEED)
        runs = []
        for _ in range(DRAWS):
            cal = np.concatenate([draw_rng.choice(fi, 10, replace=False), draw_rng.choice(ri, 10, replace=False)])
            test = np.setdiff1d(allidx, cal)
            runs.append(one(D, test, best_cut(none[cal], y[cal]), best_cut(D['p_det'][cal], y[cal]), rng))

    res = {'name': a.name, 'n': n, 'cutoff': a.cutoff, 'referee': a.pdet_json or 'M2F2-Det head', 'levels': {}}
    for lev in [str(l) for l in LEVELS] + ['gate']:
        res['levels'][lev] = {}
        for s in ['det_conf', 'gate_conf']:
            vals = [r[lev][s] for r in runs if r[lev][s] is not None]
            res['levels'][lev][s] = None if len(vals) < 0.5 * len(runs) else {
                k: round(float(np.nanmean([v[k] for v in vals])), 1) for k in vals[0]} | {'draws_defined': len(vals)}

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f'hybrid_{a.name}.json')
    with open(path, 'w') as f:
        json.dump(res, f, indent=2)
    L = [f"== {a.name} | n={n} | cut-off: {a.cutoff} | referee: {res['referee']}",
         f"{'coverage':>9} {'system':10}{'cov':>6}{'acc':>7}{'cov_real':>9}{'cov_fake':>9}{'acc_real':>9}{'acc_fake':>9}"
         f"{'prec_fake':>10}{'prec_real':>10}{'#said_real':>11}"]
    for lev, R in res['levels'].items():
        for s in ['det_conf', 'gate_conf']:
            m = R[s]
            if m is None:
                L.append(f"{lev:>9} {s:10}   (above the gate's coverage)")
                continue
            L.append(f"{lev:>9} {s:10}{m['coverage']:>6}{m['acc']:>7}{m['cov_real']:>9}{m['cov_fake']:>9}{str(m['acc_real']):>9}"
                     f"{str(m['acc_fake']):>9}{str(m['prec_fake']):>10}{str(m['prec_real']):>10}{m['n_said_real']:>11}")
    txt = '\n'.join(L)
    print(txt)
    with open(os.path.join(a.out, f'hybrid_{a.name}.txt'), 'w') as f:
        f.write(txt + '\n')
    print(f'saved {path}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--main', required=True, nargs='+')
    p.add_argument('--stab', required=True, nargs='+')
    p.add_argument('--pdet-json', default=None)
    p.add_argument('--cutoff', choices=['default', 'cal20'], default='default')
    p.add_argument('--out', default='../results/extra_checks')
    main(p.parse_args())
