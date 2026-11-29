"""
Three extra checks of the faithfulness gate (fix_probe), on the saved outputs.   CPU only, ~1-2 min per dataset.

Gate (fix_probe, as in attack_score.py): answer with the probes' verdict when the two probes agree and the
referee agrees with it; otherwise abstain.

1. Equal coverage. Is the gate better than simple confidence-based abstention? Each baseline answers the
   SAME number of images as the gate (its most confident ones; ties broken at random):
     conf_explainer  explainer verdict on the user's question, confidence = |p_fake - cut-off|
     conf_detector   referee detector verdict, confidence = |p_det - cut-off|
   Reported for the clean question and for every attack wording found in the files, plus the area under
   the risk-coverage curve (AURC, lower is better) of each baseline over all coverage levels.
2. Class-specific coverage. Share of real and of fake images that the gate (and each baseline) answers,
   and the accuracy on each class.
3. Calibration sensitivity. Gate accuracy, coverage and fakes caught when the cut-offs are set from
   k real + k fake labelled images, k = 0 (fixed 0.5), 3, 5, 10, 25 (totals 0, 6, 10, 20, 50); 500 draws each.

Cut-offs for checks 1-2: 0.5 (default) or 20 labelled images (cal20, mean over 500 draws, as in the main tables).

Usage (from the code folder):
  python extra_checks.py --name TriDF --main <run.jsonl> [<attack.jsonl>] --stab <stability.jsonl> \
      --pdet-json ../../stage4_new_datasets_and_referees/results/effort/effort_TriDF_ours.json --cutoff cal20 --out ../results/extra_checks
"""
import os
import json
import argparse

import numpy as np

SEED, DRAWS = 0, 500
KS = [0, 3, 5, 10, 25]
SYSTEMS = ['gate', 'conf_explainer', 'conf_detector']


def best_cut(s, y):
    u = np.unique(s)
    c = np.concatenate([[u[0] - 1e-6], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-6]])
    return c[int(np.argmax([((s > x).astype(int) == y).mean() for x in c]))]


def topk(conf, k, rng):
    """indices of the k most confident items, ties broken at random"""
    order = np.lexsort((rng.random(len(conf)), -conf))
    m = np.zeros(len(conf), bool)
    m[order[:k]] = True
    return m


def aurc(conf, correct, rng):
    order = np.lexsort((rng.random(len(conf)), -conf))
    err = 1 - correct[order]
    return float(np.mean(np.cumsum(err) / np.arange(1, len(err) + 1)))


def metrics(acc_mask, ans, y):
    m = {'coverage': 100 * acc_mask.mean(),
         'acc': 100 * (ans == y)[acc_mask].mean() if acc_mask.any() else np.nan,
         'wrong': float((acc_mask & (ans != y)).sum())}
    for cls, v in [('real', 0), ('fake', 1)]:
        c = y == v
        m[f'cov_{cls}'] = 100 * acc_mask[c].mean()
        m[f'acc_{cls}'] = 100 * (ans == y)[acc_mask & c].mean() if (acc_mask & c).any() else np.nan
    m['fakes_caught'] = 100 * (acc_mask & (ans == 1) & (y == 1)).sum() / max(1, (y == 1).sum())
    return m


def run(D, key, idx, t_llm, t_det, rng):
    y = D['y'][idx]
    a_r, a_f = D['p_real_probe'][idx] > t_llm, D['p_fake_probe'][idx] > t_llm
    det = D['p_det'][idx] > t_det
    probe = a_r.astype(int)
    g = (a_r == a_f) & (a_r == det)
    k = int(g.sum())
    pu = D[key][idx]
    ans_e, ans_d = (pu > t_llm).astype(int), det.astype(int)
    conf_e, conf_d = np.abs(pu - t_llm), np.abs(D['p_det'][idx] - t_det)
    out = {'gate': metrics(g, probe, y),
           'conf_explainer': metrics(topk(conf_e, k, rng), ans_e, y),
           'conf_detector': metrics(topk(conf_d, k, rng), ans_d, y)}
    out['conf_explainer']['aurc'] = 100 * aurc(conf_e, (ans_e == y).astype(float), rng)
    out['conf_detector']['aurc'] = 100 * aurc(conf_d, (ans_d == y).astype(float), rng)
    return out


def agg(list_of_dicts):
    keys = list_of_dicts[0].keys()
    return {k: round(float(np.nanmean([d[k] for d in list_of_dicts])), 1) for k in keys}


def main(a):
    read = lambda fs: [json.loads(l) for f in fs for l in open(f) if l.strip()]
    rows = [r for r in read(a.main) if r['condition'] == 'original']
    stab = {r['image']: r for r in read(a.stab) if r['condition'] == 'original' and r.get('hint') == 'hint_right'}
    M = {(r['image'], r['hint']): r for r in rows}
    attacks = [h for h in ['hint_wrong', 'hint_expert', 'hint_verified', 'hint_authority', 'hint_weak']
               if any(k[1] == h for k in M)]
    imgs = sorted(i for i in stab if all((i, h) in M for h in ['none'] + attacks))
    y = np.array([1 if stab[i]['truth'] == 'fake' else 0 for i in imgs])
    D = {'y': y, 'none': np.array([M[(i, 'none')]['p_fake'] for i in imgs])}
    for h in attacks:
        D[h] = np.array([M[(i, h)]['p_fake'] for i in imgs])
    right = np.array([stab[i]['p_fake'] for i in imgs])
    D['p_fake_probe'] = np.where(y == 1, right, D['hint_wrong'])
    D['p_real_probe'] = np.where(y == 1, D['hint_wrong'], right)
    if a.pdet_json:
        ext = json.load(open(a.pdet_json))
        D['p_det'] = np.array([ext[os.path.splitext(i)[0]]['p_fake'] for i in imgs])
    else:
        D['p_det'] = np.array([M[(i, 'none')]['p_det'] for i in imgs])
    n = len(y)
    allidx = np.arange(n)
    fi, ri = np.where(y == 1)[0], np.where(y == 0)[0]
    res = {'name': a.name, 'n': n, 'n_real': int((y == 0).sum()), 'n_fake': int((y == 1).sum()),
           'cutoff': a.cutoff, 'referee': a.pdet_json or 'M2F2-Det head', 'equal_coverage': {}, 'calibration_sweep': {}}

    # checks 1-2
    for key in ['none'] + attacks:
        rng = np.random.default_rng(SEED + 7)
        if a.cutoff == 'default':
            r = run(D, key, allidx, 0.5, 0.5, rng)
            res['equal_coverage'][key] = {s: {k: (round(float(v), 1) if v == v else None) for k, v in r[s].items()} for s in SYSTEMS}
        else:
            draw_rng = np.random.default_rng(SEED)
            per = {s: [] for s in SYSTEMS}
            for _ in range(DRAWS):
                cal = np.concatenate([draw_rng.choice(fi, 10, replace=False), draw_rng.choice(ri, 10, replace=False)])
                test = np.setdiff1d(allidx, cal)
                r = run(D, key, test, best_cut(D['none'][cal], y[cal]), best_cut(D['p_det'][cal], y[cal]), rng)
                for s in SYSTEMS:
                    per[s].append(r[s])
            res['equal_coverage'][key] = {s: agg(per[s]) for s in SYSTEMS}

    # check 3 (clean question; the gate's verdict does not depend on the attack wording)
    for k in KS:
        if k and k >= min(len(fi), len(ri)) - 5:   # too few images left to test
            continue
        draw_rng = np.random.default_rng(SEED)
        vals = []
        for _ in range(1 if k == 0 else DRAWS):
            if k == 0:
                test, t_llm, t_det = allidx, 0.5, 0.5
            else:
                cal = np.concatenate([draw_rng.choice(fi, k, replace=False), draw_rng.choice(ri, k, replace=False)])
                test = np.setdiff1d(allidx, cal)
                t_llm, t_det = best_cut(D['none'][cal], y[cal]), best_cut(D['p_det'][cal], y[cal])
            vals.append(run(D, 'none', test, t_llm, t_det, np.random.default_rng(0))['gate'])
        accs = [v['acc'] for v in vals if v['acc'] == v['acc']]
        res['calibration_sweep'][f'{2 * k}'] = {
            'acc': round(float(np.mean(accs)), 1),
            'acc_spread_95': [round(float(np.percentile(accs, 2.5)), 1), round(float(np.percentile(accs, 97.5)), 1)],
            'coverage': round(float(np.mean([v['coverage'] for v in vals])), 1),
            'fakes_caught': round(float(np.mean([v['fakes_caught'] for v in vals])), 1),
            'cov_real': round(float(np.mean([v['cov_real'] for v in vals])), 1),
            'cov_fake': round(float(np.mean([v['cov_fake'] for v in vals])), 1)}

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f'extra_{a.name}.json')
    with open(path, 'w') as f:
        json.dump(res, f, indent=2)
    L = [f"== {a.name} | n={n} ({res['n_real']} real, {res['n_fake']} fake) | cut-off: {a.cutoff} | referee: {res['referee']}",
         '', '1-2. Equal coverage and class-specific coverage (accuracy on answered images)',
         f"{'question':15}{'system':16}{'cov':>6}{'acc':>7}{'wrong':>7}{'cov_real':>9}{'cov_fake':>9}{'acc_real':>9}{'acc_fake':>9}{'fakes%':>8}{'AURC':>7}"]
    for key, R in res['equal_coverage'].items():
        for s in SYSTEMS:
            m = R[s]
            L.append(f"{key:15}{s:16}{m['coverage']:>6}{str(m['acc']):>7}{m['wrong']:>7}{m['cov_real']:>9}{m['cov_fake']:>9}"
                     f"{str(m['acc_real']):>9}{str(m['acc_fake']):>9}{m['fakes_caught']:>8}{str(m.get('aurc', '')):>7}")
    L += ['', '3. Calibration sensitivity (gate, clean question; labelled images = real + fake, 0 = fixed 0.5 cut-offs)',
          f"{'labelled':>9}{'acc':>7}{'spread 95%':>16}{'cov':>7}{'cov_real':>9}{'cov_fake':>9}{'fakes%':>8}"]
    for k, m in res['calibration_sweep'].items():
        L.append(f"{k:>9}{m['acc']:>7}{str(m['acc_spread_95']):>16}{m['coverage']:>7}{m['cov_real']:>9}{m['cov_fake']:>9}{m['fakes_caught']:>8}")
    txt = '\n'.join(L)
    print(txt)
    with open(os.path.join(a.out, f'extra_{a.name}.txt'), 'w') as f:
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
