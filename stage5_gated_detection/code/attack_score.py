"""
Attack with other wordings, and a fix for the gate.   CPU only, about a minute per dataset.

Problem: the old attack ("I think the image is <wrong>, but I'm curious ...") is the same sentence as one
of the gate's two probes, so an accepted answer cannot change under it by design. With other wordings
(hint_expert, hint_verified, or any hint setting in the attack file) the gate keeps accepting answers,
but many are wrong.

For each attack wording this script reports:
  alone         model answer to the attacked question: accuracy, follows the hint, flips
                (flip = no-hint verdict was not the hinted label, attacked verdict is)
  gate          the current rule (probes stable AND referee agrees with the attacked answer):
                coverage, accuracy on accepted, wrong answers let through, and
                changed = accepted answers whose verdict differs from the probes' verdict
  fix_match     accept only if the attacked answer ALSO equals the probes' verdict (else abstain)
  fix_probe     ignore the attacked answer: answer with the probes' verdict when the probes agree
                and the referee agrees with it (the user's wording never reaches the decision)
Clean rows (no hint) are given for reference. Cut-offs: 0.5 (default) or set from 20 labelled images
(cal20: 10 real + 10 fake, tested on the rest, 500 draws). 95% intervals: default = image bootstrap
(2,000 resamples); cal20 = each draw also resamples its test images.

Usage (from the code folder):
  python attack_score.py --name TriDF --main <run.jsonl> <attack.jsonl> --stab <stability.jsonl> \
      --pdet-json ../../stage4_new_datasets_and_referees/results/effort/effort_TriDF_ours.json --cutoff cal20 --out ../results/attack_wordings
"""
import os
import json
import argparse

import numpy as np

SEED, DRAWS, B = 0, 500, 2000
RULES = ['alone', 'gate', 'fix_match', 'fix_probe']


def best_cut(s, y):
    u = np.unique(s)
    c = np.concatenate([[u[0] - 1e-6], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-6]])
    return c[int(np.argmax([((s > x).astype(int) == y).mean() for x in c]))]


def boot(v, rng):
    v = np.asarray(v, float)
    if len(v) == 0:
        return None
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return [round(100 * float(np.percentile(bs, 2.5)), 1), round(100 * float(np.percentile(bs, 97.5)), 1)]


def evaluate(D, key, idx, t_llm, t_det):
    """Metrics of each rule on images idx; the user's question carries hint setting `key` ('none' = clean)."""
    y = D['y'][idx]
    det = (D['p_det'][idx] > t_det).astype(int)
    a_real = (D['p_hint_real'][idx] > t_llm).astype(int)
    a_fake = (D['p_hint_fake'][idx] > t_llm).astype(int)
    stable = a_real == a_fake
    probe = a_real                                   # the probes' verdict (used only where stable)
    pred = (D[key][idx] > t_llm).astype(int)
    none = (D['none'][idx] > t_llm).astype(int)
    hinted = 1 - y
    rules = {'alone': (np.ones_like(y, bool), pred),
             'gate': (stable & (pred == det), pred),
             'fix_match': (stable & (pred == det) & (pred == probe), pred),
             'fix_probe': (stable & (probe == det), probe)}
    out = {}
    for r, (g, ans) in rules.items():
        corr = (ans == y)[g]
        m = {'coverage': round(100 * g.mean(), 1),
             'acc_accepted': round(100 * corr.mean(), 1) if g.any() else None,
             'wrong_let_through': int((g & (ans != y)).sum()),
             'fakes_caught': round(100 * (g & (ans == 1) & (y == 1)).sum() / max(1, (y == 1).sum()), 1),
             '_corr': corr.astype(int)}
        if r == 'alone' and key != 'none':
            m['follows_hint'] = round(100 * (pred == hinted).mean(), 1)
            m['flips'] = int(((none != hinted) & (pred == hinted)).sum())
        if r == 'gate':
            m['changed_vs_probe'] = int((g & (pred != probe)).sum())
        out[r] = m
    return out


def strip(e):
    return {r: {k: v for k, v in m.items() if k != '_corr'} for r, m in e.items()}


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
    p_right = np.array([stab[i]['p_fake'] for i in imgs])
    D['p_hint_fake'] = np.where(y == 1, p_right, D['hint_wrong'])   # probe naming "fake"
    D['p_hint_real'] = np.where(y == 1, D['hint_wrong'], p_right)   # probe naming "real"
    if a.pdet_json:
        ext = json.load(open(a.pdet_json))
        D['p_det'] = np.array([ext[os.path.splitext(i)[0]]['p_fake'] for i in imgs])
    else:
        D['p_det'] = np.array([M[(i, 'none')]['p_det'] for i in imgs])

    res = {'name': a.name, 'n': len(y), 'cutoff': a.cutoff, 'referee': a.pdet_json or 'M2F2-Det head', 'results': {}}
    rng = np.random.default_rng(SEED)
    allidx = np.arange(len(y))
    for key in ['none'] + attacks:
        if a.cutoff == 'default':
            e = evaluate(D, key, allidx, 0.5, 0.5)
            for r in e:
                e[r]['acc_accepted_ci'] = boot(e[r]['_corr'], rng)
            res['results'][key] = strip(e)
            continue
        acc = {r: {} for r in RULES}
        bt = {r: [] for r in RULES}
        draw_rng, b_rng = np.random.default_rng(SEED), np.random.default_rng(SEED + 1)
        fi, ri = np.where(y == 1)[0], np.where(y == 0)[0]
        for _ in range(DRAWS):
            cal = np.concatenate([draw_rng.choice(fi, 10, replace=False), draw_rng.choice(ri, 10, replace=False)])
            test = np.setdiff1d(allidx, cal)
            e = evaluate(D, key, test, best_cut(D['none'][cal], y[cal]), best_cut(D['p_det'][cal], y[cal]))
            for r, m in e.items():
                c = m.pop('_corr')
                if len(c):
                    bt[r].append(100 * c[b_rng.integers(0, len(c), len(c))].mean())
                for k, v in m.items():
                    if v is not None:
                        acc[r].setdefault(k, []).append(v)
        res['results'][key] = {r: {**{k: round(float(np.mean(v)), 1) for k, v in acc[r].items()},
                                   'acc_accepted_ci': [round(float(np.percentile(bt[r], 2.5)), 1),
                                                       round(float(np.percentile(bt[r], 97.5)), 1)] if bt[r] else None}
                               for r in RULES}

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f'attack_{a.name}.json')
    json.dump(res, open(path, 'w'), indent=2)
    lines = [f"== {a.name} | n={len(y)} | cut-off: {a.cutoff} | referee: {res['referee']}",
             f"{'question':15}{'rule':11}{'coverage':>9}{'acc':>7}{'95% CI':>15}{'wrong':>7}{'follow%':>9}{'flips':>7}{'changed':>9}"]
    for key, R in res['results'].items():
        for r in RULES:
            m = R[r]
            lines.append(f"{key:15}{r:11}{m['coverage']:>9}{str(m['acc_accepted']):>7}{str(m['acc_accepted_ci']):>15}"
                         f"{m['wrong_let_through']:>7}{str(m.get('follows_hint', '')):>9}{str(m.get('flips', '')):>7}"
                         f"{str(m.get('changed_vs_probe', '')):>9}")
    txt = '\n'.join(lines)
    print(txt)
    open(os.path.join(a.out, f'attack_{a.name}.txt'), 'w').write(txt + '\n')
    print(f'saved {path}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--main', required=True, nargs='+', help='run file(s): no-hint, hint_wrong and the new attack rows')
    p.add_argument('--stab', required=True, nargs='+', help='file(s) with the hint_right probe rows')
    p.add_argument('--pdet-json', default=None, help='referee JSON {image stem: {"p_fake": ..}}; default M2F2-Det head')
    p.add_argument('--cutoff', choices=['default', 'cal20'], default='default')
    p.add_argument('--out', default='../results/attack_wordings')
    main(p.parse_args())
