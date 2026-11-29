"""
Region test, main result in log-odds (paper: Table V and Fig. 7).

More than half of the fake images have p(fake) > 0.99, so changes are measured as
log-odds of "fake" rather than probability. Main comparison: annotated face parts vs the
other face parts (fair for all three removal methods, see Section VI-C of the paper).

Usage:  python3 region_test_results.py --raw causal_raw.jsonl --expl causal_expl.jsonl --out region_test_results
"""
import os, json, argparse, collections
import numpy as np


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def boot(v, n=5000, seed=0):
    v = np.asarray(v, float); rng = np.random.default_rng(seed)
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main(a):
    from scipy.stats import wilcoxon
    PARTS, OPS = ['eyes', 'eyebrows', 'nose', 'mouth'], ['lama', 'blur', 'mean']
    P = collections.defaultdict(dict)
    for r in map(json.loads, open(a.raw)):
        P[r['image']][(r['op'], r['target'])] = r
    E = {e['image']: e for e in map(json.loads, open(a.expl))}
    fakes = [i for i in P if E[i]['truth'] == 'fake']
    res = {'share_fake_clean_p_llm_above_0.99': float(np.mean([P[i][('none', 'clean')]['p_llm'] > .99 for i in fakes]))}
    for who in ('p_llm', 'p_det'):
        for op in OPS:
            bn, bc = [], []
            for i in fakes:
                A = [p for p in E[i]['annotated_parts'] if p in PARTS]
                if not A or len(A) == 4:
                    continue
                c = lg(P[i][('none', 'clean')][who])
                d = {p: c - lg(P[i][(op, p)][who]) for p in PARTS}
                ctrl = {p: [c - lg(P[i][(op, t)][who]) for (o, t) in P[i] if o == op and t.startswith(f'ctrl_{p}_')] for p in PARTS}
                bn.append(np.mean([d[p] for p in A]) - np.mean([d[p] for p in PARTS if p not in A]))
                g = [d[p] - np.mean(ctrl[p]) for p in A if ctrl[p]]
                if g:
                    bc.append(np.mean(g))
            res[f'{who}_{op}'] = {
                'n': len(bn),
                'annotated_minus_other_parts': {'mean': float(np.mean(bn)), 'ci95': boot(bn), 'wilcoxon_p': float(wilcoxon(bn).pvalue)},
                'annotated_minus_control': {'mean': float(np.mean(bc)), 'ci95': boot(bc), 'wilcoxon_p': float(wilcoxon(bc).pvalue)}}
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, 'region_test_results.json'), 'w'), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default='causal_raw.jsonl')
    ap.add_argument('--expl', default='causal_expl.jsonl')
    ap.add_argument('--out', default='region_test_results')
    main(ap.parse_args())
