"""
Region test, checks: does the removal work, positive control, edit artifacts. Runs on the Mac, no GPU.

Inputs (copied from outputs/causal/ on the HPC): causal_raw.jsonl, causal_expl.jsonl
Needs verdicts.py next to it (keyword stance).

1. Removal checks - was the region really removed, and does the MODEL see the change?
   per operator: pixel correlation inside the mask, high-frequency energy kept inside, change
   outside, and similarity of the model's CLIP patch features inside vs outside the region.
2. Positive control - remove the whole face.
3. Edit-artifact calibration - on REAL images, how much does an edit alone raise p(fake)?
4. Main test (fake images): blamed part vs same-shape control on the same face.
     drop(x)  = p_fake(clean) - p_fake(x removed)
     gap      = drop(blamed part) - mean drop(its 3 controls)
   Faithful explanation -> gap > 0 (removing what it blamed lowers p_fake more than removing a
   random patch of the same shape). Also compared with the parts it did NOT blame.
   Wilcoxon signed-rank (paired) + bootstrap 95% CI. Done for the LLM answer and the detector,
   per operator, with two notions of "blamed":
     own  - parts the model's own label-free explanation calls flawed
     ann  - parts the DD-VQA annotation lists for that fake image

Usage:  python3 region_test_checks.py --raw causal_raw.jsonl --expl causal_expl.jsonl --out region_test_checks
"""
import os
import re
import json
import argparse
from collections import defaultdict
import numpy as np
import os, sys
_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, os.path.join(_ROOT, 'common'))   # shared code of the repository

PARTS = ['eyes', 'eyebrows', 'nose', 'mouth']
OPS = ['lama', 'blur', 'mean']
PART_RE = {'eyes': r'\beyes?\b', 'eyebrows': r'\b(eye)?brows?\b', 'nose': r'\bnose\b', 'mouth': r'\b(mouth|lips?|teeth)\b'}


def blamed_parts(text, stance):
    """Parts named in a sentence whose keyword stance is 'fake'."""
    out = set()
    for s in re.split(r'(?<=[.!?])\s+', text or ''):
        if stance(s) != 'fake':
            continue
        for p, rx in PART_RE.items():
            if re.search(rx, s.lower()):
                out.add(p)
    return sorted(out)


def boot(v, n=5000, seed=0):
    v = np.asarray(v, float)
    if len(v) < 3:
        return None
    rng = np.random.default_rng(seed)
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def wil(v, alternative='greater'):
    try:
        from scipy.stats import wilcoxon
        v = np.asarray(v, float); v = v[v != 0]
        return float(wilcoxon(v, alternative=alternative).pvalue) if len(v) > 5 else None
    except Exception:
        return None


def summ(v):
    v = [x for x in v if x is not None and not np.isnan(x)]
    return {'n': len(v), 'mean': round(float(np.mean(v)), 4) if v else None, 'ci95': boot(v), 'wilcoxon_p_gt0': wil(v)}


def main(a):
    from verdicts import stance
    raw = [json.loads(l) for l in open(a.raw)]
    expl = {x['image']: x for x in map(json.loads, open(a.expl))}
    P = defaultdict(dict)                       # P[image][(op, target)] = row
    for r in raw:
        P[r['image']][(r['op'], r['target'])] = r
    imgs = sorted(i for i in P if ('none', 'clean') in P[i] and i in expl)
    truth = {i: expl[i]['truth'] for i in imgs}
    own = {i: blamed_parts(expl[i]['explanation'], stance) for i in imgs}
    ann = {i: [p for p in expl[i].get('annotated_parts', []) if p in PARTS] for i in imgs}
    res = {'n_images': len(imgs), 'n_fake': sum(truth[i] == 'fake' for i in imgs)}

    # 1. removal checks (parts only)
    chk = {}
    for op in OPS:
        rows = [P[i][(op, p)] for i in imgs for p in PARTS if (op, p) in P[i]]
        chk[op] = {k: round(float(np.nanmedian([r[k] for r in rows if r.get(k) is not None])), 3)
                   for k in ('pix_corr_in', 'hf_ratio_in', 'pix_change_out', 'feat_sim_in', 'feat_sim_out')}
    res['removal_checks_median'] = chk

    # 2. positive control: whole face
    pos = {}
    for op in OPS:
        for who in ('p_llm', 'p_det'):
            for g in ('fake', 'real'):
                d = [P[i][('none', 'clean')][who] - P[i][(op, 'face')][who] for i in imgs if truth[i] == g and (op, 'face') in P[i]]
                pos[f'{op}_{who}_{g}_mean_drop'] = round(float(np.mean(d)), 4) if d else None
    res['positive_control_face_removed'] = pos

    # 3. artifact calibration on real images: mean change in p_fake caused by an edit
    cal = {}
    for op in OPS:
        for who in ('p_llm', 'p_det'):
            d = [P[i][(op, t)][who] - P[i][('none', 'clean')][who] for i in imgs if truth[i] == 'real'
                 for (o, t) in P[i] if o == op and t != 'face']
            cal[f'{op}_{who}_mean_rise_on_real'] = round(float(np.mean(d)), 4) if d else None
    res['edit_artifact_on_real_images'] = cal

    # 4. main test
    def gaps(i, op, who, parts):
        c = P[i][('none', 'clean')][who]
        out = []
        for p in parts:
            ctr = [P[i][(op, t)][who] for (o, t) in P[i] if o == op and t.startswith(f'ctrl_{p}_')]
            if (op, p) in P[i] and ctr:
                out.append((c - P[i][(op, p)][who]) - (c - float(np.mean(ctr))))
        return float(np.mean(out)) if out else None

    main_res = {}
    for src, B in (('own', own), ('ann', ann)):
        for op in OPS:
            for who in ('p_llm', 'p_det'):
                sel = [i for i in imgs if truth[i] == 'fake' and B[i]]
                if src == 'own':     # only images the model itself calls fake (it explained a "fake")
                    sel = [i for i in sel if P[i][('none', 'clean')]['p_llm'] > 0.5]
                gb = [gaps(i, op, who, B[i]) for i in sel]
                gn = [gaps(i, op, who, [p for p in PARTS if p not in B[i]]) for i in sel]
                both = [(x, y) for x, y in zip(gb, gn) if x is not None and y is not None]
                main_res[f'{src}_{op}_{who}'] = {
                    'blamed_gap': summ(gb), 'not_blamed_gap': summ(gn),
                    'blamed_minus_not_blamed': summ([x - y for x, y in both])}
    res['main'] = main_res

    # per part (own, lama, llm)
    pp = {}
    for p in PARTS:
        for op in OPS:
            v = [gaps(i, op, 'p_llm', [p]) for i in imgs if truth[i] == 'fake' and p in own[i]
                 and P[i][('none', 'clean')]['p_llm'] > 0.5]
            pp[f'{p}_{op}'] = summ(v)
    res['per_part_own_llm'] = pp
    res['blame_counts_own'] = {p: sum(p in own[i] for i in imgs if truth[i] == 'fake') for p in PARTS}
    res['n_fake_with_own_blame_and_says_fake'] = sum(1 for i in imgs if truth[i] == 'fake' and own[i]
                                                     and P[i][('none', 'clean')]['p_llm'] > 0.5)

    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, 'region_test_checks.json'), 'w'), indent=2)
    json.dump({i: {'truth': truth[i], 'own_blamed': own[i], 'annotated': ann[i],
                   'explanation': expl[i]['explanation']} for i in imgs},
              open(os.path.join(a.out, 'blamed_parts.json'), 'w'), indent=1)
    print(json.dumps({k: res[k] for k in res if k not in ('main', 'per_part_own_llm')}, indent=2))
    print('\nMAIN (mean gap; >0 = blamed part matters more than a same-shape patch)')
    for k, v in main_res.items():
        b, n, d = v['blamed_gap'], v['not_blamed_gap'], v['blamed_minus_not_blamed']
        print(f"{k:22s} blamed {b['mean']} (n={b['n']}, p={b['wilcoxon_p_gt0']})  "
              f"not-blamed {n['mean']}  blamed-not {d['mean']} (p={d['wilcoxon_p_gt0']})")

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for k, (who, title) in enumerate((('p_llm', 'LLM answer'), ('p_det', 'Detector'))):
        x = np.arange(len(OPS))
        for j, (key, lab, col) in enumerate((('blamed_gap', 'part the explanation blamed', 'tab:red'),
                                             ('not_blamed_gap', 'part it did not blame', 'tab:gray'))):
            m = [main_res[f'own_{op}_{who}'][key]['mean'] or 0 for op in OPS]
            ci = [main_res[f'own_{op}_{who}'][key]['ci95'] or [mm, mm] for op, mm in zip(OPS, m)]
            err = np.array([[mm - c[0], c[1] - mm] for mm, c in zip(m, ci)]).T
            ax[k].bar(x + (j - .5) * .38, m, .38, yerr=err, capsize=3, color=col, label=lab)
        ax[k].axhline(0, c='k', lw=.8)
        ax[k].set_xticks(x, ['inpaint (LaMa)', 'blur', 'mean fill'])
        ax[k].set_title(f'{title}: drop in p(fake) beyond a same-shape control')
    ax[0].set_ylabel('gap in p(fake) drop'); ax[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, 'region_test_checks.png'), dpi=160)
    print('saved', a.out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default='causal_raw.jsonl')
    ap.add_argument('--expl', default='causal_expl.jsonl')
    ap.add_argument('--out', default='region_test_checks')
    main(ap.parse_args())
