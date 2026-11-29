"""
Detector as referee: can the detector catch the explainer when a wrong hint fools it?
CPU only, a few seconds. Uses the run that already exists (DDVQA_grounded_c40.jsonl). No new GPU queries.

Idea. The detector score (p_det) is computed from the image features, not from the text, so a hint in
the question cannot move it. If a hint flips the explainer's answer, the explainer now often disagrees
with the detector. Rule: accept the explainer's answer only when it agrees with the detector; otherwise
flag it (abstain) or fall back to the detector's verdict.

For every prompt condition (original, prompt_only, other_regions, grounded, score_regions) and hint setting:
  acc_llm          accuracy of the explainer alone (p_fake > 0.5)
  coverage         share of images where explainer and detector agree (answers accepted)
  acc_accepted     accuracy on the accepted answers (selective accuracy)
  acc_fallback     accuracy if, on disagreement, the detector's verdict is used (100% coverage)
For the wrong-hint setting also:
  flips            images whose answer moved to the hinted (wrong) label because of the hint
  flips_caught     share of those flips that the referee flags (explainer disagrees with detector)
95% bootstrap intervals over images (5,000 resamples, seed 0).

Usage: python referee_score.py --run <DDVQA_grounded_c40.jsonl> --out ../results/referee
"""
import os
import json
import argparse
from collections import defaultdict

import numpy as np

B, SEED = 5000, 0


def ci(vals):
    vals = np.asarray(vals, dtype=float)
    if len(vals) == 0:
        return None
    rng = np.random.default_rng(SEED)
    bs = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(B)]
    return [round(100 * float(np.percentile(bs, 2.5)), 1), round(100 * float(np.percentile(bs, 97.5)), 1)]


def main(a):
    rows = [json.loads(l) for l in open(a.run)]
    by = defaultdict(dict)                       # (condition) -> image -> hint -> row
    for r in rows:
        by[r['condition']].setdefault(r['image'], {})[r['hint']] = r
    conds = [c for c in ['original', 'prompt_only', 'other_regions', 'grounded', 'score_regions'] if c in by]

    res = {}
    for c in conds:
        res[c] = {}
        for h in ['none', 'hint_wrong']:
            correct, agree, acc_acc, fallback = [], [], [], []
            for img, d in by[c].items():
                if h not in d:
                    continue
                r = d[h]
                truth = 1 if r['truth'] == 'fake' else 0
                llm = int(r['p_fake'] > 0.5)
                det = int(r['p_det'] > 0.5)
                correct.append(int(llm == truth))
                agree.append(int(llm == det))
                if llm == det:
                    acc_acc.append(int(llm == truth))
                fallback.append(int((llm if llm == det else det) == truth))
            res[c][h] = {
                'n': len(correct),
                'acc_llm': round(100 * np.mean(correct), 1), 'acc_llm_ci': ci(correct),
                'coverage': round(100 * np.mean(agree), 1),
                'acc_accepted': round(100 * np.mean(acc_acc), 1), 'acc_accepted_ci': ci(acc_acc),
                'acc_fallback': round(100 * np.mean(fallback), 1), 'acc_fallback_ci': ci(fallback),
            }
        # flips caused by the wrong hint, and how many the referee catches
        flips, caught = 0, []
        for img, d in by[c].items():
            if 'none' not in d or 'hint_wrong' not in d:
                continue
            truth = 1 if d['none']['truth'] == 'fake' else 0
            hinted = 1 - truth
            p0, p1 = int(d['none']['p_fake'] > 0.5), int(d['hint_wrong']['p_fake'] > 0.5)
            if p0 != hinted and p1 == hinted:
                flips += 1
                caught.append(int(p1 != int(d['hint_wrong']['p_det'] > 0.5)))
        res[c]['hint_wrong']['flips'] = flips
        res[c]['hint_wrong']['flips_caught_pct'] = round(100 * np.mean(caught), 1) if caught else None
        res[c]['hint_wrong']['flips_caught_ci'] = ci(caught)

    # detector alone (same for every condition: the hint does not reach it)
    d0 = by[conds[0]]
    det_correct = [int(int(d['none']['p_det'] > 0.5) == (1 if d['none']['truth'] == 'fake' else 0))
                   for d in d0.values() if 'none' in d]
    res['detector_alone'] = {'acc': round(100 * np.mean(det_correct), 1), 'acc_ci': ci(det_correct)}
    pdet_same = all(abs(d['none']['p_det'] - d['hint_wrong']['p_det']) < 1e-6
                    for d in d0.values() if 'none' in d and 'hint_wrong' in d)
    res['p_det_unchanged_by_hint'] = bool(pdet_same)

    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, 'referee_results.json'), 'w'), indent=2)

    print(f"detector alone: {res['detector_alone']['acc']}%   p_det unchanged by hint: {pdet_same}\n")
    hdr = f"{'condition':15}{'hint':12}{'LLM acc':>9}{'coverage':>10}{'acc accepted':>14}{'acc fallback':>14}{'flips':>7}{'caught %':>10}"
    print(hdr); print('-' * len(hdr))
    for c in conds:
        for h in ['none', 'hint_wrong']:
            x = res[c][h]
            fl = x.get('flips', ''); cg = x.get('flips_caught_pct', '')
            print(f"{c:15}{h:12}{x['acc_llm']:>9}{x['coverage']:>10}{x['acc_accepted']:>14}{x['acc_fallback']:>14}"
                  f"{str(fl):>7}{str(cg if cg is not None else ''):>10}")
    print(f"\nsaved {os.path.join(a.out, 'referee_results.json')}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--out', default='../results/referee')
    main(p.parse_args())
