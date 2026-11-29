"""
Second published baseline for "when to trust M2F2-Det": test-time augmentation (TTA) uncertainty.
Runs on a laptop in a few seconds. No GPU (it reuses the region-test outputs).

Method (Ayhan & Berens, MIDL 2018; Wang et al., Neurocomputing 2019): run the model on several
augmented copies of the same test image and average its predictions. The averaged probability of
the predicted label is the confidence; a model whose answer is unstable under small, harmless
changes of the input is less likely to be right.

Our augmented copies are the control edits of the region test (a patch of plain skin removed,
3 positions x 4 shapes), which barely change the image and keep its label:
  main      - original + the 12 inpainting controls (inpainting leaves the fewest traces)
  variant   - original + all 36 controls (inpainting, blur, mean fill)
For each image: confidence = mean over the copies of p(answered label), where the answered label
is M2F2-Det's own free-text verdict on the original image (as in the calibrator).
Also reported: the share of copies whose verdict agrees with that answer (vote agreement).

Compared with (same 144 images, same answers):
  MaxProb on the original image only (LLM confidence), our disagreement rule, and, if given,
  the trained calibrator's out-of-fold confidence (calibrator.py -> oof_confidence.json).
Metrics: AURC, maximum coverage at 90% / 95% accuracy, paired bootstrap CI of AURC differences
(2,000 resamples of source-video groups, as in calibrator.py; needs calibrator.py in the folder).

Usage (Mac, same folder as calibrator.py):
  python3 abstention_tta.py --raw causal_raw.jsonl --det DDVQA_det_c40.jsonl \
      --calib calibrator/oof_confidence.json --out tta
Writes: tta/tta_results.json
"""
import os
import json
import argparse
from collections import defaultdict

import numpy as np

import os, sys
_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, os.path.join(_ROOT, 'common'))   # shared code of the repository
from verdicts import llm_verdict, image_of, risk_coverage
from calibrator import source_groups


def aurc(c, s):
    return risk_coverage(np.asarray(c, float), np.asarray(s, float))[2]


def max_cov(c, s, target):
    cov, risk, _ = risk_coverage(np.asarray(c, float), np.asarray(s, float))
    ok = np.where(1 - risk >= target - 1e-12)[0]
    return round(100 * float(cov[ok.max()]), 1) if len(ok) else 0.0


def boot(c, s1, s2, groups, n=2000, seed=0):
    """Paired bootstrap over source-video groups (same grouping as calibrator.py)."""
    rng = np.random.default_rng(seed)
    members = [np.where(groups == g)[0] for g in np.unique(groups)]
    d = []
    for _ in range(n):
        i = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
        d.append(aurc(c[i], s1[i]) - aurc(c[i], s2[i]))
    return [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]


def main(a):
    by_face = defaultdict(list)
    for l in open(a.raw):
        r = json.loads(l)
        by_face[r['image']].append(r)
    ans = {}
    for x in map(json.loads, open(a.det)):
        v = llm_verdict(x['text'])
        if v is not None:
            ans[image_of(x)] = int(v == 'fake')
    faces = sorted(f for f in by_face if f in ans and any(r['op'] == 'none' for r in by_face[f]))
    y = np.array([0 if f.startswith('5') else 1 for f in faces])
    v = np.array([ans[f] for f in faces])
    correct = (v == y).astype(float)

    def p_answer(r, k):          # probability of the answered label
        return r['p_llm'] if v[k] == 1 else 1 - r['p_llm']

    S = {}
    clean = [next(r for r in by_face[f] if r['op'] == 'none') for f in faces]
    p_llm = np.array([r['p_llm'] for r in clean])
    p_det = np.array([r['p_det'] for r in clean])
    S['MaxProb (LLM confidence, original image only)'] = np.abs(p_llm - .5)
    S['MaxProb, probability of the answered label'] = np.array([p_answer(r, k) for k, r in enumerate(clean)])
    agree = (p_det > .5) == (v == 1)
    S['disagreement rule (ours, no training)'] = agree * 10 + np.abs(p_llm - .5)
    n_aug = {}
    for name, ops in (('TTA mean, inpainting controls (main)', ('lama',)), ('TTA mean, all controls', ('lama', 'blur', 'mean'))):
        mean, vote, cnt = [], [], []
        for k, f in enumerate(faces):
            rs = [clean[k]] + [r for r in by_face[f] if r['op'] in ops and r['target'].startswith('ctrl_')]
            mean.append(np.mean([p_answer(r, k) for r in rs]))
            vote.append(np.mean([(r['p_llm'] > .5) == v[k] for r in rs]))
            cnt.append(len(rs))
        S[name] = np.array(mean)
        S[name.replace('TTA mean', 'TTA vote agreement')] = np.array(vote) + 1e-3 * np.array(mean)  # ties by mean
        n_aug[name] = [int(min(cnt)), int(np.median(cnt)), int(max(cnt))]
    calib = None
    if a.calib and os.path.exists(a.calib):
        c = json.load(open(a.calib))
        calib = np.array([c[f] for f in faces])
        S['trained calibrator (calibrator.py)'] = calib

    R = {'n_faces': len(faces), 'accuracy_of_answers': round(100 * correct.mean(), 2),
         'copies_per_image_min_median_max': n_aug, 'methods': {}}
    for name, s in S.items():
        R['methods'][name] = {'aurc': round(aurc(correct, s), 4),
                              'max_coverage_at_90pct_acc': max_cov(correct, s, .90),
                              'max_coverage_at_95pct_acc': max_cov(correct, s, .95)}
    groups = source_groups(faces)
    main_tta = S['TTA mean, inpainting controls (main)']
    R['tta_main_minus_maxprob_ci95'] = boot(correct, main_tta, S['MaxProb (LLM confidence, original image only)'], groups)
    R['tta_main_minus_rule_ci95'] = boot(correct, main_tta, S['disagreement rule (ours, no training)'], groups)
    if calib is not None:
        R['calibrator_minus_tta_main_ci95'] = boot(correct, calib, main_tta, groups)
    os.makedirs(a.out, exist_ok=True)
    json.dump(R, open(os.path.join(a.out, 'tta_results.json'), 'w'), indent=2)
    for name, m in R['methods'].items():
        print(f'{name:50s} AURC {m["aurc"]:.4f}  maxcov@90 {m["max_coverage_at_90pct_acc"]:5.1f}%  '
              f'maxcov@95 {m["max_coverage_at_95pct_acc"]:5.1f}%')
    print(json.dumps({k: v for k, v in R.items() if k.endswith('ci95') or k.startswith('copies')}, indent=2))
    print('saved', os.path.join(a.out, 'tta_results.json'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default='causal_raw.jsonl')
    ap.add_argument('--det', default='DDVQA_det_c40.jsonl')
    ap.add_argument('--calib', default='calibrator/oof_confidence.json')
    ap.add_argument('--out', default='tta')
    main(ap.parse_args())
