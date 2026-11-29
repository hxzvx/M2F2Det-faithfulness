"""
Abstention baselines: is "the two parts disagree" a better warning signal than the LLM's OWN confidence?

abstention_rule.py compares our disagreement rule only with the DETECTOR's confidence. The other obvious
baseline is how sure the LLM is of its own answer (softmax response; Geifman & El-Yaniv, NeurIPS
2017). The hint test (hint_test.py) recorded it: p(fake) after "The image is" for the authors' detection question
with no hint (condition neutral, order rf).

Final answer and correctness are exactly as in abstention_rule.py (the LLM's free answer, all 144 images).
Rules compared (rank images, answer the most trusted first):
  detector confidence |p_det - 0.5|
  LLM confidence      |p_llm - 0.5|
  disagreement first, then detector confidence   (abstention_rule.py)
  disagreement first, then LLM confidence
Metric: AURC (lower is better) + selective accuracy at the coverage of the plain disagreement rule.
Bootstrap 95% CIs for the differences.

Usage (Mac; needs verdicts.py next to it):
  python3 abstention_baselines.py --npz mb_c40_test.npz --det DDVQA_det_c40.jsonl --cf2 DDVQA_cf2_c40.jsonl --out abstention_baselines
"""
import os
import json
import argparse
import numpy as np
import os, sys
_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, os.path.join(_ROOT, 'common'))   # shared code of the repository
from verdicts import llm_verdict, image_of, risk_coverage


def main(a):
    d = np.load(a.npz, allow_pickle=True)
    imgs = [str(i) for i in d['images']]
    y = d['labels'].astype(int)
    p_det = d['probs'][:, 1]
    llm = {}
    for l in open(a.det):
        x = json.loads(l); v = llm_verdict(x['text'])
        llm[image_of(x)] = None if v is None else int(v == 'fake')
    p_llm = {}
    for l in open(a.cf2):
        x = json.loads(l)
        if x['condition'] == 'neutral' and x['order'] == 'rf':
            p_llm[x['image']] = x['p_fake']
    keep = np.array([llm.get(i) is not None and i in p_llm for i in imgs])
    imgs = [i for i, k in zip(imgs, keep) if k]
    y, p_det = y[keep], p_det[keep]
    ans = np.array([llm[i] for i in imgs]); pl = np.array([p_llm[i] for i in imgs])
    ok, det = ans == y, (p_det > 0.5).astype(int)
    agree = det == ans
    n = len(y)

    rules = {'detector confidence': np.abs(p_det - .5), 'LLM confidence': np.abs(pl - .5),
             'disagreement, then detector conf.': np.abs(p_det - .5) + agree,
             'disagreement, then LLM conf.': np.abs(pl - .5) + agree}
    R = {'n_images': n, 'acc_llm_answer': round(100 * ok.mean(), 2),
         'p_llm_verdict_matches_free_answer_pct': round(100 * ((pl > .5).astype(int) == ans).mean(), 2),
         'aurc': {}, 'at_disagreement_coverage': {}}
    k = int(agree.sum())
    R['at_disagreement_coverage']['coverage_pct'] = round(100 * k / n, 2)
    R['at_disagreement_coverage']['disagreement rule'] = round(100 * ok[agree].mean(), 2)
    curves = {}
    for name, s in rules.items():
        cov, risk, au = risk_coverage(ok, s)
        curves[name] = (cov, risk); R['aurc'][name] = round(au, 4)
        top = np.argsort(-s, kind='stable')[:k]
        R['at_disagreement_coverage'][name] = round(100 * ok[top].mean(), 2)
    R['aurc']['oracle'] = round(risk_coverage(ok, ok.astype(float))[2], 4)
    R['aurc']['random (expected)'] = round(float(1 - ok.mean()), 4)

    rng = np.random.default_rng(0)
    diffs = {'LLM conf. minus disagreement-then-LLM (AURC)': [],
             'detector conf. minus disagreement-then-LLM (AURC)': [],
             'LLM conf. minus detector conf. (AURC)': []}
    for _ in range(5000):
        i = rng.integers(0, n, n)
        a_ = {nm: risk_coverage(ok[i], s[i])[2] for nm, s in rules.items()}
        diffs['LLM conf. minus disagreement-then-LLM (AURC)'].append(a_['LLM confidence'] - a_['disagreement, then LLM conf.'])
        diffs['detector conf. minus disagreement-then-LLM (AURC)'].append(a_['detector confidence'] - a_['disagreement, then LLM conf.'])
        diffs['LLM conf. minus detector conf. (AURC)'].append(a_['LLM confidence'] - a_['detector confidence'])
    R['bootstrap'] = {k_: {'mean': round(float(np.mean(v)), 4), 'ci95': [round(float(np.percentile(v, 2.5)), 4),
                                                                        round(float(np.percentile(v, 97.5)), 4)],
                           'share_le_0': round(float((np.array(v) <= 0).mean()), 4)} for k_, v in diffs.items()}

    os.makedirs(a.out, exist_ok=True)
    json.dump(R, open(os.path.join(a.out, 'abstention_baselines_results.json'), 'w'), indent=2)
    print(json.dumps(R, indent=2))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6.5, 4.2))
    for name, (cov, risk) in curves.items():
        plt.plot(100 * cov, 100 * risk, label=f"{name} (AURC {R['aurc'][name]:.3f})")
    plt.axhline(100 * (1 - ok.mean()), ls=':', c='gray', label='answer everything')
    plt.xlabel('coverage (% of images answered)'); plt.ylabel('error on answered images (%)')
    plt.title('Which signal says when not to trust M2F2-Det?'); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(a.out, 'abstention_baselines.png'), dpi=160)
    print('saved', a.out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', default='mb_c40_test.npz')
    ap.add_argument('--det', default='DDVQA_det_c40.jsonl')
    ap.add_argument('--cf2', default='DDVQA_cf2_c40.jsonl')
    ap.add_argument('--out', default='abstention_baselines')
    main(ap.parse_args())
