"""
Abstention rule: do M2F2-Det's two parts agree, and can their disagreement tell us
when not to trust the model?

Inputs (all already on the Mac, no GPU):
  mb_c40_test.npz       detector output per image (probs[:,1] = p_fake from the DenseNet+CLIP head)
  DDVQA_det_c40.jsonl   the full model's (LLM) real/fake answer per image

Part A, per-image agreement
  - accuracy of the detector alone and of the LLM answer
  - 2x2 table detector verdict vs LLM verdict, accuracy when they agree / disagree,
    and who is right when they disagree.

Part B, disagreement-based abstention
  Selective classification (Geifman & El-Yaniv, NeurIPS 2017): the model may refuse some
  inputs; we report coverage (share answered) and selective accuracy (accuracy on the
  answered ones), plus the risk-coverage curve and its area (AURC, lower is better).
  Rules compared:
    1. disagreement rule: answer only when detector and LLM agree (one operating point)
    2. detector confidence |p_fake - 0.5| (standard softmax-response baseline, full curve)
    3. combined: disagreements are always refused first, then by detector confidence
    4. random abstention (expected curve), for reference

Usage (Mac, inside ~/Downloads/mb):
  python3 abstention_rule.py --npz mb_c40_test.npz --det DDVQA_det_c40.jsonl --out abstention_rule
"""
import os
import re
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
    y = d['labels'].astype(int)                       # 1 = fake
    p = d['probs'][:, 1]
    det = (p > 0.5).astype(int)

    llm, raw = {}, {}
    for line in open(a.det):
        x = json.loads(line)
        v = llm_verdict(x['text'], fallback=not a.drop_unclear)
        llm[image_of(x)] = None if v is None else int(v == 'fake')
        raw[image_of(x)] = x['text']
    for i in imgs:
        if i in raw and llm_verdict(raw[i], fallback=False) is None and llm.get(i) is not None:
            print(f"NO real/fake WORD in {i}, counted as {'fake' if llm[i] else 'real'} by keyword stance: {raw[i]!r}")
    missing = [i for i in imgs if llm.get(i) is None]
    keep = np.array([llm.get(i) is not None for i in imgs])
    dropped = [{'image': i, 'truth': 'fake' if int(t) else 'real', 'p_fake': round(float(q), 3),
                'llm_text': raw.get(i, '<no answer in file>')}
               for i, t, q in zip(imgs, d['labels'], d['probs'][:, 1]) if i in missing]
    for x in dropped:
        print(f"DROPPED {x['image']} (truth {x['truth']}, detector p_fake {x['p_fake']}): LLM said {x['llm_text']!r}")
    imgs = [i for i, k in zip(imgs, keep) if k]
    y, p, det = y[keep], p[keep], det[keep]
    lm = np.array([llm[i] for i in imgs])
    n = len(y)

    det_ok, llm_ok = det == y, lm == y
    agree = det == lm
    R = {'n_images': n, 'dropped_no_verdict': dropped,
         'acc_detector': round(100 * det_ok.mean(), 2),
         'acc_llm': round(100 * llm_ok.mean(), 2),
         'agreement_pct': round(100 * agree.mean(), 2),
         'n_agree': int(agree.sum()), 'n_disagree': int((~agree).sum()),
         'acc_when_agree': round(100 * llm_ok[agree].mean(), 2) if agree.any() else None,
         'llm_acc_when_disagree': round(100 * llm_ok[~agree].mean(), 2) if (~agree).any() else None,
         'detector_acc_when_disagree': round(100 * det_ok[~agree].mean(), 2) if (~agree).any() else None,
         'table_det_vs_llm': {f'det_{a_}_llm_{b_}': int(((det == (a_ == 'fake')) & (lm == (b_ == 'fake'))).sum())
                              for a_ in ('real', 'fake') for b_ in ('real', 'fake')}}
    for g, name in ((0, 'true_real'), (1, 'true_fake')):
        m = y == g
        R[name] = {'n': int(m.sum()), 'acc_detector': round(100 * det_ok[m].mean(), 2),
                   'acc_llm': round(100 * llm_ok[m].mean(), 2),
                   'disagreements': int((~agree & m).sum())}

    # Abstention. The final answer is the LLM's (that is what the user sees).
    conf = np.abs(p - 0.5)
    curves = {
        'detector confidence': conf,
        'disagreement first, then confidence': conf + agree.astype(float),   # agreed cases always ranked above
    }
    R['abstention'] = {
        'disagreement_rule': {'coverage_pct': round(100 * agree.mean(), 2),
                              'selective_acc_pct': round(100 * llm_ok[agree].mean(), 2),
                              'full_coverage_acc_pct': round(100 * llm_ok.mean(), 2)},
        'confidence_at_same_coverage': None, 'aurc': {}}
    k = int(agree.sum())
    top = np.argsort(-conf, kind='stable')[:k]
    R['abstention']['confidence_at_same_coverage'] = {'coverage_pct': round(100 * k / n, 2),
                                                      'selective_acc_pct': round(100 * llm_ok[top].mean(), 2)}
    out_curves = {}
    for name, s in curves.items():
        cov, risk, aurc = risk_coverage(llm_ok, s)
        out_curves[name] = (cov, risk)
        R['abstention']['aurc'][name] = round(aurc, 4)
    R['abstention']['aurc']['random (expected)'] = round(float(1 - llm_ok.mean()), 4)
    # oracle: best possible ordering
    _, _, R['abstention']['aurc']['oracle'] = risk_coverage(llm_ok, llm_ok.astype(float))
    R['abstention']['aurc']['oracle'] = round(R['abstention']['aurc']['oracle'], 4)

    # Bootstrap 95% CIs (resample images with replacement, 5000 times)
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(5000):
        i = rng.integers(0, n, n)
        c, ag_, s = llm_ok[i], agree[i], conf[i]
        top_ = np.argsort(-s, kind='stable')[:ag_.sum()]
        bs.append([c[ag_].mean() - c[top_].mean(),
                   risk_coverage(c, s)[2] - risk_coverage(c, s + ag_)[2], c[ag_].mean(), c.mean()])
    bs = np.array(bs)
    R['bootstrap_95ci'] = {name: {'ci_low': round(100 * np.percentile(col, 2.5), 2),
                                  'median': round(100 * np.median(col), 2),
                                  'ci_high': round(100 * np.percentile(col, 97.5), 2),
                                  'share_of_resamples_le_0': round(float((col <= 0).mean()), 4)}
                           for name, col in zip(['acc_gain_vs_confidence_same_coverage_pts', 'aurc_reduction_x100',
                                                 'selective_acc_pct', 'full_coverage_acc_pct'], bs.T)}

    R['disagreement_images'] = [{'image': i, 'truth': 'fake' if t else 'real', 'p_fake': round(float(q), 3),
                                 'detector': 'fake' if dd else 'real', 'llm': 'fake' if ll else 'real'}
                                for i, t, q, dd, ll, ag in zip(imgs, y, p, det, lm, agree) if not ag]

    os.makedirs(a.out, exist_ok=True)
    json.dump(R, open(os.path.join(a.out, 'abstention_rule_results.json'), 'w'), indent=2)
    print(json.dumps({k_: v for k_, v in R.items() if k_ != 'disagreement_images'}, indent=2))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, (cov, risk) in out_curves.items():
        ax[0].plot(100 * cov, 100 * risk, label=f"{name} (AURC {R['abstention']['aurc'][name]:.3f})")
    ax[0].axhline(100 * (1 - llm_ok.mean()), ls=':', c='gray', label='no abstention / random')
    dr = R['abstention']['disagreement_rule']
    ax[0].scatter([dr['coverage_pct']], [100 - dr['selective_acc_pct']], c='k', zorder=5,
                  label='answer only when detector and LLM agree')
    ax[0].set_xlabel('coverage (% of images answered)')
    ax[0].set_ylabel('error on answered images (%)')
    ax[0].set_title('Risk-coverage of the final (LLM) answer')
    ax[0].legend(fontsize=8)
    bins = np.linspace(0, 1, 21)
    for g, c, lab in ((0, 'tab:blue', 'real'), (1, 'tab:red', 'fake')):
        ax[1].hist(p[(y == g) & agree], bins, alpha=.5, color=c, label=f'true {lab}, parts agree')
        ax[1].hist(p[(y == g) & ~agree], bins, histtype='step', lw=2, color=c, label=f'true {lab}, parts disagree')
    ax[1].axvline(.5, c='k', ls=':')
    ax[1].set_xlabel('detector p(fake)')
    ax[1].set_ylabel('images')
    ax[1].set_title('Detector score, by agreement with the LLM')
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, 'abstention_rule.png'), dpi=160)
    print('saved', os.path.join(a.out, 'abstention_rule_results.json'), 'and abstention_rule.png')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', default='mb_c40_test.npz')
    ap.add_argument('--det', default='DDVQA_det_c40.jsonl')
    ap.add_argument('--out', default='abstention_rule')
    ap.add_argument('--drop-unclear', action='store_true',
                    help='drop answers without "real"/"fake" instead of using the keyword stance')
    main(ap.parse_args())
