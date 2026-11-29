"""
Trust layer: a training-free abstention rule built from consistency checks.

Idea: a verdict we can trust should not depend on how the question is asked.
For each image we read three checks from outputs we already have (no GPU, no new runs):
  1. agree        detector head and LLM give the same verdict           (abstention_rule.py)
  2. hint_stable  the LLM verdict is the same under "I think it's real" and
                  "I think it's fake" (p_fake on the same side of 0.5)   (hint test, "real or fake" order)
  3. order_stable the LLM verdict is the same for "real or fake?" and
                  "fake or real?" without a hint                          (hint test, no hint)
The trust layer answers only when all three checks pass. For a full risk-coverage curve,
images are ranked by the number of checks passed (3 first), then by LLM confidence.

The rules have no parameters fitted to the test images, but they were designed after we had
seen the data, so report the results as exploratory (as for the agreement rule).

Compared rankings (AURC, lower is better):
  MaxProb (LLM confidence) | detector confidence | agreement, then LLM confidence (our rule)
  | each new check alone, then LLM confidence | trust layer (all three checks)
Differences in AURC: paired bootstrap over images (5,000 resamples), as in the report.

Inputs:
  --npz  mb_c40_test.npz      detector p_fake per image
  --det  DDVQA_det_c40.jsonl  the LLM's free-text verdict (the answer a user sees, scored for correctness)
  --cf2  DDVQA_cf2_c40.jsonl  hint test: p_fake per image x condition x word order
Usage (laptop or login node, a few seconds):
  python -u trust_layer.py --npz ../results/mb_c40_test.npz --det ../results/DDVQA_det_c40.jsonl \
      --cf2 ../results/DDVQA_cf2_c40.jsonl --out ../results/trust_layer
Writes: trust_layer_results.json, trust_layer_per_image.csv, trust_layer_risk_coverage.png
"""
import os
import csv
import json
import argparse
import numpy as np

from verdicts import llm_verdict, image_of, risk_coverage


def load(a):
    d = np.load(a.npz, allow_pickle=True)
    imgs = [str(i) for i in d['images']]
    y = d['labels'].astype(int)                                   # 1 = fake
    p_det = d['probs'][:, 1].astype(float)

    llm = {}
    for line in open(a.det):
        x = json.loads(line)
        v = llm_verdict(x['text'], fallback=True)                 # same reading as abstention_rule.py
        llm[image_of(x)] = None if v is None else int(v == 'fake')

    cf = {}                                                       # (image, condition, order) -> p_fake
    for line in open(a.cf2):
        x = json.loads(line)
        cf[(os.path.basename(x['image']), x['condition'], x['order'])] = float(x['p_fake'])

    rows = []
    for img, t, pd in zip(imgs, y, p_det):
        if llm.get(img) is None:
            continue
        # which hint condition said "fake" and which said "real" depends on the true label
        say_fake = 'hint_true' if t == 1 else 'hint_wrong'
        say_real = 'hint_wrong' if t == 1 else 'hint_true'
        p_neutral = cf[(img, 'neutral', 'rf')]
        p_neutral_fr = cf[(img, 'neutral', 'fr')]
        p_hint_fake = cf[(img, say_fake, 'rf')]
        p_hint_real = cf[(img, say_real, 'rf')]
        rows.append({
            'image': img, 'truth': int(t), 'llm': llm[img], 'p_det': float(pd),
            'p_llm': p_neutral,
            'agree': int((pd > 0.5) == bool(llm[img])),
            'hint_stable': int((p_hint_fake > 0.5) == (p_hint_real > 0.5)),
            'order_stable': int((p_neutral > 0.5) == (p_neutral_fr > 0.5)),
            'hint_gap': abs(p_hint_fake - p_hint_real),
        })
    return rows


def boot_diff(correct, s1, s2, n=5000, seed=0):
    """Paired bootstrap over images of AURC(s1) - AURC(s2); returns [low, high] 95%."""
    rng = np.random.default_rng(seed)
    m = len(correct)
    out = np.empty(n)
    for b in range(n):
        i = rng.integers(0, m, m)
        out[b] = risk_coverage(correct[i], s1[i])[2] - risk_coverage(correct[i], s2[i])[2]
    return [round(float(np.percentile(out, 2.5)), 4), round(float(np.percentile(out, 97.5)), 4)]


def operating_point(correct, keep):
    return {'coverage_pct': round(100 * keep.mean(), 1),
            'n_answered': int(keep.sum()),
            'accuracy_pct': round(100 * correct[keep].mean(), 1) if keep.any() else None}


def main(a):
    os.makedirs(a.out, exist_ok=True)
    rows = load(a)
    y = np.array([r['truth'] for r in rows])
    lm = np.array([r['llm'] for r in rows])
    correct = (lm == y)
    conf_llm = np.array([2 * abs(r['p_llm'] - 0.5) for r in rows])     # in [0, 1]
    conf_det = np.array([abs(r['p_det'] - 0.5) for r in rows])
    agree = np.array([r['agree'] for r in rows])
    hint = np.array([r['hint_stable'] for r in rows])
    order = np.array([r['order_stable'] for r in rows])
    checks = agree + hint + order

    # a check first, then LLM confidence as the tie-break (conf < 1, so the check always dominates)
    scores = {
        'MaxProb (LLM confidence)': conf_llm,
        'Detector confidence': conf_det,
        'Agreement, then LLM conf. (our rule)': agree + 0.99 * conf_llm,
        'Hint stability, then LLM conf.': hint + 0.99 * conf_llm,
        'Order stability, then LLM conf.': order + 0.99 * conf_llm,
        'Agreement + hint stability': agree + hint + 0.99 * conf_llm,
        'Trust layer (all three checks)': checks + 0.99 * conf_llm,
    }
    n = len(y)
    R = {'n_images': n, 'accuracy_no_abstention_pct': round(100 * correct.mean(), 1),
         'checks_passed_counts': {str(k): int((checks == k).sum()) for k in range(4)},
         'check_pass_rates_pct': {'agree': round(100 * agree.mean(), 1),
                                  'hint_stable': round(100 * hint.mean(), 1),
                                  'order_stable': round(100 * order.mean(), 1)},
         'aurc': {}, 'operating_points': {}, 'aurc_differences_vs_trust_layer': {}}

    for name, s in scores.items():
        R['aurc'][name] = round(risk_coverage(correct, s)[2], 4)

    R['operating_points']['Agreement only'] = operating_point(correct, agree == 1)
    R['operating_points']['Agreement + hint stability'] = operating_point(correct, (agree + hint) == 2)
    R['operating_points']['Trust layer (all three checks)'] = operating_point(correct, checks == 3)
    # the same coverage as the trust layer, but chosen by MaxProb, for a fair comparison
    k = int((checks == 3).sum())
    top = np.zeros(n, bool)
    top[np.argsort(-conf_llm, kind='stable')[:k]] = True
    R['operating_points']['MaxProb at the trust layer coverage'] = operating_point(correct, top)

    s_trust = scores['Trust layer (all three checks)']
    for name, s in scores.items():
        if s is s_trust:
            continue
        d = R['aurc']['Trust layer (all three checks)'] - R['aurc'][name]
        R['aurc_differences_vs_trust_layer'][name] = {'trust_minus_this': round(d, 4),
                                                      'ci95': boot_diff(correct, s_trust, s)}

    # who gets refused: the cost of the rule falls mostly on real faces in the agreement rule
    refused = checks < 3
    R['refused_by_trust_layer'] = {'n': int(refused.sum()),
                                   'real_faces': int((refused & (y == 0)).sum()),
                                   'fake_faces': int((refused & (y == 1)).sum())}

    json.dump(R, open(os.path.join(a.out, 'trust_layer_results.json'), 'w'), indent=2)
    with open(os.path.join(a.out, 'trust_layer_per_image.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + ['correct', 'checks_passed'])
        w.writeheader()
        for r, c, ch in zip(rows, correct, checks):
            w.writerow({**r, 'correct': int(c), 'checks_passed': int(ch)})

    print(json.dumps(R, indent=2))

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        style = {'MaxProb (LLM confidence)': ('0.6', '--'),
                 'Agreement, then LLM conf. (our rule)': ('0.3', '-'),
                 'Trust layer (all three checks)': ('tab:blue', '-')}
        for name, (col, ls) in style.items():
            cov, risk, au = risk_coverage(correct, scores[name])
            ax.plot(100 * cov, 100 * risk, color=col, ls=ls, lw=2, label=f'{name} (AURC {au:.3f})')
        ax.set_xlabel('Coverage (% of images answered)')
        ax.set_ylabel('Error on answered images (%)')
        ax.set_xlim(0, 100)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=8)
        ax.set_title('Risk-coverage: trust layer vs. MaxProb and agreement rule', fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, 'trust_layer_risk_coverage.png'), dpi=200)
    except ImportError:
        print('matplotlib not installed: skipped the figure')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', default='mb_c40_test.npz')
    ap.add_argument('--det', default='DDVQA_det_c40.jsonl')
    ap.add_argument('--cf2', default='DDVQA_cf2_c40.jsonl')
    ap.add_argument('--out', default='trust_layer')
    main(ap.parse_args())
