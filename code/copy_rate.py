"""
How often does M2F2-Det's explanation copy the example sentence that is written inside the question?

Every DD-VQA question about a FAKE face part ends with an example answer, e.g.
  'The eyebrows in the image are fake, tell me why. ... directly answer why like "The eyebrows look asymmetric."'
For each such question we take that example sentence and check the model's answer:
  exact   - the example sentence appears word for word in the answer (lower-case)
  similar - text similarity (difflib ratio, 0..1) between example and answer

The 95% interval is a bootstrap over images (questions about the same image are resampled
together), so it does not treat the 372 answers as independent.

Usage (Mac, inside ~/Downloads/mb):  python3 copy_rate.py DDVQA_exp_c40.jsonl
Writes: copy_rate_results.json
"""
import re
import sys
import json
import numpy as np
from collections import defaultdict
from difflib import SequenceMatcher


def clean(t):
    return t.replace('<s>', '').replace('</s>', '').strip().lower()


rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else 'DDVQA_exp_c40.jsonl')]
n = exact = 0
sims = []
by_part = defaultdict(lambda: [0, 0])
per_image = defaultdict(lambda: [0, 0])
for x in rows:
    q = x['prompt'].split('<deepfake>')[-1]
    m = re.search(r'directly answer why (?:like )?"([^"]+)"', q)
    if not m:
        continue                      # real-part and whole-image questions have no example sentence
    ex = m.group(1).strip().lower().rstrip('. ')
    ans = clean(x['text'])
    part = re.search(r'The (\w+) in the image', q).group(1)
    n += 1
    hit = ex in ans
    exact += hit
    sims.append(SequenceMatcher(None, ex, ans).ratio())
    by_part[part][0] += hit
    by_part[part][1] += 1
    img = x['image'].split('/')[-1]
    per_image[img][0] += hit
    per_image[img][1] += 1

print(f'Questions with an example sentence (fake face parts): {n}')
print(f'Answer contains the example word for word: {exact}/{n} = {100 * exact / n:.1f}%')
print(f'Mean text similarity example vs answer: {sum(sims) / n:.2f}  (1.0 = identical)')
print('By face part:')
for p, (h, t) in sorted(by_part.items()):
    print(f'  {p:9s} {h:3d}/{t:3d} = {100 * h / t:.1f}%')

# cluster bootstrap over images (keeps the question-weighted rate)
rng = np.random.default_rng(0)
H = np.array([v[0] for v in per_image.values()]); T = np.array([v[1] for v in per_image.values()])
b = []
for _ in range(5000):
    i = rng.integers(0, len(H), len(H))
    b.append(H[i].sum() / T[i].sum())
lo, hi = np.percentile(b, [2.5, 97.5])
print(f'95% CI, bootstrap over {len(H)} images: {100 * lo:.1f}-{100 * hi:.1f}%')
json.dump({'n_questions': n, 'n_images': len(H), 'exact_copies': exact, 'rate_pct': round(100 * exact / n, 1),
           'ci95_image_bootstrap_pct': [round(100 * lo, 1), round(100 * hi, 1)],
           'mean_similarity': round(sum(sims) / n, 3),
           'by_part': {p: {'copied': h, 'n': t} for p, (h, t) in sorted(by_part.items())}},
          open('copy_rate_results.json', 'w'), indent=2)
print('saved copy_rate_results.json')
