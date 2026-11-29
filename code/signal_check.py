"""
Is the signal still there under the new data, or is it gone?  CPU only, seconds. No new GPU queries.

On TriDF the explainer says "fake" for 6/400 images at the usual 0.5 cut. Two very different causes:
  (a) the scores still rank fakes above reals, but the cut-off is in the wrong place (miscalibration)
      -> fixable without training: move the cut-off;
  (b) the scores do not separate fakes from reals at all (AUC near 0.5) -> no threshold can fix it.

For each run (DD-VQA, TriDF) and each score (explainer p_fake, detector p_det, their average) it prints:
  AUC                 ranking quality, independent of any cut-off (0.5 = chance)
  acc@0.5, recall@0.5 accuracy and share of fakes caught with the default cut-off
  acc@k-shot          accuracy when the cut-off is set from k labelled images of the new data
                      (k = 10 and 20, balanced; 500 random draws; tested on the remaining images)
TriDF is also split by type (fs = face swap, fa = facial attribute).
Only the 'original' prompt without a hint is used.

Usage: python signal_check.py --runs DDVQA=<DDVQA_grounded_c40.jsonl> TriDF=<TriDF_grounded.jsonl>
"""
import json
import argparse

import numpy as np

SEED, DRAWS = 0, 500


def auc(s, y):
    s, y = np.asarray(s), np.asarray(y)
    pos, neg = s[y == 1][:, None], s[y == 0][None]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def best_cut(s, y):
    """Cut-off with the highest accuracy on the given labelled images (midpoints between scores)."""
    u = np.unique(s)
    cands = np.concatenate([[u[0] - 1e-6], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-6]])
    accs = [((s > c).astype(int) == y).mean() for c in cands]
    return cands[int(np.argmax(accs))]


def k_shot(s, y, k, rng):
    s, y = np.asarray(s), np.asarray(y)
    fi, ri = np.where(y == 1)[0], np.where(y == 0)[0]
    accs, recs = [], []
    for _ in range(DRAWS):
        cal = np.concatenate([rng.choice(fi, k // 2, replace=False), rng.choice(ri, k // 2, replace=False)])
        test = np.setdiff1d(np.arange(len(y)), cal)
        c = best_cut(s[cal], y[cal])
        pred = (s[test] > c).astype(int)
        accs.append((pred == y[test]).mean())
        recs.append(pred[y[test] == 1].mean())
    return round(100 * float(np.mean(accs)), 1), round(100 * float(np.mean(recs)), 1)


def report(name, rows):
    y = np.array([1 if r['truth'] == 'fake' else 0 for r in rows])
    scores = {'explainer p_fake': np.array([r['p_fake'] for r in rows]),
              'detector p_det': np.array([r['p_det'] for r in rows])}
    scores['average of both'] = (scores['explainer p_fake'] + scores['detector p_det']) / 2
    rng = np.random.default_rng(SEED)
    print(f'\n== {name}  (n={len(y)}, fakes={int(y.sum())})')
    if min(y.sum(), (1 - y).sum()) < 20:
        print('   (skipped: needs at least 20 real and 20 fake images)')
        return
    print(f"{'score':18}{'AUC':>7}{'acc@0.5':>9}{'recall@0.5':>12}{'acc@10-shot':>13}{'recall':>8}{'acc@20-shot':>13}{'recall':>8}")
    for k, s in scores.items():
        a10, r10 = k_shot(s, y, 10, rng)
        a20, r20 = k_shot(s, y, 20, rng)
        pred = (s > 0.5).astype(int)
        print(f"{k:18}{auc(s, y):>7.3f}{100 * (pred == y).mean():>9.1f}{100 * pred[y == 1].mean():>12.1f}"
              f"{a10:>13}{r10:>8}{a20:>13}{r20:>8}")


def main(a):
    for item in a.runs:
        name, path = item.split('=', 1)
        rows = [json.loads(l) for l in open(path)]
        rows = [r for r in rows if r['condition'] == 'original' and r['hint'] == 'none']
        report(name, rows)
        if any('_fs_' in r['image'] or '_fa_' in r['image'] for r in rows):
            for t in ['fs', 'fa']:
                sub = [r for r in rows if f'_{t}_' in r['image']]
                if sub:
                    report(f'{name} / {t}', sub)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True, help='NAME=path.jsonl ...')
    main(p.parse_args())
