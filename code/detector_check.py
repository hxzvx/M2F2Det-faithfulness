"""
Detector-only results for several image folders, side by side. CPU, seconds.
Reads the mb_c40_test.npz files written by detector_map_extract(_v2).py.

For each run: accuracy at 0.5, AUC, how many images are called fake, fakes caught; TriDF runs also per type.

Usage: python detector_check.py --runs DDVQA=<npz> DDVQA_reenc=<npz> TriDF_ours=<npz> TriDF_orig=<npz> TriDF_crop=<npz>
"""
import argparse

import numpy as np


def auc(s, y):
    pos, neg = s[y == 1][:, None], s[y == 0][None]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def row(name, s, y):
    pred = (s > 0.5).astype(int)
    print(f"{name:22}{len(y):>5}{100 * (pred == y).mean():>9.1f}{auc(s, y):>8.3f}"
          f"{int(pred.sum()):>11}{100 * pred[y == 1].mean():>14.1f}")


def main(a):
    print(f"{'run':22}{'n':>5}{'acc@0.5':>9}{'AUC':>8}{'call fake':>11}{'fakes caught':>14}")
    for item in a.runs:
        name, path = item.split('=', 1)
        d = np.load(path, allow_pickle=True)
        names = [str(x) for x in d['images']]
        y = np.array([0 if n.startswith('5') else 1 for n in names])
        s = d['probs'][:, 1]
        row(name, s, y)
        for t in ('fs', 'fa'):
            idx = np.array([f'_{t}_' in n for n in names])
            if idx.any():
                row(f'  {name}/{t}', s[idx], y[idx])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True, help='NAME=path/to/mb_c40_test.npz ...')
    main(p.parse_args())
