"""
Training extension 4: AUTOMATIC REFEREE SELECTION - learn, for each image, which image-only detector to trust.
CPU, ~2-4 min.

Referees: Effort, GenD, Xception, UCF and the M2F2-Det head. For each referee r a logistic regression predicts
P(r's verdict is correct) from all referee scores, their confidences and the probe midpoint/gap; the selector
answers with the referee of highest predicted correctness and ranks images by that probability.
Baselines fitted on the same training folds: BEST (the single referee with the best training accuracy),
ENS2 (Effort + GenD), ENS5 (all five, standardised), ORACLE (correct if any referee is correct; upper bound).
Evaluation: 5-fold cross-validation inside each dataset (grouped by source video on DD-VQA), 5 repeats.
This uses ~80% of each dataset's labels for training, so it asks "is per-image selection learnable at all?",
not "does it work with 20 labels". Also: DD-VQA -> TriDF / Celeb-DF transfer (standardised on the target).
Outputs (new folder): referee_select_results.json, referee_select_summary.txt

Usage (from the code folder):
  python referee_select.py --set "DDVQA|main=..|stab=..|refs=effort=..;gend=..;xception=..;ucf=..|grouped" \
      --set "TriDF|..." --set "CelebDF|..." --out ../results/referee_select
"""
import os
import json
import argparse
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression

from train_common import (parse_set, dataset_args, best_cut, ranked, ranked_balanced, curve_stats, group_folds,
                          stratified_folds)

warnings.filterwarnings('ignore')
NEED = ['effort', 'gend', 'xception', 'ucf']


def ref_matrix(D):
    names = NEED + ['m2f2']
    return np.c_[[D[k] for k in NEED] + [D['lM']]].T, names


class Selector:
    def __init__(self, D):
        R, self.names = ref_matrix(D)
        y = D['y']
        self.mu, self.sd = R.mean(0), R.std(0) + 1e-6
        Z = (R - self.mu) / self.sd
        self.t = np.array([best_cut(Z[:, j], y) for j in range(Z.shape[1])])
        V = (Z > self.t).astype(int)
        self.best = int(np.argmax((V == y[:, None]).mean(0)))
        self.t2 = best_cut(Z[:, :2].mean(1), y)
        self.t5 = best_cut(Z.mean(1), y)
        X = self.design(Z, D)
        self.models = []
        for j in range(Z.shape[1]):
            c = (V[:, j] == y).astype(int)
            self.models.append(None if c.min() == c.max() else LogisticRegression(C=0.5, max_iter=2000).fit(X, c))
            if c.min() == c.max():
                self.models[-1] = float(c.mean())

    def design(self, Z, D):
        mid, gap = (D['lR'] + D['lF']) / 2, np.abs(D['lF'] - D['lR'])
        return np.c_[Z, np.abs(Z - getattr(self, 't', 0)), (mid - mid.mean()) / (mid.std() + 1e-6),
                     (gap - gap.mean()) / (gap.std() + 1e-6)]

    def predict(self, D, own_stats=False):
        R, _ = ref_matrix(D)
        mu, sd = (R.mean(0), R.std(0) + 1e-6) if own_stats else (self.mu, self.sd)
        Z = (R - mu) / sd
        V = (Z > self.t).astype(int)
        X = self.design(Z, D)
        P = np.c_[[m.predict_proba(X)[:, 1] if not isinstance(m, float) else np.full(len(Z), m)
                   for m in self.models]].T
        pick = P.argmax(1)
        out = {'SELECT': (V[np.arange(len(Z)), pick], P.max(1)),
               'BEST': (V[:, self.best], np.abs(Z[:, self.best] - self.t[self.best])),
               'ENS2': ((Z[:, :2].mean(1) > self.t2).astype(int), np.abs(Z[:, :2].mean(1) - self.t2)),
               'ENS5': ((Z.mean(1) > self.t5).astype(int), np.abs(Z.mean(1) - self.t5))}
        return out, pick, V


def evaluate(pred, y, rng):
    res = {}
    for s, (ans, conf) in pred.items():
        m = curve_stats(ranked(conf, rng), ans, y)
        m['acc@100'] = 100 * float((ans == y).mean())
        res[s] = {k: round(v, 2) for k, v in m.items() if k in ('aurc', 'acc@100', 'acc@40', 'bal@40', 'real@40')}
        if s in ('SELECT', 'ENS5', 'ENS2'):
            mb = curve_stats(ranked_balanced(conf, ans, rng), ans, y)
            res[s + '-BAL'] = {k: round(v, 2) for k, v in mb.items() if k in ('aurc', 'acc@40', 'bal@40', 'real@40')}
    return res


def cross_val(D, repeats=5):
    y, n = D['y'], len(D['y'])
    per, picks, oracle = [], np.zeros((repeats, n), int), []
    for r in range(repeats):
        rng = np.random.default_rng(20 + r)
        f = group_folds(D['groups'], 5, rng) if len(np.unique(D['groups'])) < n else stratified_folds(y, 5, rng)
        pred = {k: (np.zeros(n, int), np.zeros(n)) for k in ['SELECT', 'BEST', 'ENS2', 'ENS5']}
        anyc = np.zeros(n, bool)
        for j in range(5):
            tr, te = np.where(f != j)[0], np.where(f == j)[0]
            sub = lambda idx: {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in D.items()}
            S = Selector(sub(tr))
            p, pick, V = S.predict(sub(te))
            for k, (a, c) in p.items():
                pred[k][0][te], pred[k][1][te] = a, c
            picks[r, te] = pick
            anyc[te] = (V == y[te][:, None]).any(1)
        per.append(evaluate(pred, y, np.random.default_rng(7 + r)))
        oracle.append(100 * anyc.mean())
    agg = {s: {k: round(float(np.mean([p[s][k] for p in per])), 2) for k in per[0][s]} for s in per[0]}
    sd = {s: {k: round(float(np.std([p[s][k] for p in per])), 2) for k in per[0][s]} for s in per[0]}
    names = ref_matrix(D)[1]
    share = {names[j]: round(100 * float((picks == j).mean()), 1) for j in range(len(names))}
    return {'mean_over_repeats': agg, 'sd_over_repeats': sd, 'oracle_acc@100': round(float(np.mean(oracle)), 1),
            'selected_share_pct': share}


def main(a):
    sets = [parse_set(s) for s in a.set]
    for D in sets:
        miss = [k for k in NEED if k not in D]
        if miss:
            raise SystemExit(f"{D['name']}: missing referee(s) {miss} in refs=")
    R = {}
    for D in sets:
        R[D['name']] = {'n': len(D['y']), 'cross_validation': cross_val(D)}
        print(D['name'], 'done', flush=True)
    S = Selector(sets[0])
    for D in sets[1:]:
        p, pick, _ = S.predict(D, own_stats=True)
        R[D['name']]['transfer_from_' + sets[0]['name']] = evaluate(p, D['y'], np.random.default_rng(7))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'referee_select_results.json'), 'w') as f:
        json.dump(R, f, indent=2)
    L = ['AUTOMATIC REFEREE SELECTION (per-image choice among Effort, GenD, Xception, UCF, M2F2 head)',
         'Cross-validation inside each dataset, mean over 5 repeats (SD over repeats). AURC: lower is better.', '']
    for name, r in R.items():
        cv = r['cross_validation']
        L.append(f"{name} (n={r['n']}): oracle accuracy {cv['oracle_acc@100']:.1f}%; selected share {cv['selected_share_pct']}")
        L.append(f"{'system':12}{'acc@100':>10}{'AURC':>10}{'acc@40':>10}{'bal@40':>10}")
        for s, m in cv['mean_over_repeats'].items():
            L.append(f"{s:12}{m.get('acc@100', float('nan')):>10.1f}{m['aurc']:>10.1f}{m['acc@40']:>10.1f}{m['bal@40']:>10.1f}"
                     f"   (SD AURC {cv['sd_over_repeats'][s]['aurc']:.1f})")
        for k, v in r.items():
            if k.startswith('transfer'):
                L.append(f'  {k}: ' + '; '.join(f"{s} AURC {m['aurc']:.1f} acc@40 {m['acc@40']:.1f}" for s, m in v.items()))
        L.append('')
    txt = '\n'.join(L)
    print('\n' + txt)
    with open(os.path.join(a.out, 'referee_select_summary.txt'), 'w') as f:
        f.write(txt + '\n')
    print(f'wrote {a.out}/referee_select_results.json, referee_select_summary.txt')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    dataset_args(p)
    p.add_argument('--out', default='../results/referee_select')
    main(p.parse_args())
