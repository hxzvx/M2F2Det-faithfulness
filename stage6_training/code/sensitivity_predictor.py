"""
Training extension 3: predict which images are PROMPT-SENSITIVE before running the two probes.   CPU, ~3-5 min.

Why: the gate runs two extra probe queries per image (+0.6 s, +35% time). If a model can tell from cheap,
probe-free signals that an image is stable, those probes could be skipped.
Target (no human labels needed): sensitivity = |logit pF - logit pR|, how far one sentence moves the model;
an image is "sensitive" if its sensitivity is above the median of its dataset.
Features (no probe, no user wording): no-hint explainer logit and confidence, probability mass on "real"/"fake",
M2F2-Det head logit, Effort (and GenD) logits, explainer-detector disagreement.
Models: logistic regression and a small MLP (16-8, trained epoch by epoch for the training curves).
Evaluation
  within each dataset   5-fold cross-validation (grouped by source video on DD-VQA), 3 repeats; AUC with a
                        bootstrap interval. Allowed on TriDF / Celeb-DF because the target needs no labels.
  transfer              trained on DD-VQA, applied to TriDF / Celeb-DF (features standardised on the target set).
  skipping policy       skip the probes for the 25% / 50% of images predicted most stable and answer them with the
                        referee; gate thresholds from 10 real + 10 fake labelled images (200 draws): coverage and
                        accuracy of the gate with and without skipping, sensitive images skipped, time saved.
Outputs (new folder): sensitivity_results.json, sensitivity_summary.txt, sensitivity_curves.png

Usage (from the code folder):
  python sensitivity_predictor.py --set "DDVQA|main=..|stab=..|refs=effort=..;gend=..|grouped" \
      --set "TriDF|..." --set "CelebDF|..." --out ../results/sensitivity_predictor
"""
import os
import json
import argparse
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from train_common import (parse_set, dataset_args, sig, auc, best_cut, group_folds, stratified_folds, subset,
                          PALETTE, setup_matplotlib)

warnings.filterwarnings('ignore')
SEC_PROBE = 0.30          # measured: one probe verdict query (timing job)
SEC_BASE = 1.69           # measured: no-hint answer without the gate
EPOCHS = 150


def features(D):
    cols = [D['lN'], np.abs(sig(D['lN']) - .5), D['mass'], D['lM'], D['effort'],
            np.abs(D['lN'] - D['lM']), np.abs(D['lN'] - D['effort'])]
    names = ['explainer_logit', 'explainer_conf', 'mass_real_fake', 'm2f2_head', 'effort',
             'disagree_m2f2', 'disagree_effort']
    if 'gend' in D:
        cols.append(D['gend'])
        names.append('gend')
    return np.c_[cols].T, names


def target(D):
    gap = np.abs(D['lF'] - D['lR'])
    return (gap > np.median(gap)).astype(int), gap


def mlp_fit(Xtr, ttr, Xva=None, tva=None, seed=0):
    m = MLPClassifier((16, 8), alpha=1e-2, learning_rate_init=1e-2, random_state=seed)
    curve = []
    for _ in range(EPOCHS):
        m.partial_fit(Xtr, ttr, classes=[0, 1])
        if Xva is not None:
            ll = lambda p, t: float(-np.mean(t * np.log(np.clip(p, 1e-7, 1)) + (1 - t) * np.log(np.clip(1 - p, 1e-7, 1))))
            ptr, pva = m.predict_proba(Xtr)[:, 1], m.predict_proba(Xva)[:, 1]
            curve.append([ll(ptr, ttr), ll(pva, tva), auc(ptr, ttr), auc(pva, tva)])
    return m, np.array(curve)


def oof_scores(D, repeats, keep_curve):
    X, _ = features(D)
    u, _ = target(D)
    n = len(u)
    out = {'LR': np.zeros(n), 'MLP': np.zeros(n)}
    curve = None
    for r in range(repeats):
        rng = np.random.default_rng(10 + r)
        f = group_folds(D['groups'], 5, rng) if len(np.unique(D['groups'])) < n else stratified_folds(u, 5, rng)
        for j in range(5):
            tr, te = np.where(f != j)[0], np.where(f == j)[0]
            sc = StandardScaler().fit(X[tr])
            out['LR'][te] += LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[tr]), u[tr]) \
                .predict_proba(sc.transform(X[te]))[:, 1] / repeats
            m, cv = mlp_fit(sc.transform(X[tr]), u[tr], sc.transform(X[te]), u[te], seed=r)
            out['MLP'][te] += m.predict_proba(sc.transform(X[te]))[:, 1] / repeats
            if keep_curve and r == 0 and j == 0:
                curve = cv
    return out, curve


def boot_auc(s, y, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    v = [auc(s[i], y[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return [round(float(np.nanpercentile(v, 2.5)), 3), round(float(np.nanpercentile(v, 97.5)), 3)]


def skip_policy(D, score, draws=200):
    """Gate (fix_probe rule) with probes skipped for the images predicted most stable."""
    y = D['y']
    fi, ri = np.where(y == 1)[0], np.where(y == 0)[0]
    _, gap = target(D)
    sens = gap > np.median(gap)
    rng = np.random.default_rng(0)
    res = {}
    for skip in [0, 25, 50]:
        k = int(round(skip / 100 * len(y)))
        skipped = np.zeros(len(y), bool)
        skipped[np.argsort(score, kind='stable')[:k]] = True             # lowest predicted sensitivity
        cov, acc = [], []
        for _ in range(draws):
            cal = np.concatenate([rng.choice(fi, 10, replace=False), rng.choice(ri, 10, replace=False)])
            te = np.setdiff1d(np.arange(len(y)), cal)
            tR, tF, tD = (best_cut(D[c][cal], y[cal]) for c in ['lR', 'lF', 'effort'])
            vR, vF, vD = (D['lR'] > tR).astype(int), (D['lF'] > tF).astype(int), (D['effort'] > tD).astype(int)
            accept = np.where(skipped, True, (vR == vF) & (vR == vD))[te]
            ans = np.where(skipped, vD, vR)[te]
            cov.append(100 * accept.mean())
            acc.append(100 * (ans == y[te])[accept].mean() if accept.any() else np.nan)
        res[f'skip_{skip}'] = {'coverage': round(float(np.mean(cov)), 1), 'accuracy': round(float(np.nanmean(acc)), 1),
                               'accuracy_ci95': [round(float(np.nanpercentile(acc, 2.5)), 1),
                                                 round(float(np.nanpercentile(acc, 97.5)), 1)],
                               'sensitive_images_skipped_pct': round(100 * float((skipped & sens).sum() / max(1, sens.sum())), 1),
                               'probe_calls_saved_pct': skip,
                               'sec_per_image': round(SEC_BASE + 2 * SEC_PROBE * (1 - skip / 100), 2)}
    return res


def main(a):
    sets = [parse_set(s) for s in a.set]
    R, curves = {'features': features(sets[0])[1], 'target': 'probe gap above the dataset median'}, {}
    os.makedirs(a.out, exist_ok=True)
    for D in sets:
        u, _ = target(D)
        sc, cv = oof_scores(D, 3, keep_curve=True)
        curves[D['name']] = cv
        R[D['name']] = {'n': len(u),
                        'within': {m: {'auc': round(auc(s, u), 3), 'ci95': boot_auc(s, u)} for m, s in sc.items()},
                        'skip_policy_LR': skip_policy(D, sc['LR'])}
        print(D['name'], R[D['name']]['within'], flush=True)
    src = sets[0]
    Xs, _ = features(src)
    us, _ = target(src)
    s1 = StandardScaler().fit(Xs)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(s1.transform(Xs), us)
    mlp, _ = mlp_fit(s1.transform(Xs), us)
    for D in sets[1:]:
        X, _ = features(D)
        u, _ = target(D)
        st = StandardScaler().fit(X)                                    # label-free: target's own statistics
        R[D['name']]['transfer_from_' + src['name']] = {
            'LR': {'auc': round(auc(lr.predict_proba(st.transform(X))[:, 1], u), 3)},
            'MLP': {'auc': round(auc(mlp.predict_proba(st.transform(X))[:, 1], u), 3)}}
    R['lr_coefficients_' + src['name']] = dict(zip(R['features'], np.round(lr.coef_[0], 3).tolist()))
    with open(os.path.join(a.out, 'sensitivity_results.json'), 'w') as f:
        json.dump(R, f, indent=2, default=float)
    L = ['PROMPT-SENSITIVITY PREDICTOR (target: probe gap above the median; no human labels)', '']
    for D in sets:
        r = R[D['name']]
        L.append(f"{D['name']} (n={r['n']}): within-dataset AUC  LR {r['within']['LR']['auc']:.3f} "
                 f"{r['within']['LR']['ci95']}  MLP {r['within']['MLP']['auc']:.3f} {r['within']['MLP']['ci95']}")
        for k, v in r.items():
            if k.startswith('transfer'):
                L.append(f"    {k}: LR {v['LR']['auc']:.3f}  MLP {v['MLP']['auc']:.3f}")
        for k, v in r['skip_policy_LR'].items():
            L.append(f"    {k:8} coverage {v['coverage']:5.1f}%  accuracy {v['accuracy']:5.1f} {v['accuracy_ci95']}  "
                     f"sensitive skipped {v['sensitive_images_skipped_pct']:5.1f}%  time {v['sec_per_image']:.2f} s/image")
    txt = '\n'.join(L)
    print('\n' + txt)
    with open(os.path.join(a.out, 'sensitivity_summary.txt'), 'w') as f:
        f.write(txt + '\n')
    plt = setup_matplotlib()
    if plt is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    cv = curves[src['name']]
    e = np.arange(1, len(cv) + 1)
    ax[0].plot(e, cv[:, 0], color=PALETTE['navy'], lw=1.6, label='train')
    ax[0].plot(e, cv[:, 1], color=PALETTE['mid'], lw=1.6, ls='--', label='validation')
    ax[0].set(xlabel='epoch', ylabel='binary cross-entropy', title=f"MLP training ({src['name']}, fold 1)")
    ax[0].legend(fontsize=7)
    names = [D['name'] for D in sets]
    w = .38
    xs = np.arange(len(names))
    ax[1].bar(xs - w / 2, [R[n]['within']['LR']['auc'] for n in names], w, color=PALETTE['navy'], label='LR')
    ax[1].bar(xs + w / 2, [R[n]['within']['MLP']['auc'] for n in names], w, color=PALETTE['mid'], label='MLP')
    ax[1].axhline(.5, color=PALETTE['greyblue'], lw=1, ls=':')
    ax[1].set(xticks=xs, xticklabels=names, ylim=(.4, 1), ylabel='AUC', title='Predicting sensitive images')
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'sensitivity_curves.png'), dpi=200)
    print(f'wrote {a.out}/sensitivity_results.json, sensitivity_summary.txt, sensitivity_curves.png')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    dataset_args(p)
    p.add_argument('--out', default='../results/sensitivity_predictor')
    main(p.parse_args())
