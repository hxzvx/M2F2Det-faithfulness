"""
A trained "when to trust M2F2-Det" model, following the calibrator of
  Kamath, Jia & Liang, "Selective Question Answering under Domain Shift", ACL 2020.
Runs on a laptop in a few minutes. No GPU. Needs: pip3 install scikit-learn

What Kamath et al. do, and what we do here (same steps):
  1. The base model is fixed. A separate classifier, the calibrator, is trained to predict
     whether the base model's answer is correct. Its probability is the confidence; the system
     abstains when it is low.                         -> base model = M2F2-Det, unchanged.
  2. Calibrator = random forest (scikit-learn) on seven features from the base model's output
     (they use top-5 softmax probabilities, passage length, answer length).
                                                      -> our seven features, all from M2F2-Det:
     LLM p(fake), LLM confidence, detector p(fake), detector confidence, |detector - LLM|,
     whether the detector agrees with the answer, and the probability mass on "real"/"fake".
  3. Training data = held-out in-domain examples + examples from a known shifted distribution.
                                                      -> original images + the edited images
     of our region test (augmentation). The label is the provenance of the original image:
     edits of a fake keep "fake"; for real faces only the control edits (a patch of plain skin)
     are used, since removing a whole part from a real face would make it partly manipulated.
     Sensitivity checks: control edits only for both classes; no whole-face edits.
  4. 10 random splits; hyperparameters chosen by grid search on a validation set.
                                                      -> 5-fold cross-validation repeated 10 times,
     grouped by source video (Roberts et al., Ecography 2017): images that share a video id
     (e.g. 5_035, 0_035_036, 1_035_036) and all their edits stay in one fold, so each image is
     tested on a model that never saw its source videos. 20% of the training groups form the
     validation set for the grid search.
  5. They also tried logistic regression and an MLP (slightly worse) and removed features.
                                                      -> same ablations, plus no augmentation.
  6. Evaluation: risk-coverage curve, its area (AUC, lower is better) and the maximum coverage
     at a target accuracy; baseline = the model's own top probability (MaxProb).
                                                      -> same; baseline = LLM confidence, plus our
     training-free disagreement rule. Paired bootstrap over source-video groups (2,000 resamples).
  This is an adaptation of Kamath et al., not a reproduction: our features, augmentation and
  splits are our own design choices.

Base answer whose correctness is predicted:
  original images - M2F2-Det's own free-text answer (DDVQA_det_c40.jsonl), as in the paper;
  edited images   - p(fake) > 0.5 after "The image is" (agrees with the free text on 93.6%).

Usage (Mac, in the folder with the files):
  python3 calibrator.py --raw causal_raw.jsonl --det DDVQA_det_c40.jsonl --out calibrator
Writes: calibrator/calibrator_results.json, calibrator/training_curves.png,
        calibrator/risk_coverage.png, calibrator/oof_confidence.json
"""
import os
import json
import argparse
import warnings
from collections import defaultdict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.exceptions import ConvergenceWarning

import os, sys
_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, os.path.join(_ROOT, 'common'))   # shared code of the repository
from verdicts import llm_verdict, image_of, risk_coverage

warnings.filterwarnings('ignore', category=ConvergenceWarning)

ALL = ['p_llm', 'conf_llm', 'p_det', 'conf_det', 'gap', 'det_agrees', 'mass']
GRIDS = {  # searched on the validation faces of each training fold (fixed in advance)
    'rf': [dict(max_depth=d, min_samples_leaf=m) for d in (3, 6, None) for m in (5, 20)],
    'lr': [dict(C=c) for c in (0.01, 0.1, 1, 10)],
    'mlp': [dict(alpha=a) for a in (1e-4, 1e-2)],
}
N_TREES, MLP_EPOCHS = 100, 200
CONFIGS = {  # name: (features, augmentation, model, training target)
    # 'prob' changes the TRAINING rows only (target and det_agrees use p_llm > 0.5 for every
    # training row); validation and test always use the model's free-text answer, which is the
    # answer a user sees. It is a training-target sensitivity check.
    'MAIN: random forest, 7 features, augmented': (ALL, 'aug', 'rf', 'free'),
    'no augmentation': (ALL, 'none', 'rf', 'free'),
    'augmentation: inpainting edits only': (ALL, 'aug_lama', 'rf', 'free'),
    'augmentation: control edits only, both classes': (ALL, 'aug_ctrl_both', 'rf', 'free'),
    'augmentation: no whole-face edits': (ALL, 'aug_no_face', 'rf', 'free'),
    'training target: probability answer for all training rows': (ALL, 'aug', 'rf', 'prob'),
    'no detector features (LLM only)': (['p_llm', 'conf_llm', 'mass'], 'aug', 'rf', 'free'),
    'no agreement features (no gap, no det_agrees)': (['p_llm', 'conf_llm', 'p_det', 'conf_det', 'mass'], 'aug', 'rf', 'free'),
    'logistic regression instead of forest': (ALL, 'aug', 'lr', 'free'),
    'MLP (16 hidden) instead of forest': (ALL, 'aug', 'mlp', 'free'),
}


# ------------------------------------------------------------------ data
def feats(p_llm, p_det, answer, mass):
    return {'p_llm': p_llm, 'conf_llm': abs(p_llm - .5) * 2, 'p_det': p_det, 'conf_det': abs(p_det - .5) * 2,
            'gap': abs(p_det - p_llm), 'det_agrees': float((p_det > .5) == answer), 'mass': mass}


def load(raw_path, det_path):
    by_face = defaultdict(list)
    for l in open(raw_path):
        r = json.loads(l)
        by_face[r['image']].append(r)
    orig = {}
    for x in map(json.loads, open(det_path)):
        v = llm_verdict(x['text'])
        if v is not None:
            orig[image_of(x)] = int(v == 'fake')
    faces = sorted(f for f in by_face if f in orig and any(r['op'] == 'none' for r in by_face[f]))
    y = np.array([0 if f.startswith('5') else 1 for f in faces])
    rows = {}
    for i, f in enumerate(faces):
        out = []
        for r in by_face[f]:
            clean = r['op'] == 'none'
            ans = orig[f] if clean else int(r['p_llm'] > .5)
            ans_p = int(r['p_llm'] > .5)          # probability-defined answer (same rule for all rows)
            out.append({'clean': clean, 'op': r['op'], 'target': r['target'],
                        'x': feats(r['p_llm'], r['p_det'], ans, r.get('mass', 1.0)), 'correct': int(ans == y[i]),
                        'x_p': feats(r['p_llm'], r['p_det'], ans_p, r.get('mass', 1.0)), 'correct_p': int(ans_p == y[i])})
        rows[i] = out
    return faces, y, orig, rows


def use_row(r, label, aug):
    if r['clean']:
        return True
    if aug == 'none' or (aug == 'aug_lama' and r['op'] != 'lama'):
        return False
    if aug == 'aug_ctrl_both':                     # same kind of edit for both classes
        return r['target'].startswith('ctrl_')
    if aug == 'aug_no_face' and r['target'] == 'face':
        return False
    return label == 1 or r['target'].startswith('ctrl_')


def source_groups(faces):
    """Connected groups of images that share a source-video id. Real '5_XXX' uses video XXX;
    fake 'P_AAA_BBB' uses target video AAA and source video BBB. All images in a group stay in
    the same fold, so the calibrator is never tested on a video it was trained on."""
    par = {}

    def find(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for fn in faces:
        ids = fn[:-4].split('_')[1:]
        for i in ids[1:]:
            par[find(ids[0])] = find(i)
        find(ids[0])
    roots = sorted({find(fn[:-4].split('_')[1]) for fn in faces})
    return np.array([roots.index(find(fn[:-4].split('_')[1])) for fn in faces])


def matrix(ids, y, rows, cols, aug=None, target='free'):
    xk, ck = ('x', 'correct') if target == 'free' else ('x_p', 'correct_p')
    X, t = [], []
    for i in ids:
        for r in rows[i]:
            if (aug is None and r['clean']) or (aug is not None and use_row(r, y[i], aug)):
                X.append([r[xk][c] for c in cols]); t.append(r[ck])
    return np.array(X, float), np.array(t, int)


# ------------------------------------------------------------------ models
def make(kind, params, seed):
    if kind == 'rf':
        return RandomForestClassifier(n_estimators=N_TREES, random_state=seed, n_jobs=-1, **params)
    if kind == 'lr':
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **params))
    return make_pipeline(StandardScaler(), MLPClassifier((16,), max_iter=MLP_EPOCHS, random_state=seed, **params))


def p_correct(model, X):
    c = list(model.classes_)
    return model.predict_proba(X)[:, c.index(1)] if 1 in c else np.zeros(len(X))


def aurc(correct, score):
    return risk_coverage(np.asarray(correct, float), np.asarray(score, float))[2]


def mlp_curve(Xtr, ttr, Xva, tva, alpha, seed):
    """Train/validation loss and accuracy per epoch (for the training-curve figure)."""
    sc = StandardScaler().fit(Xtr)
    m = MLPClassifier((16,), alpha=alpha, random_state=seed)
    out = []
    for _ in range(MLP_EPOCHS):
        m.partial_fit(sc.transform(Xtr), ttr, classes=[0, 1])
        ptr, pva = m.predict_proba(sc.transform(Xtr))[:, 1], m.predict_proba(sc.transform(Xva))[:, 1]
        ll = lambda p, t: float(-np.mean(t * np.log(np.clip(p, 1e-7, 1)) + (1 - t) * np.log(np.clip(1 - p, 1e-7, 1))))
        out.append([ll(ptr, ttr), ll(pva, tva), float(((ptr > .5) == ttr).mean()), float(((pva > .5) == tva).mean())])
    return np.array(out)


def tree_curve(rf, Xtr, ttr, Xva, cva):
    """Train and validation AURC as trees are added (training curve of a random forest)."""
    k_list = [1, 2, 3, 5, 10, 20, 30, 50, 75, 100]
    P_tr = np.stack([t.predict_proba(Xtr)[:, list(rf.classes_).index(1)] for t in rf.estimators_])
    P_va = np.stack([t.predict_proba(Xva)[:, list(rf.classes_).index(1)] for t in rf.estimators_])
    return np.array([[aurc(ttr, P_tr[:k].mean(0)), aurc(cva, P_va[:k].mean(0))] for k in k_list]), k_list


# ------------------------------------------------------------------ evaluation
def max_cov(correct, score, target):
    cov, risk, _ = risk_coverage(np.asarray(correct, float), np.asarray(score, float))
    ok = np.where(1 - risk >= target - 1e-12)[0]
    return round(100 * float(cov[ok.max()]), 1) if len(ok) else 0.0


def report(correct, score, cov_rule):
    cov, risk, au = risk_coverage(np.asarray(correct, float), np.asarray(score, float))
    k = int(round(cov_rule * len(correct)))
    return {'aurc': round(au, 4), 'max_coverage_at_90pct_acc': max_cov(correct, score, .90),
            'max_coverage_at_95pct_acc': max_cov(correct, score, .95),
            f'acc_at_{int(round(100 * cov_rule))}pct_coverage': round(100 * (1 - risk[k - 1]), 2)}


N_BOOT = 2000


def boot_aurc_diff(correct, s1, s2, groups, n=N_BOOT, seed=0):
    """Paired bootstrap over source-video groups (whole groups are resampled)."""
    rng = np.random.default_rng(seed)
    members = [np.where(groups == g)[0] for g in np.unique(groups)]
    d = []
    for _ in range(n):
        i = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
        d.append(aurc(correct[i], s1[i]) - aurc(correct[i], s2[i]))
    return [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]


def folds(groups, k, rng):
    """k folds of whole source-video groups, filled greedily so the folds have similar sizes."""
    g_ids = rng.permutation(np.unique(groups))
    sizes = np.zeros(k)
    assign = {}
    for g in sorted(g_ids, key=lambda g: -(groups == g).sum()):   # largest groups first
        j = int(np.argmin(sizes + rng.random(k) * 1e-3))
        assign[g] = j
        sizes[j] += (groups == g).sum()
    return np.array([assign[g] for g in groups])


def main(a):
    faces, y, orig, rows = load(a.raw, a.det)
    n = len(faces)
    ans = np.array([orig[f] for f in faces])
    correct = (ans == y).astype(int)
    Xc, _ = matrix(range(n), y, rows, ALL)
    p_llm, p_det = Xc[:, 0], Xc[:, 2]
    agree = (p_det > .5) == (ans == 1)
    cov_rule = float(agree.mean())
    s_maxprob = np.abs(p_llm - .5)
    s_rule = agree * 10 + np.abs(p_llm - .5)
    n_aug = sum(use_row(r, y[i], 'aug') and not r['clean'] for i in rows for r in rows[i])
    print(f'faces {n} ({(y == 0).sum()} real, {(y == 1).sum()} fake); M2F2-Det accuracy {100 * correct.mean():.1f}%; '
          f'augmented training rows available {n_aug}', flush=True)

    R = {'n_faces': n, 'n_augmented_rows': n_aug, 'm2f2det_accuracy': round(100 * correct.mean(), 2),
         'coverage_of_disagreement_rule': round(cov_rule, 4), 'repeats': a.repeats, 'folds': a.k,
         'baselines': {'MaxProb (LLM confidence)': report(correct, s_maxprob, cov_rule),
                       'detector confidence': report(correct, np.abs(p_det - .5), cov_rule),
                       'disagreement rule (ours, no training)': report(correct, s_rule, cov_rule)},
         'calibrators': {}}
    groups = source_groups(faces)
    R['n_source_groups'] = int(len(np.unique(groups)))
    curves = defaultdict(list)
    main_score = None
    all_scores, fold_ids = {}, []

    for name, (cols, aug, kind, target) in CONFIGS.items():
        S = np.zeros((a.repeats, n))
        chosen = []
        for rep in range(a.repeats):
            rng = np.random.default_rng(1000 + rep)
            f = folds(groups, a.k, rng)
            if name.startswith('MAIN'):
                fold_ids.append(f.tolist())
            for k in range(a.k):
                te, tr_all = np.where(f == k)[0], np.where(f != k)[0]
                tr_groups = rng.permutation(np.unique(groups[tr_all]))
                va_groups = set(tr_groups[:max(1, int(round(.2 * len(tr_groups))))])
                va = np.array([i for i in tr_all if groups[i] in va_groups])
                tr = np.setdiff1d(tr_all, va)
                Xtr, ttr = matrix(tr, y, rows, cols, aug, target)
                Xva, cva = matrix(va, y, rows, cols)
                # grid search on the validation faces (original images only), criterion = AURC
                best = min(GRIDS[kind], key=lambda p: aurc(cva, p_correct(make(kind, p, rep).fit(Xtr, ttr), Xva)))
                chosen.append(best)
                if name.startswith('MAIN') or name == 'no augmentation':
                    rf = make('rf', best, rep).fit(Xtr, ttr)
                    tc, k_list = tree_curve(rf, Xtr, ttr, Xva, cva)
                    curves['trees ' + name].append(tc)
                if name.startswith('MLP') and rep < 3:
                    curves['mlp'].append(mlp_curve(Xtr, ttr, Xva, cva, best['alpha'], rep))
                # final model on all training faces (train + validation)
                Xall, tall = matrix(tr_all, y, rows, cols, aug, target)
                S[rep, te] = p_correct(make(kind, best, rep).fit(Xall, tall), matrix(te, y, rows, cols)[0])
        s = S.mean(0)
        all_scores[name] = S
        res = report(correct, s, cov_rule)
        res['aurc_per_repeat_mean_sd'] = [round(float(np.mean([aurc(correct, S[r]) for r in range(a.repeats)])), 4),
                                          round(float(np.std([aurc(correct, S[r]) for r in range(a.repeats)])), 4)]
        res['aurc_minus_maxprob_ci95'] = boot_aurc_diff(correct, s, s_maxprob, groups)
        res['aurc_minus_rule_ci95'] = boot_aurc_diff(correct, s, s_rule, groups)
        res['aurc_minus_detector_conf_ci95'] = boot_aurc_diff(correct, s, np.abs(p_det - .5), groups)
        if name.startswith('MAIN'):
            res['note'] = 'averaged out-of-fold scores of 10 repeats; aurc_per_repeat is the single-repeat value'
        res['most_chosen_hyperparameters'] = max(map(json.dumps, chosen), key=[json.dumps(c) for c in chosen].count)
        R['calibrators'][name] = res
        if name.startswith('MAIN'):
            main_score = s
        print(f'{name:48s} AURC {res["aurc"]:.4f}  maxcov@95 {res["max_coverage_at_95pct_acc"]:5.1f}%', flush=True)

    if hasattr(RandomForestClassifier, 'feature_importances_'):
        Xall, tall = matrix(range(n), y, rows, ALL, 'aug')
        rf = make('rf', json.loads(R['calibrators'][list(CONFIGS)[0]]['most_chosen_hyperparameters']), 0).fit(Xall, tall)
        R['feature_importance_main'] = {c: round(float(v), 3) for c, v in zip(ALL, rf.feature_importances_)}

    main_name = list(CONFIGS)[0]
    for other in ('no augmentation', 'augmentation: control edits only, both classes',
                  'training target: probability answer for all training rows'):
        R['calibrators'][other]['aurc_minus_main_ci95'] = boot_aurc_diff(
            correct, all_scores[other].mean(0), main_score, groups)
    R['bootstrap'] = f'{N_BOOT} resamples of whole source-video groups; scores are fixed (no retraining inside the bootstrap)'
    R['baseline_rule_minus_detector_conf_ci95'] = boot_aurc_diff(correct, s_rule, np.abs(p_det - .5), groups)
    R['baseline_rule_minus_maxprob_ci95'] = boot_aurc_diff(correct, s_rule, s_maxprob, groups)

    os.makedirs(a.out, exist_ok=True)
    json.dump(R, open(os.path.join(a.out, 'calibrator_results.json'), 'w'), indent=2)
    json.dump({f: float(v) for f, v in zip(faces, main_score)},
              open(os.path.join(a.out, 'oof_confidence.json'), 'w'), indent=1)
    json.dump({'faces': faces, 'source_group': groups.tolist(), 'fold_ids_main_per_repeat': fold_ids,
               'scores_per_repeat': {k: v.tolist() for k, v in all_scores.items()},
               'training_curves': {k: np.stack(v).mean(0).tolist() for k, v in curves.items()}},
              open(os.path.join(a.out, 'calibrator_full_outputs.json'), 'w'))
    print(json.dumps(R['baselines'], indent=2))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.7))
    for key, col, lab in (('trees MAIN: random forest, 7 features, augmented', 'tab:blue', 'augmented (main)'),
                          ('trees no augmentation', 'tab:orange', 'no augmentation')):
        C = np.stack(curves[key]).mean(0)
        ax[0].plot(k_list, C[:, 0], '--', c=col, lw=1, label=f'{lab}, train')
        ax[0].plot(k_list, C[:, 1], '-o', c=col, ms=3, lw=1.6, label=f'{lab}, validation')
    ax[0].set(xscale='log', xlabel='number of trees', ylabel='AURC (lower is better)',
              title='Random forest calibrator')
    ax[0].legend(fontsize=7.5)
    if curves['mlp']:
        C = np.stack(curves['mlp']).mean(0); x = np.arange(1, len(C) + 1)
        ax[1].plot(x, C[:, 0], '--', c='tab:green', lw=1, label='train loss')
        ax[1].plot(x, C[:, 1], c='tab:green', lw=1.6, label='validation loss')
        ax2 = ax[1].twinx()
        ax2.plot(x, 100 * C[:, 2], '--', c='tab:purple', lw=1, label='train accuracy')
        ax2.plot(x, 100 * C[:, 3], c='tab:purple', lw=1.6, label='validation accuracy')
        ax2.set_ylabel('accuracy of "is the answer correct?" (%)')
        ax[1].set(xlabel='epoch', ylabel='cross-entropy loss', title='MLP calibrator (ablation)')
        h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax[1].legend(h1 + h2, l1 + l2, fontsize=7.5, loc='center right')
    plt.tight_layout(); plt.savefig(os.path.join(a.out, 'training_curves.png'), dpi=200); plt.close()

    plt.figure(figsize=(5.2, 3.9))
    for lab, sc, st in (('MaxProb (LLM confidence)', s_maxprob, ':'), ('disagreement rule', s_rule, '--'),
                        ('trained calibrator (main)', main_score, '-')):
        c, r, au = risk_coverage(correct.astype(float), sc)
        plt.plot(100 * c, 100 * r, st, lw=1.8, label=f'{lab}, AURC {au:.3f}')
    plt.xlabel('coverage (% of images answered)'); plt.ylabel('error on answered images (%)')
    plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(os.path.join(a.out, 'risk_coverage.png'), dpi=200)
    print('saved to', a.out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default='causal_raw.jsonl')
    ap.add_argument('--det', default='DDVQA_det_c40.jsonl')
    ap.add_argument('--out', default='calibrator')
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--repeats', type=int, default=10)
    main(ap.parse_args())
