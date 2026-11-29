"""
Training extension 1+2: a LEARNED faithfulness gate and a LEARNED detector-explainer fusion,
compared with the rule-based gate (fix_probe) and the referee baselines.   CPU only, ~5-15 min.

Inputs per image (no user wording ever enters; only the two fixed probes and image-only scores):
  10 features   lR, lF (probe logits), lD (referee logit, Effort), |lR-lF| (prompt sensitivity), (lR+lF)/2,
                |pR-.5|, |pF-.5|, |pD-.5| (confidences), S = probes agree, G = probes agree with the referee
Trained models (PyTorch, Adam, early stopping on a validation split of whole source-video groups, 5 seeds averaged):
  LFG   learnable faithfulness gate: MLP 10-16-8-1 predicts q = P(candidate verdict is correct);
        the candidate verdict is the referee's; images are answered in order of q.
  ADF   adaptive fusion: p = a(x) * sigmoid(u*mid + b) + (1 - a(x)) * sigmoid(v*lD + c), with a(x) = MLP 10-8-1
        (how much to trust the explainer probes for THIS image); trained with binary cross-entropy on the label.
  LR    logistic regression on the 10 features (the simple learned baseline).
  *-BAL the same scores, answering the most confident "fake" and "real" verdicts in equal numbers.
Baselines: REF (Effort alone), ENS2 / ENS2-BAL (Effort + GenD, best earlier system), RULE (fix_probe gate:
accept if probe R = probe F = referee, thresholds per probe), all with thresholds from the same training data.

Settings
  A  in-domain DD-VQA. Without --train-extra: 5-fold cross-validation grouped by source video, repeated 5 times
     (out-of-fold scores averaged). With --train-extra (scores of DD-VQA TRAINING-split images): trained on those,
     tested once on the untouched 144 test images.
  B  transfer to TriDF and Celeb-DF; the models never see their labels:
       zero-label   features standardised with the training statistics
       label-free   features standardised with the target set's own statistics (no labels)
       20-label     label-free standardisation + decision thresholds re-set on 10 real + 10 fake labelled images
                    (300 draws, test images resampled; paired difference to REF and to ENS2-BAL)
  Feature ablation (setting A, LFG and LR): no referee features / no probe features / no indicators / + GenD.
Outputs (new folder, nothing overwritten): learned_fusion_results.json, learned_fusion_summary.txt,
training_curves.png, risk_coverage.png, learned_fusion_models.pt

Usage (from the code folder; HPC login node or laptop, mlr512 venv):
  python learned_fusion.py --source "DDVQA|main=..|stab=..|refs=effort=..;gend=..|grouped" \
      --target "TriDF|main=..|stab=..|refs=effort=..;gend=.." --target "CelebDF|..." --out ../results/learned_fusion
  add --quick for the live demo (1 seed, 1 repeat, 50 draws: under a minute)
"""
import os
import json
import time
import argparse
import warnings

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression

from train_common import (parse_set, concat_sets, subset, sig, best_cut, auc, ranked, ranked_balanced, curve_stats,
                          acc_at, group_folds, PALETTE, setup_matplotlib)

warnings.filterwarnings('ignore')
torch.set_num_threads(4)
FEATS = ['lR', 'lF', 'lD', 'gap', 'mid', 'cR', 'cF', 'cD', 'S', 'G']
ABLATIONS = {'full': FEATS,
             'no_referee': ['lR', 'lF', 'gap', 'mid', 'cR', 'cF', 'S'],
             'no_probe': ['lD', 'cD'],
             'no_indicators': FEATS[:8],
             'plus_gend': FEATS + ['lG', 'cG']}


# ----------------------------------------------------------------------------------------------- features
def raw_features(D):
    lR, lF, lD = D['lR'], D['lF'], D['effort']
    pR, pF, pD = sig(lR), sig(lF), sig(lD)
    S = ((pR > .5) == (pF > .5)).astype(float)
    F = {'lR': lR, 'lF': lF, 'lD': lD, 'gap': np.abs(lR - lF), 'mid': (lR + lF) / 2,
         'cR': np.abs(pR - .5), 'cF': np.abs(pF - .5), 'cD': np.abs(pD - .5), 'S': S,
         'G': S * ((pR > .5) == (pD > .5))}
    if 'gend' in D:
        F['lG'], F['cG'] = D['gend'], np.abs(sig(D['gend']) - .5)
    return F


class Norm:
    def __init__(self, F, names):
        self.names = names
        X = np.c_[[F[k] for k in names]].T
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6

    def __call__(self, F):
        return (np.c_[[F[k] for k in self.names]].T - self.mu) / self.sd


# ----------------------------------------------------------------------------------------------- models
class MLP(nn.Module):
    def __init__(self, d, h=(16, 8), drop=0.1):
        super().__init__()
        L, prev = [], d
        for w in h:
            L += [nn.Linear(prev, w), nn.ReLU(), nn.Dropout(drop)]
            prev = w
        L += [nn.Linear(prev, 1)]
        self.net = nn.Sequential(*L)

    def forward(self, x):
        return self.net(x).squeeze(-1)                    # logit


class ADF(nn.Module):
    """p = a(x) sigmoid(u*mid + b) + (1-a(x)) sigmoid(v*lD + c); returns p (not a logit)."""
    def __init__(self, d, i_mid, i_ref):
        super().__init__()
        self.alpha = MLP(d, (8,), 0.1)
        self.i_mid, self.i_ref = i_mid, i_ref
        self.u, self.b = nn.Parameter(torch.tensor(1.0)), nn.Parameter(torch.tensor(0.0))
        self.v, self.c = nn.Parameter(torch.tensor(1.0)), nn.Parameter(torch.tensor(0.0))

    def parts(self, x):
        a = torch.sigmoid(self.alpha(x))
        pe = torch.sigmoid(self.u * x[:, self.i_mid] + self.b)
        pd = torch.sigmoid(self.v * x[:, self.i_ref] + self.c)
        return a, pe, pd

    def forward(self, x):
        a, pe, pd = self.parts(x)
        return a * pe + (1 - a) * pd


def train_net(kind, Xtr, ttr, Xva, tva, seed, names, max_epochs=400, patience=40):
    torch.manual_seed(seed)
    d = Xtr.shape[1]
    net = MLP(d) if kind == 'LFG' else ADF(d, names.index('mid'), names.index('lD'))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-3)
    xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ttr, dtype=torch.float32)
    xv, yv = torch.tensor(Xva, dtype=torch.float32), torch.tensor(tva, dtype=torch.float32)
    lossf = (lambda o, t: nn.functional.binary_cross_entropy_with_logits(o, t)) if kind == 'LFG' else \
            (lambda o, t: nn.functional.binary_cross_entropy(o.clamp(1e-6, 1 - 1e-6), t))
    best, best_state, wait, curve = 1e9, None, 0, []
    for ep in range(max_epochs):
        net.train()
        opt.zero_grad()
        loss = lossf(net(xt), yt)
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            otr, ova = net(xt), net(xv)
            ltr, lva = float(lossf(otr, yt)), float(lossf(ova, yv))
        curve.append([ltr, lva, auc(otr.numpy(), ttr), auc(ova.numpy(), tva)])
        if lva < best - 1e-4:
            best, wait = lva, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, np.array(curve)


def net_out(net, X, kind):
    with torch.no_grad():
        o = net(torch.tensor(X, dtype=torch.float32)).numpy()
    return sig(o) if kind == 'LFG' else o


def val_split(groups, rng, frac=.2):
    g = rng.permutation(np.unique(groups))
    va = set(g[:max(1, int(round(frac * len(g))))])
    m = np.array([x in va for x in groups])
    return np.where(~m)[0], np.where(m)[0]


class Trained:
    """Everything fitted on one training pool: standardisation, thresholds (in standardised space), nets."""
    def __init__(self, Dtr, names, seeds, rng, with_adf=True, keep_curves=False):
        self.names = names
        F = raw_features(Dtr)
        self.norm = Norm(F, names)
        X, y = self.norm(F), Dtr['y']
        self.iD = names.index('lD') if 'lD' in names else None
        self.zref = X[:, self.iD] if self.iD is not None else Norm(F, ['lD'])(F)[:, 0]
        self.t_ref = best_cut(self.zref, y)
        cand = (self.zref > self.t_ref).astype(int)
        corr = (cand == y).astype(float)
        tr, va = val_split(Dtr['groups'], rng)
        self.lfg, self.adf, self.curves = [], [], {}
        for s in seeds:
            net, cv = train_net('LFG', X[tr], corr[tr], X[va], corr[va], s, names)
            self.lfg.append(net)
            if keep_curves and s == seeds[0]:
                self.curves['LFG'] = cv
            if with_adf:
                net, cv = train_net('ADF', X[tr], y[tr], X[va], y[va], s, names)
                self.adf.append(net)
                if keep_curves and s == seeds[0]:
                    self.curves['ADF'] = cv
        self.lr = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
        self.ref_norm = Norm(F, ['lD'])
        self.t_lr = .5
        self.t_adf = .5

    def scores(self, D, norm_on=None):
        """norm_on: None -> training statistics; a feature dict -> that set's own statistics (label-free)."""
        F = raw_features(D)
        nrm = self.norm if norm_on is None else Norm(norm_on, self.names)
        X = nrm(F)
        zref = X[:, self.iD] if self.iD is not None else (self.ref_norm if norm_on is None
                                                         else Norm(norm_on, ['lD']))(F)[:, 0]
        out = {'zref': zref, 'q': np.mean([net_out(n, X, 'LFG') for n in self.lfg], 0),
               'p_lr': self.lr.predict_proba(X)[:, 1]}
        if self.adf:
            out['p_adf'] = np.mean([net_out(n, X, 'ADF') for n in self.adf], 0)
            with torch.no_grad():
                out['alpha'] = np.mean([n.parts(torch.tensor(X, dtype=torch.float32))[0].numpy()
                                        for n in self.adf], 0)
        return out


# ----------------------------------------------------------------------------------------------- systems
def rule_thresholds(D):
    return {'tR': best_cut(D['lR'], D['y']), 'tF': best_cut(D['lF'], D['y']), 'tD': best_cut(D['effort'], D['y']),
            'tE': best_cut((D['effort'] + D['gend']) / 2, D['y']) if 'gend' in D else None}


def systems(D, sc, thr, t_ref, t_lr, t_adf, rng):
    """Returns {system: (answer, ranking order)} for the images of D."""
    y = D['y']
    S = {}
    ref_ans = (D['effort'] > thr['tD']).astype(int)
    S['REF'] = (ref_ans, ranked(np.abs(D['effort'] - thr['tD']), rng))
    if thr['tE'] is not None:
        e = (D['effort'] + D['gend']) / 2
        a, c = (e > thr['tE']).astype(int), np.abs(e - thr['tE'])
        S['ENS2'] = (a, ranked(c, rng))
        S['ENS2-BAL'] = (a, ranked_balanced(c, a, rng))
    vR, vF = (D['lR'] > thr['tR']).astype(int), (D['lF'] > thr['tF']).astype(int)
    acc_mask = (vR == vF) & (vR == ref_ans)
    S['RULE'] = (np.where(acc_mask, vR, ref_ans), ranked(acc_mask * 10 + np.abs(D['effort'] - thr['tD']), rng))
    cand = (sc['zref'] > t_ref).astype(int)
    S['LFG'] = (cand, ranked(sc['q'], rng))
    a = (sc['p_lr'] > t_lr).astype(int)
    c = np.abs(sc['p_lr'] - t_lr)
    S['LR'], S['LR-BAL'] = (a, ranked(c, rng)), (a, ranked_balanced(c, a, rng))
    if 'p_adf' in sc:
        a = (sc['p_adf'] > t_adf).astype(int)
        c = np.abs(sc['p_adf'] - t_adf)
        S['ADF'], S['ADF-BAL'] = (a, ranked(c, rng)), (a, ranked_balanced(c, a, rng))
    rule_k = int(acc_mask.sum())
    return S, rule_k


def evaluate(S, y, rule_k):
    out = {}
    for s, (ans, order) in S.items():
        m = curve_stats(order, ans, y)
        m['acc@rule_cov'] = acc_at(order, ans, y, rule_k) if rule_k else np.nan
        out[s] = m
    out['_rule_coverage'] = 100 * rule_k / len(y)
    return out


def boot_diffs(S, y, groups, base, keys, n=1000, seed=0):
    """Paired bootstrap over whole groups: difference of each system to `base` (answers and order fixed)."""
    rng = np.random.default_rng(seed)
    members = [np.where(groups == g)[0] for g in np.unique(groups)]
    res = {s: {k: [] for k in keys} for s in S if s != base}
    pos = {s: np.empty(len(y), int) for s in S}
    for s, (_, order) in S.items():
        pos[s][order] = np.arange(len(y))
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        yy = y[idx]
        base_m = curve_stats(np.argsort(pos[base][idx], kind='stable'), S[base][0][idx], yy)
        for s in res:
            m = curve_stats(np.argsort(pos[s][idx], kind='stable'), S[s][0][idx], yy)
            for k in keys:
                res[s][k].append(m[k] - base_m[k])
    return {s: {k: [round(float(np.nanpercentile(v, 2.5)), 2), round(float(np.nanpercentile(v, 97.5)), 2)]
                for k, v in d.items()} for s, d in res.items()}


# ----------------------------------------------------------------------------------------------- settings
def setting_A(src, extra, seeds, repeats, out_curves):
    R = {}
    rng = np.random.default_rng(0)
    if extra is not None:
        T = Trained(extra, FEATS, seeds, rng, keep_curves=True)
        out_curves['A'] = T.curves
        sc = T.scores(src)
        thr = rule_thresholds(extra)
        S, k = systems(src, sc, thr, T.t_ref, .5, .5, np.random.default_rng(7))
        R['design'] = f"trained on {len(extra['y'])} DD-VQA training-split images, tested on the {len(src['y'])} test images"
        R['metrics'] = evaluate(S, src['y'], k)
        R['ci_vs_REF'] = boot_diffs(S, src['y'], src['groups'], 'REF', ['aurc', 'acc@40', 'bal@40'])
        R['alpha_mean'] = float(np.mean(sc['alpha']))
        return R, S
    n = len(src['y'])
    acc = {k: np.zeros(n) for k in ['q', 'p_lr', 'p_adf', 'alpha', 'zref_ans']}
    for r in range(repeats):
        f = group_folds(src['groups'], 5, np.random.default_rng(100 + r))
        for j in range(5):
            tr, te = np.where(f != j)[0], np.where(f == j)[0]
            Dtr = subset(src, tr)
            T = Trained(Dtr, FEATS, seeds, np.random.default_rng(r * 10 + j), keep_curves=(r == 0 and j == 0))
            if r == 0 and j == 0:
                out_curves['A'] = T.curves
            sc = T.scores(subset(src, te))
            for k in ['q', 'p_lr', 'p_adf', 'alpha']:
                acc[k][te] += sc[k] / repeats
            acc['zref_ans'][te] += (sc['zref'] > T.t_ref) / repeats
    # thresholds of the baselines: out-of-fold as well (fold of repeat 0)
    f = group_folds(src['groups'], 5, np.random.default_rng(100))
    S_ans = {}
    for j in range(5):
        tr, te = np.where(f != j)[0], np.where(f == j)[0]
        thr = rule_thresholds(subset(src, tr))
        S_ans[j] = (te, thr)
    # assemble systems on the whole set with out-of-fold thresholds
    y = src['y']
    ref_ans, ref_conf = np.zeros(n, int), np.zeros(n)
    ens_ans, ens_conf = np.zeros(n, int), np.zeros(n)
    rule_mask, rule_ans = np.zeros(n, bool), np.zeros(n, int)
    for j, (te, thr) in S_ans.items():
        D = subset(src, te)
        ra = (D['effort'] > thr['tD']).astype(int)
        ref_ans[te], ref_conf[te] = ra, np.abs(D['effort'] - thr['tD'])
        if thr['tE'] is not None:
            e = (D['effort'] + D['gend']) / 2
            ens_ans[te], ens_conf[te] = (e > thr['tE']).astype(int), np.abs(e - thr['tE'])
        vR, vF = (D['lR'] > thr['tR']).astype(int), (D['lF'] > thr['tF']).astype(int)
        m = (vR == vF) & (vR == ra)
        rule_mask[te], rule_ans[te] = m, np.where(m, vR, ra)
    rng = np.random.default_rng(7)
    S = {'REF': (ref_ans, ranked(ref_conf, rng))}
    if 'gend' in src:
        S['ENS2'], S['ENS2-BAL'] = (ens_ans, ranked(ens_conf, rng)), (ens_ans, ranked_balanced(ens_conf, ens_ans, rng))
    S['RULE'] = (rule_ans, ranked(rule_mask * 10 + ref_conf, rng))
    cand = (acc['zref_ans'] > .5).astype(int)
    S['LFG'] = (cand, ranked(acc['q'], rng))
    for nm, p in [('LR', acc['p_lr']), ('ADF', acc['p_adf'])]:
        a, c = (p > .5).astype(int), np.abs(p - .5)
        S[nm], S[nm + '-BAL'] = (a, ranked(c, rng)), (a, ranked_balanced(c, a, rng))
    k = int(rule_mask.sum())
    R['design'] = f'5-fold cross-validation grouped by source video, {repeats} repeats, {len(seeds)} seeds; n={n}'
    R['metrics'] = evaluate(S, y, k)
    R['ci_vs_REF'] = boot_diffs(S, y, src['groups'], 'REF', ['aurc', 'acc@40', 'bal@40'])
    R['alpha_mean'] = float(acc['alpha'].mean())
    R['alpha_mean_by_class'] = {'real': float(acc['alpha'][y == 0].mean()), 'fake': float(acc['alpha'][y == 1].mean())}
    return R, S


def ablation_A(src, seeds, repeats):
    """Out-of-fold AURC / acc@40 / bal@40 of LFG and LR for each feature set (DD-VQA)."""
    R = {}
    n = len(src['y'])
    for ab, names in ABLATIONS.items():
        if any(k in ('lG', 'cG') for k in names) and 'gend' not in src:
            continue
        q, plr, cand = np.zeros(n), np.zeros(n), np.zeros(n)
        for r in range(repeats):
            f = group_folds(src['groups'], 5, np.random.default_rng(100 + r))
            for j in range(5):
                tr, te = np.where(f != j)[0], np.where(f == j)[0]
                T = Trained(subset(src, tr), names, seeds, np.random.default_rng(r * 10 + j), with_adf=False)
                sc = T.scores(subset(src, te))
                q[te] += sc['q'] / repeats
                plr[te] += sc['p_lr'] / repeats
                cand[te] += (sc['zref'] > T.t_ref) / repeats
        rng = np.random.default_rng(7)
        y = src['y']
        a_lr = (plr > .5).astype(int)
        R[ab] = {'features': names,
                 'LFG': {k: round(v, 2) for k, v in curve_stats(ranked(q, rng), (cand > .5).astype(int), y).items()
                         if k in ('aurc', 'acc@40', 'bal@40')},
                 'LR': {k: round(v, 2) for k, v in curve_stats(ranked(np.abs(plr - .5), rng), a_lr, y).items()
                        if k in ('aurc', 'acc@40', 'bal@40')}}
    return R


def setting_B(train_pool, targets, seeds, draws, out_curves):
    rng = np.random.default_rng(1)
    T = Trained(train_pool, FEATS, seeds, rng, keep_curves=True)
    out_curves['B'] = T.curves
    thr_src = rule_thresholds(train_pool)
    R, plots = {}, {}
    for D in targets:
        res = {}
        y = D['y']
        Fz = raw_features(D)
        # zero-label and label-free (thresholds from the source, in standardised space for the learned models;
        # the baselines keep their raw source thresholds)
        for mode, norm_on in [('zero_label', None), ('label_free', Fz)]:
            sc = T.scores(D, norm_on)
            S, k = systems(D, sc, thr_src, T.t_ref, .5, .5, np.random.default_rng(7))
            res[mode] = {'metrics': evaluate(S, y, k),
                         'ci_vs_REF': boot_diffs(S, y, D['groups'], 'REF', ['aurc', 'acc@40', 'bal@40'], n=500),
                         'alpha_mean': float(sc['alpha'].mean())}
            if mode == 'label_free':
                plots[D['name']] = S
        # 20 labels: same models; thresholds re-set on 10 + 10 labelled target images
        sc = T.scores(D, Fz)
        fi, ri = np.where(y == 1)[0], np.where(y == 0)[0]
        drng, brng = np.random.default_rng(0), np.random.default_rng(1)
        per = {}
        for _ in range(draws):
            cal = np.concatenate([drng.choice(fi, 10, replace=False), drng.choice(ri, 10, replace=False)])
            test = np.setdiff1d(np.arange(len(y)), cal)
            test = test[brng.integers(0, len(test), len(test))]
            Dc, Dt = subset(D, cal), subset(D, test)
            thr = rule_thresholds(Dc)
            sct = {k: v[test] for k, v in sc.items()}
            t_ref = best_cut(sc['zref'][cal], y[cal])
            t_lr = best_cut(sc['p_lr'][cal], y[cal])
            t_adf = best_cut(sc['p_adf'][cal], y[cal])
            S, k = systems(Dt, sct, thr, t_ref, t_lr, t_adf, np.random.default_rng(int(drng.integers(1e9))))
            m = evaluate(S, Dt['y'], k)
            for s, v in m.items():
                if s.startswith('_'):
                    per.setdefault(s, []).append(v)
                    continue
                for kk, x in v.items():
                    per.setdefault(s, {}).setdefault(kk, []).append(x)
        agg = {}
        for s, v in per.items():
            if s.startswith('_'):
                agg[s] = round(float(np.mean(v)), 2)
                continue
            agg[s] = {}
            for kk, xs in v.items():
                xs = np.array(xs, float)
                e = {'mean': round(float(np.nanmean(xs)), 2)}
                for base in ['REF', 'ENS2-BAL']:
                    if base in per and s != base:
                        d = xs - np.array(per[base][kk], float)
                        e[f'diff_vs_{base}'] = [round(float(np.nanmean(d)), 2),
                                                round(float(np.nanpercentile(d, 2.5)), 2),
                                                round(float(np.nanpercentile(d, 97.5)), 2)]
                agg[s][kk] = e
        res['20_labels'] = agg
        R[D['name']] = res
    return R, plots, T


# ----------------------------------------------------------------------------------------------- output
def plot_curves(curves, path):
    plt = setup_matplotlib()
    if plt is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    sty = {'LFG': PALETTE['navy'], 'ADF': PALETTE['mid']}
    for name, cv in curves.get('B', curves.get('A', {})).items():
        e = np.arange(1, len(cv) + 1)
        ax[0].plot(e, cv[:, 0], color=sty[name], lw=1.6, label=f'{name} train')
        ax[0].plot(e, cv[:, 1], color=sty[name], lw=1.6, ls='--', label=f'{name} validation')
        ax[1].plot(e, cv[:, 2], color=sty[name], lw=1.6)
        ax[1].plot(e, cv[:, 3], color=sty[name], lw=1.6, ls='--')
    ax[0].set(xlabel='epoch', ylabel='binary cross-entropy', title='Loss')
    ax[1].set(xlabel='epoch', ylabel='AUC', title='AUC')
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_rc(panels, path):
    plt = setup_matplotlib()
    if plt is None:
        return
    fig, axs = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 2.6), squeeze=False)
    col = {'REF': PALETTE['greyblue'], 'ENS2-BAL': PALETTE['slate'], 'RULE': PALETTE['light'],
           'LFG': PALETTE['navy'], 'ADF-BAL': PALETTE['mid']}
    for ax, (name, (S, y)) in zip(axs[0], panels.items()):
        for s, c in col.items():
            if s not in S:
                continue
            ans, order = S[s]
            corr = (ans == y)[order]
            cov = np.arange(1, len(y) + 1) / len(y)
            ax.plot(100 * cov, 100 * np.cumsum(corr) / np.arange(1, len(y) + 1), color=c, lw=1.6, label=s)
        ax.set(title=name, xlabel='coverage (%)', ylabel='accuracy (%)', ylim=(40, 101))
    axs[0][0].legend(fontsize=7, loc='lower left')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def summary_text(R):
    L = ['LEARNED FAITHFULNESS GATE (LFG) AND ADAPTIVE FUSION (ADF) vs RULE GATE AND REFEREES',
         'Inputs: two fixed probes + image-only referee scores (the user wording never enters).', '']
    show = ['aurc', 'acc@30', 'acc@40', 'bal@40', 'real@40', 'acc@rule_cov']
    head = f"{'system':10}" + ''.join(f'{k:>14}' for k in show)
    A = R['A_in_domain']
    L += [f"[A] DD-VQA in-domain: {A['design']}", f"    rule gate coverage {A['metrics']['_rule_coverage']:.1f}%;"
          f" mean explainer weight alpha = {A['alpha_mean']:.2f}", head]
    for s, m in A['metrics'].items():
        if s.startswith('_'):
            continue
        L.append(f'{s:10}' + ''.join(f'{m[k]:>14.1f}' for k in show))
    L.append('    95% interval of the difference to REF (group bootstrap): ' + '; '.join(
        f"{s}: AURC {v['aurc']}, acc@40 {v['acc@40']}" for s, v in A['ci_vs_REF'].items()))
    L += ['', '[A] Feature ablation (out-of-fold, DD-VQA): AURC / acc@40 / bal@40']
    for ab, v in R['A_ablation'].items():
        L.append(f"    {ab:14} LFG {v['LFG']['aurc']:.1f} / {v['LFG']['acc@40']:.1f} / {v['LFG']['bal@40']:.1f}"
                 f"    LR {v['LR']['aurc']:.1f} / {v['LR']['acc@40']:.1f} / {v['LR']['bal@40']:.1f}")
    for name, res in R['B_transfer'].items():
        L += ['', f'[B] {name}: models trained on DD-VQA only']
        for mode in ['zero_label', 'label_free']:
            M = res[mode]['metrics']
            L += [f"  {mode} (rule coverage {M['_rule_coverage']:.1f}%, alpha {res[mode]['alpha_mean']:.2f})", head]
            for s, m in M.items():
                if not s.startswith('_'):
                    L.append(f'{s:10}' + ''.join(f'{m[k]:>14.1f}' for k in show))
        A20 = res['20_labels']
        L += [f"  20 labels (thresholds re-set on 10+10 labelled images; mean over draws; rule coverage "
              f"{A20.get('_rule_coverage', float('nan')):.1f}%)",
              f"{'system':10}{'AURC':>10}{'acc@40':>10}{'bal@40':>10}   diff vs ENS2-BAL: AURC | acc@40 | bal@40"]
        for s, v in A20.items():
            if s.startswith('_'):
                continue
            dd = ' | '.join(f"{v[k]['diff_vs_ENS2-BAL'][0]:+.1f} [{v[k]['diff_vs_ENS2-BAL'][1]:+.1f},"
                            f"{v[k]['diff_vs_ENS2-BAL'][2]:+.1f}]" for k in ['aurc', 'acc@40', 'bal@40']
                            if 'diff_vs_ENS2-BAL' in v[k])
            L.append(f"{s:10}{v['aurc']['mean']:>10.1f}{v['acc@40']['mean']:>10.1f}{v['bal@40']['mean']:>10.1f}   {dd}")
    return '\n'.join(L)


def main(a):
    t0 = time.time()
    seeds = [0] if a.quick else list(range(5))
    repeats = 1 if a.quick else 5
    draws = 50 if a.quick else 300
    src = parse_set(a.source)
    extra = concat_sets([parse_set(s) for s in a.train_extra]) if a.train_extra else None
    targets = [parse_set(s) for s in (a.target or [])]
    for D in [src] + targets + ([extra] if extra else []):
        if 'effort' not in D:
            raise SystemExit(f"{D['name']}: refs must include effort=...")
        print(f"{D['name']}: {len(D['y'])} images ({int(D['y'].sum())} fake), referees {D['refs']}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    curves = {}
    R = {'features': FEATS, 'seeds': len(seeds), 'quick': a.quick}
    print('[A] in-domain ...', flush=True)
    R['A_in_domain'], S_A = setting_A(src, extra, seeds, repeats, curves)
    print('[A] feature ablation ...', flush=True)
    R['A_ablation'] = ablation_A(src, seeds[:2] if not a.quick else seeds, 2 if not a.quick else 1)
    print('[B] transfer ...', flush=True)
    pool = extra if extra is not None else src
    R['B_transfer'], plots, T = setting_B(pool, targets, seeds, draws, curves)
    R['training_curves_epochs'] = {k: {m: len(v) for m, v in c.items()} for k, c in curves.items()}
    R['seconds'] = round(time.time() - t0, 1)
    with open(os.path.join(a.out, 'learned_fusion_results.json'), 'w') as f:
        json.dump(R, f, indent=2, default=float)
    txt = summary_text(R)
    with open(os.path.join(a.out, 'learned_fusion_summary.txt'), 'w') as f:
        f.write(txt + '\n')
    print('\n' + txt)
    plot_curves(curves, os.path.join(a.out, 'training_curves.png'))
    panels = {'DD-VQA (in-domain)': (S_A, src['y'])}
    for D in targets:
        panels[f"{D['name']} (label-free)"] = (plots[D['name']], D['y'])
    plot_rc(panels, os.path.join(a.out, 'risk_coverage.png'))
    torch.save({'features': FEATS, 'mu': T.norm.mu, 'sd': T.norm.sd, 't_ref': T.t_ref,
                'lfg': [n.state_dict() for n in T.lfg], 'adf': [n.state_dict() for n in T.adf]},
               os.path.join(a.out, 'learned_fusion_models.pt'))
    print(f'\nwrote {a.out}/learned_fusion_results.json, learned_fusion_summary.txt, training_curves.png, '
          f'risk_coverage.png, learned_fusion_models.pt  ({R["seconds"]} s)')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True, help='DD-VQA test set spec (see train_common.parse_set)')
    p.add_argument('--train-extra', action='append', help='optional: DD-VQA training-split spec(s)')
    p.add_argument('--target', action='append', help='external test set spec (repeatable)')
    p.add_argument('--out', default='../results/learned_fusion')
    p.add_argument('--quick', action='store_true', help='1 seed, 1 repeat, 50 draws (live demo)')
    main(p.parse_args())
