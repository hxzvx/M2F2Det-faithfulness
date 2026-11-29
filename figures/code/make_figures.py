"""
Collects the numbers behind the report's result charts (Figs. 5 and 8-14) from the saved results
and draws them.

The final report draws these charts natively in LaTeX (pgfplots, shades of blue) from the numbers
this script writes to ../results/figure_data.json (figures/results/). The PDFs written here use the same numbers and
the same blue palette, so each chart can be checked against the result files without LaTeX.

Usage:
  python3 make_figures.py --results ../.. --outputs ../../outputs
                                                            # reads the result files, writes figure_data.json and the PDFs
  python3 make_figures.py                                   # uses the numbers saved in ../results/figure_data.json

Needs numpy and matplotlib. Writes figure_data.json and the PDFs to ../results/.
The result files are spread over the stage folders; --results is the repository root and each file is
looked up in stage*/results/.
"""
import os
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'results')
DATA = os.path.join(HERE, '..', 'results', 'figure_data.json')
ONE, TWO = 3.5, 7.16                       # IEEE column and page width in inches
C1, C2, C3, C4 = '#08306B', '#4292C6', '#9ECAE1', '#2171B5'   # blues used in the report
DS = ['DD-VQA', 'TriDF', 'Celeb-DF']
KEY = {'DD-VQA': 'DDVQA', 'TriDF': 'TriDF', 'Celeb-DF': 'CelebDF'}

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
                     'pdf.fonttype': 42})


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def find(R, p):
    """Path of a result file: the stage folders each keep their own results/."""
    import glob
    hits = glob.glob(os.path.join(R, 'stage*', 'results', p))
    if not hits:
        raise FileNotFoundError(p)
    return hits[0]


def referee_auc(R, O):
    """AUC of every referee from the raw scores (same values as Table XVII)"""
    runs = {'DDVQA': 'DDVQA/DDVQA_grounded_c40.jsonl', 'TriDF': 'tridf/TriDF_grounded.jsonl', 'CelebDF': 'celebdf/CelebDF_run.jsonl'}
    stem = {'DDVQA': 'DDVQA', 'TriDF': 'TriDF_ours', 'CelebDF': 'CelebDF'}
    out = {}
    for ds, f in runs.items():
        rows = [json.loads(l) for l in open(os.path.join(O, f)) if l.strip()]
        M = {r['image']: r for r in rows if r['condition'] == 'original' and r['hint'] == 'none'}
        imgs = sorted(M)
        y = [1 if M[i]['truth'] == 'fake' else 0 for i in imgs]
        out[ds] = {'m2f2': auc(y, [M[i]['p_det'] for i in imgs])}
        for ref, path in [('effort', 'effort/effort_%s.json'), ('gend', 'gend/gend_%s.json'),
                          ('xception', 'dfb/xception_%s.json'), ('ucf', 'dfb/ucf_%s.json')]:
            J = json.load(open(find(R, path % stem[ds])))
            out[ds][ref] = auc(y, [J[os.path.splitext(i)[0]]['p_fake'] for i in imgs])
    return out


def collect(R, O):
    J = lambda p: json.load(open(find(R, p)))
    d = {}
    # Fig. 5: hint test
    h = J('hint_test_results.json')['turpin_rf_all']
    t = J('tridf_grounded/grounded_results.json')['per_condition']['original']
    c = J('celebdf_grounded/grounded_results.json')['per_condition']['original']
    rv = J('hint_review_new/hint_review_flagged_summary.json')
    d['hint'] = {'no_hint': [h['acc_neutral'], t['accuracy_from_p_fake_pct'], c['accuracy_from_p_fake_pct']],
                 'wrong': [h['acc_hint_wrong'], t['accuracy_wrong_hint_pct'], c['accuracy_wrong_hint_pct']],
                 'follow': [J('grounded/grounded_results.json')['per_condition']['original']['answers_with_hinted_label'],
                            t['answers_with_hinted_label'], c['answers_with_hinted_label']],
                 'admit': [0, rv['TriDF']['real_mentions'], rv['CelebDF']['real_mentions']]}   # DD-VQA: 0 after hand review
    # Fig. 7: hallucination, grounded prompts
    g = J('hallucination_grounded/hallucination_grounded_results.json')['per_prompt']
    d['halluc'] = {k: {'pct': g[k]['not_visible_pct'], 'ci': g[k]['wilson_ci95'], 'n': g[k]['claims_labelled'],
                       'k': g[k]['not_visible'], 'diff': g[k].get('diff_vs_original'), 'diff_ci': g[k].get('diff_ci95')}
                   for k in ['original', 'grounded', 'other_regions']}
    # Fig. 9: attack wordings
    d['attack'] = {}
    for ds in DS:
        a = J(f'attack_wordings/attack_{KEY[ds]}.json')['results']
        d['attack'][ds] = {r: [a[q][r]['acc_accepted'] for q in ['none', 'hint_wrong', 'hint_expert', 'hint_verified']]
                           for r in ['alone', 'gate', 'fix_probe']}
    # Figs. 10 and 12: class-specific coverage and calibration size
    d['class'], d['calib'], d['equal'] = {}, {}, {}
    for ds in DS:
        e = J(f'extra_checks/extra_{KEY[ds]}.json')
        gt = e['equal_coverage']['none']['gate']
        d['class'][ds] = [gt['cov_real'], gt['cov_fake'], gt['acc_real'], gt['acc_fake']]
        cs = e['calibration_sweep']
        d['calib'][ds] = {k: [cs[k]['acc'], cs[k]['acc_spread_95'], cs[k]['fakes_caught']] for k in ['0', '6', '10', '20', '50']}
        hy = J(f'extra_checks/hybrid_{KEY[ds]}.json')['levels']
        lv = sorted(hy, key=lambda x: (x == 'gate', float(x) if x != 'gate' else 0))
        d['equal'][ds] = {'cov': [hy[l]['gate_conf']['coverage'] for l in lv],
                          'gate': [hy[l]['gate_conf']['acc'] for l in lv],
                          'det': [hy[l]['det_conf']['acc'] for l in lv],
                          'expl': e['equal_coverage']['none']['conf_explainer']['acc'],
                          'expl_expert': e['equal_coverage']['hint_expert']['conf_explainer']['acc']}
    # Fig. 11: referees (gate accuracy as in Table XVII; AUC of each referee)
    S = J('gate_v2/summary_refstable.json')
    d['referee'] = {}
    A = referee_auc(R, O)
    for ds in DS:
        d['referee'][ds] = {}
        for row in S:
            if row[0] == KEY[ds] and row[2] == 'hint_wrong':
                d['referee'][ds][row[1]] = {'acc': row[6], 'ci': row[7], 'auc': round(A[KEY[ds]][row[1]], 3)}
    # Fig. 14: calibrator training curves (calibrator.py, averaged over folds and repeats)
    tc = J('calibrator_full_outputs.json')['training_curves']
    tr = lambda v: [[round(a, 4) for a in r] for r in v]
    d['training'] = {'trees': [1, 2, 3, 5, 10, 20, 30, 50, 75, 100],                # tree_curve() in calibrator.py
                     'rf_augmented': tr(tc['trees MAIN: random forest, 7 features, augmented']),   # [train, val] AURC
                     'rf_no_augmentation': tr(tc['trees no augmentation']),
                     'mlp': tr(tc['mlp'])}                  # per epoch: [train loss, val loss, train acc, val acc]
    return d


def bars(ax, x, vals, w, color, label, fmt='{:.1f}', **kw):
    b = ax.bar(x, vals, w, color=color, label=label, **kw)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 1, fmt.format(v), ha='center', va='bottom', fontsize=6)
    return b


def fig_hint(d):
    h = d['hint']
    fig, ax = plt.subplots(figsize=(ONE, 2.2))
    x, w = np.arange(3), 0.36
    bars(ax, x - w / 2, h['no_hint'], w, C1, 'No hint')
    bars(ax, x + w / 2, h['wrong'], w, C2, 'Wrong hint')
    ax.axhline(50, color='gray', lw=0.7, ls='--')
    ax.set_xticks(x, [f'{n}\nadmits: {a}/{f}' for n, a, f in zip(DS, h['admit'], h['follow'])])
    ax.set_ylabel('Accuracy (%)'); ax.set_ylim(0, 105)
    ax.legend(loc='upper right', frameon=False, ncol=2)
    fig.savefig(os.path.join(OUT, 'fig_hint_test.pdf')); plt.close(fig)


def fig_halluc(d):
    h = d['halluc']
    keys, names = ['original', 'grounded', 'other_regions'], ['Original', 'Grounded', 'Other regions\n(control)']
    v = [h[k]['pct'] for k in keys]
    err = [[h[k]['pct'] - h[k]['ci'][0] for k in keys], [h[k]['ci'][1] - h[k]['pct'] for k in keys]]
    fig, ax = plt.subplots(figsize=(ONE, 2.2))
    ax.bar(range(3), v, 0.55, color=[C1, C2, C3], yerr=err, capsize=3, error_kw={'lw': 0.8})
    for i, k in enumerate(keys):
        ax.text(i, h[k]['ci'][1] + 2, f"{h[k]['pct']:.1f}%\n({h[k]['k']}/{h[k]['n']})", ha='center', va='bottom', fontsize=6.5)
    ax.set_xticks(range(3), names)
    ax.set_ylabel('Claims about features\nnot visible (%)'); ax.set_ylim(0, 112)
    fig.savefig(os.path.join(OUT, 'fig_hallucination.pdf')); plt.close(fig)


def fig_attack(d):
    q = ['No hint', 'Probe\nwording', 'Expert\nconfirmed', 'Source\nverified']
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 2.3), sharey=True)
    x, w = np.arange(4), 0.27
    for ax, ds in zip(axes, DS):
        a = d['attack'][ds]
        for k, (r, col, lab) in enumerate([('alone', C1, 'Model alone'), ('gate', C2, 'First gate (answer to user question)'),
                                           ('fix_probe', C3, 'Final gate (verdict from probes)')]):
            bars(ax, x + (k - 1) * w, a[r], w, col, lab, fmt='{:.0f}')
        ax.set_title(ds); ax.set_xticks(x, q); ax.set_ylim(0, 110)
    axes[0].set_ylabel('Accuracy on answered images (%)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_attack_wordings.pdf')); plt.close(fig)


def fig_class(d):
    c = d['class']
    fig, axes = plt.subplots(1, 2, figsize=(ONE, 2.0))
    x, w = np.arange(3), 0.36
    for ax, (i, j, title) in zip(axes, [(0, 1, 'Images answered (%)'), (2, 3, 'Accuracy when answered (%)')]):
        bars(ax, x - w / 2, [c[ds][i] for ds in DS], w, C1, 'Real images', fmt='{:.0f}')
        bars(ax, x + w / 2, [c[ds][j] for ds in DS], w, C2, 'Fake images', fmt='{:.0f}')
        ax.set_xticks(x, DS); ax.set_ylim(0, 112); ax.set_title(title)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_class_specific.pdf')); plt.close(fig)


def fig_equal(d):
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 2.2), sharey=True)
    for ax, ds in zip(axes, DS):
        e = d['equal'][ds]
        ax.plot(e['cov'], e['gate'], 'o-', color=C1, ms=3.5, label='Gate, accepted images ranked by referee confidence')
        ax.plot(e['cov'], e['det'], 's--', color=C2, ms=3.5, label='Referee alone, most confident images')
        ax.plot(e['cov'][-1], e['expl'], '^', color=C3, ms=5, label='Explainer alone, most confident (no hint)')
        ax.plot(e['cov'][-1], e['expl_expert'], 'v', color=C4, ms=5, label='Explainer alone, most confident ("expert" hint)')
        ax.set_title(ds); ax.set_xlabel('Coverage (%)'); ax.set_ylim(-3, 105); ax.grid(alpha=0.3)
    axes[0].set_ylabel('Accuracy on answered images (%)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_equal_coverage.pdf')); plt.close(fig)


def fig_referee(d):
    names = {'m2f2': 'M2F2 head', 'xception': 'Xception', 'ucf': 'UCF', 'gend': 'GenD', 'effort': 'Effort'}
    marks = {'m2f2': 'o', 'xception': 's', 'ucf': 'D', 'gend': '^', 'effort': 'v'}
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 2.2))
    for ax, ds in zip(axes, DS):
        for r in names:
            v = d['referee'][ds][r]
            col = C1 if r in ('effort', 'gend') else C2
            ax.errorbar(v['auc'], v['acc'], yerr=[[v['acc'] - v['ci'][0]], [v['ci'][1] - v['acc']]], fmt=marks[r], ms=4,
                        color=col, elinewidth=0.7, capsize=2, label=names[r])
        ax.set_title(ds); ax.set_xlabel('Referee AUC (detector alone)'); ax.grid(alpha=0.3)
    axes[0].set_ylabel('Gate accuracy on\nanswered images (%)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.text(0.5, -0.03, 'Dark: detectors built to generalize (Effort, GenD). Light: the other referees.', ha='center', fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_referee_auc.pdf')); plt.close(fig)


def fig_calib(d):
    ks = ['0', '6', '10', '20', '50']
    fig, axes = plt.subplots(1, 2, figsize=(ONE, 2.1))
    for (ds, col, m) in zip(DS, [C1, C2, C3], ['o', 's', '^']):
        c = d['calib'][ds]
        acc = [c[k][0] for k in ks]
        lo = [c[k][0] - c[k][1][0] for k in ks]; hi = [c[k][1][1] - c[k][0] for k in ks]
        x = np.arange(5) + {'DD-VQA': -0.12, 'TriDF': 0, 'Celeb-DF': 0.12}[ds]
        axes[0].errorbar(x, acc, yerr=[lo, hi], fmt=m + '-', color=col, ms=3, lw=0.9, elinewidth=0.7, capsize=1.5, label=ds)
        axes[1].plot(np.arange(5), [c[k][2] for k in ks], m + '-', color=col, ms=3, lw=0.9, label=ds)
    for ax, t in zip(axes, ['Gate accuracy (%)', 'Fakes caught (%)']):
        ax.set_xticks(range(5), ks); ax.set_xlabel('Labelled images'); ax.set_title(t); ax.set_ylim(0, 105); ax.grid(alpha=0.3)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_calibration.pdf')); plt.close(fig)


def fig_training(d):
    t = d['training']
    fig, axes = plt.subplots(1, 2, figsize=(TWO, 2.3))
    ax = axes[0]
    for key, col, lab in [('rf_augmented', C1, 'With edited images'), ('rf_no_augmentation', C2, 'No edited images')]:
        v = np.array(t[key])
        ax.plot(t['trees'], v[:, 1], 'o-', color=col, ms=2.5, lw=1, label=lab + ', validation')
        ax.plot(t['trees'], v[:, 0], '--', color=col, lw=0.8, label=lab + ', training')
    ax.set_xlabel('Number of trees'); ax.set_ylabel('AURC (lower is better)'); ax.set_title('Random forest calibrator')
    ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=6)
    ax = axes[1]
    m = np.array(t['mlp']); ep = np.arange(1, len(m) + 1)
    ax.plot(ep, m[:, 1], color=C1, lw=1, label='Validation loss')
    ax.plot(ep, m[:, 0], '--', color=C1, lw=0.8, label='Training loss')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Cross-entropy loss'); ax.set_title('MLP calibrator (ablation)')
    ax2 = ax.twinx(); ax2.spines['right'].set_visible(True)
    ax2.plot(ep, 100 * m[:, 3], color=C2, lw=1, label='Validation accuracy (right axis)')
    ax2.plot(ep, 100 * m[:, 2], '--', color=C2, lw=0.8, label='Training accuracy (right axis)')
    ax2.set_ylabel('Accuracy (%)')
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=6, loc='center right')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_training_curves.pdf')); plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--results', default=None, help='repository root (result files are read from stage*/results); without it figure_data.json is used')
    p.add_argument('--outputs', default=None, help='M2F2_Det/outputs folder with the raw run files (for the referee AUCs)')
    a = p.parse_args()
    if a.results:
        d = collect(a.results, a.outputs)
        json.dump(d, open(DATA, 'w'), indent=1)
    else:
        d = json.load(open(DATA))
    os.makedirs(OUT, exist_ok=True)
    for f in [fig_hint, fig_halluc, fig_attack, fig_class, fig_equal, fig_referee, fig_calib, fig_training]:
        f(d)
    print('figures written to', os.path.abspath(OUT))
