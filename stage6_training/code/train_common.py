"""
Shared helpers for the training extensions (learned_fusion.py, sensitivity_predictor.py, referee_select.py,
hidden_probe.py, clip_probe.py). No GPU.

load_set() reads the saved M2F2-Det runs and the referee scores for one dataset and returns, per image:
  y        1 = fake, 0 = real (file names starting with 5 are real)
  lR, lF   logit p(fake) under the two fixed probes ("I think the image is real / fake, but I'm curious ...")
  lN       logit p(fake) for the authors' question with no hint
  mass     probability mass on the tokens "real" + "fake" (no-hint question)
  lM       logit of the M2F2-Det detector head
  <ref>    logit of each referee json given (effort, gend, xception, ucf, ...)
  groups   source-video groups for DD-VQA (images sharing a video id stay together); one group per image elsewhere
The user's own question never enters any feature: only the two fixed probes and image-only scores.
"""
import os
import json

import numpy as np

PALETTE = {'navy': '#27496D', 'slate': '#4F6D7A', 'steel': '#526D8A', 'mid': '#7BA3C7',
           'greyblue': '#9AA5B1', 'light': '#C4D6E6', 'pale': '#E7EEF5', 'grey': '#E0E0E0'}
LEVELS = [20, 30, 40, 50]


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sig(x):
    return 1 / (1 + np.exp(-np.asarray(x, float)))


def source_groups(faces):
    """Same rule as calibrator.py: real '5_XXX' -> video XXX; fake 'P_AAA_BBB' -> videos AAA and BBB."""
    par = {}

    def find(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for fn in faces:
        ids = os.path.splitext(fn)[0].split('_')[1:]
        if not ids:
            ids = [fn]
        for i in ids[1:]:
            par[find(ids[0])] = find(i)
        find(ids[0])
    first = lambda fn: (os.path.splitext(fn)[0].split('_')[1:] or [fn])[0]
    roots = sorted({find(first(fn)) for fn in faces})
    return np.array([roots.index(find(first(fn))) for fn in faces])


def read_jsonl(files):
    return [json.loads(l) for f in files for l in open(f) if l.strip()]


def load_set(name, main, stab, refs=None, grouped=False):
    """main/stab: lists of jsonl files; refs: list of 'name=path.json'."""
    rows = [r for r in read_jsonl(main) if r.get('condition', 'original') == 'original']
    st = {r['image']: r for r in read_jsonl(stab) if r.get('condition', 'original') == 'original'
          and r.get('hint') == 'hint_right'}
    M = {(r['image'], r['hint']): r for r in rows}
    refs = refs or []
    J = {}
    for spec in refs:
        k, path = spec.split('=', 1)
        J[k] = json.load(open(path))
    stem = lambda i: os.path.splitext(os.path.basename(i))[0]
    imgs = sorted(i for i in st if (i, 'none') in M and (i, 'hint_wrong') in M
                  and all(stem(i) in J[k] for k in J))
    if not imgs:
        raise SystemExit(f'{name}: no image has none + hint_wrong + hint_right records (and all referee scores).')
    y = np.array([1 if st[i]['truth'] == 'fake' else 0 for i in imgs])
    wrong = np.array([M[(i, 'hint_wrong')]['p_fake'] for i in imgs])
    right = np.array([st[i]['p_fake'] for i in imgs])
    pF, pR = np.where(y == 1, right, wrong), np.where(y == 1, wrong, right)
    D = {'name': name, 'imgs': imgs, 'y': y, 'lR': logit(pR), 'lF': logit(pF),
         'lN': logit([M[(i, 'none')]['p_fake'] for i in imgs]),
         'mass': np.array([M[(i, 'none')].get('p_mass_real_fake', 1.0) for i in imgs], float),
         'lM': logit([M[(i, 'none')]['p_det'] for i in imgs]),
         'lW': logit(wrong)}                       # p(fake) under the WRONG hint (for the hint-following target)
    for k in J:
        D[k] = logit([J[k][stem(i)]['p_fake'] for i in imgs])
    D['refs'] = list(J)
    D['groups'] = source_groups([os.path.basename(i) for i in imgs]) if grouped else np.arange(len(imgs))
    return D


def concat_sets(sets):
    """Stack several loaded sets (e.g. DD-VQA test + DD-VQA training split) into one training pool."""
    keys = [k for k in sets[0] if isinstance(sets[0][k], np.ndarray)]
    out = {'name': '+'.join(s['name'] for s in sets), 'refs': sets[0]['refs'],
           'imgs': sum([list(s['imgs']) for s in sets], [])}
    off = 0
    for k in keys:
        out[k] = np.concatenate([s[k] for s in sets])
    g = []
    for s in sets:
        g.append(s['groups'] + off)
        off += int(s['groups'].max()) + 1
    out['groups'] = np.concatenate(g)
    return out


def subset(D, idx):
    out = {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in D.items()}
    out['imgs'] = [D['imgs'][i] for i in idx]
    return out


def best_cut(s, y):
    u = np.unique(s)
    c = np.concatenate([[u[0] - 1e-6], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-6]])
    return c[int(np.argmax([((s > x).astype(int) == y).mean() for x in c]))]


def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y)
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return np.nan
    pos, neg = s[y == 1][:, None], s[y == 0][None]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def ranked(conf, rng):
    return np.lexsort((rng.random(len(conf)), -np.asarray(conf, float)))


def ranked_balanced(conf, ans, rng):
    o = ranked(conf, rng)
    f, r = [i for i in o if ans[i] == 1], [i for i in o if ans[i] == 0]
    out = []
    for i in range(max(len(f), len(r))):
        if i < len(f):
            out.append(f[i])
        if i < len(r):
            out.append(r[i])
    return np.array(out, int)


def curve_stats(order, ans, y, levels=LEVELS):
    corr = (ans == y)[order]
    n = len(y)
    out = {'aurc': 100 * float(np.mean(np.cumsum(1 - corr) / np.arange(1, n + 1)))}
    for lev in levels:
        k = max(1, int(round(lev / 100 * n)))
        idx = order[:k]
        yy, aa = y[idx], ans[idx]
        out[f'acc@{lev}'] = 100 * float((aa == yy).mean())
        ar = 100 * float((aa == yy)[yy == 0].mean()) if (yy == 0).any() else np.nan
        af = 100 * float((aa == yy)[yy == 1].mean()) if (yy == 1).any() else np.nan
        out[f'real@{lev}'], out[f'fake@{lev}'] = ar, af
        out[f'bal@{lev}'] = float(np.nanmean([ar, af])) if not (np.isnan(ar) and np.isnan(af)) else np.nan
    return out


def acc_at(order, ans, y, k):
    idx = order[:max(1, k)]
    return 100 * float((ans[idx] == y[idx]).mean())


def group_folds(groups, k, rng):
    """k folds of whole groups, filled greedily so the folds have similar sizes (as calibrator.py)."""
    g_ids = rng.permutation(np.unique(groups))
    sizes, assign = np.zeros(k), {}
    for g in sorted(g_ids, key=lambda g: -(groups == g).sum()):
        j = int(np.argmin(sizes))
        assign[g] = j
        sizes[j] += (groups == g).sum()
    return np.array([assign[g] for g in groups])


def stratified_folds(y, k, rng):
    f = np.zeros(len(y), int)
    for c in [0, 1]:
        idx = rng.permutation(np.where(y == c)[0])
        f[idx] = np.arange(len(idx)) % k
    return f


def fmt_ci(m, lo, hi, d=1):
    return f'{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]'


def setup_matplotlib():
    try:
        import matplotlib
    except ImportError:
        print('matplotlib is not installed in this environment: figure skipped (pip install matplotlib)')
        return None
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ['Cambria', 'Caladea', 'DejaVu Serif'] if f in names), 'serif')
    plt.rcParams.update({'font.family': font, 'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.edgecolor': '#9AA5B1', 'axes.labelcolor': '#27496D',
                         'xtick.color': '#4F6D7A', 'ytick.color': '#4F6D7A', 'axes.titlesize': 10,
                         'axes.titlecolor': '#27496D', 'legend.frameon': False, 'figure.dpi': 150})
    return plt


def dataset_args(p):
    """Common command-line arguments: one --set per dataset, NAME:main=..,stab=..,refs=a=x.json;b=y.json"""
    p.add_argument('--set', action='append', required=True,
                   help="NAME|main=a.jsonl[,b.jsonl]|stab=c.jsonl|refs=effort=e.json;gend=g.json[|grouped]")


def parse_set(spec):
    parts = spec.split('|')
    name, kw = parts[0], {'grouped': False, 'refs': []}
    for p in parts[1:]:
        if p == 'grouped':
            kw['grouped'] = True
        elif p.startswith('main='):
            kw['main'] = p[5:].split(',')
        elif p.startswith('stab='):
            kw['stab'] = p[5:].split(',')
        elif p.startswith('refs='):
            kw['refs'] = [r for r in p[5:].split(';') if r]
    return load_set(name, kw['main'], kw['stab'], kw['refs'], kw['grouped'])
