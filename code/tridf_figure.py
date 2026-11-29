"""
Two figures for the TriDF subset. CPU, under a minute.

  tridf_examples.png  For every generator (and the real photos) of each type: two example images as the
                      model saw them, with the detector's forgery map, the detector probability p_det and
                      the explainer's probability p_fake (original prompt, no hint).
  tridf_scores.png    Score distributions for real vs fake images (explainer p_fake and detector p_det),
                      for DD-VQA and TriDF side by side. Shows why the default cut-off 0.5 fails on TriDF:
                      fakes score a little higher than reals, but almost all of them stay below 0.5.

Usage:
  python tridf_figure.py --images /shared/g00111314/data/TriDF_m2f2/images \
      --meta /shared/g00111314/data/TriDF_m2f2/tridf_meta.json \
      --mb /shared/g00111314/projects/M2F2_Det/outputs/tridf/mb/mb_c40_test.npz \
      --run /shared/g00111314/projects/M2F2_Det/outputs/tridf/TriDF_grounded.jsonl \
      --ddvqa-run /shared/g00111314/projects/M2F2_Det/outputs/DDVQA/DDVQA_grounded_c40.jsonl \
      --out ../results/figures
"""
import os
import json
import argparse
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

BLUE, ORANGE = '#257de0', '#f47230'


def load_run(path):
    rows = [json.loads(l) for l in open(path)]
    return {r['image']: r for r in rows if r['condition'] == 'original' and r['hint'] == 'none'}


def examples(a, meta, mb, run):
    names = [str(x) for x in mb['images']]
    idx = {n: i for i, n in enumerate(names)}
    groups = defaultdict(list)
    for m in meta:
        key = (m['type'], m.get('generator', 'Real'))
        groups[key].append(m['image'])
    cols = []
    for typ in ['img_face_swapping', 'img_facial_attribute']:
        gens = sorted(g for t, g in groups if t == typ and g != 'Real') + ['Real']
        cols += [(typ, g) for g in gens]
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(4, len(cols), figsize=(1.45 * len(cols), 6.4))
    for j, key in enumerate(cols):
        pick = rng.choice(sorted(groups[key]), size=min(2, len(groups[key])), replace=False)
        for k, name in enumerate(pick):
            img = Image.open(os.path.join(a.images, name)).convert('RGB')
            i = idx[name]
            ev = -mb['maps_raw'][i]
            ev = (ev - ev.mean()) / (ev.std() + 1e-8)
            ax = axs[2 * k, j]; ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
            ax2 = axs[2 * k + 1, j]; ax2.imshow(img)
            ax2.imshow(np.array(Image.fromarray(ev.astype(np.float32)).resize(img.size, Image.BILINEAR)),
                       cmap='jet', alpha=0.45, vmin=-2.5, vmax=2.5)
            ax2.set_xticks([]); ax2.set_yticks([])
            pdet = mb['probs'][i, 1]
            pllm = run[name]['p_fake'] if name in run else float('nan')
            ax2.set_xlabel(f'det {pdet:.2f} | LLM {pllm:.2f}', fontsize=6)
        short = 'swap' if key[0] == 'img_face_swapping' else 'attr.'
        axs[0, j].set_title(f'{key[1]}\n({short})', fontsize=7)
    fig.suptitle('TriDF examples as M2F2-Det saw them (rows 2 and 4: detector map, red = suspicious; '
                 'numbers = p(fake))', fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(a.out, 'tridf_examples.png'), dpi=220)
    plt.close(fig)


def scores(a, mb, run, dd):
    fig, axs = plt.subplots(1, 4, figsize=(9, 2.3), sharey=False)
    bins = np.linspace(0, 1, 21)
    sets = [('DD-VQA', dd, 'p_fake', 'explainer'), ('DD-VQA', dd, 'p_det', 'detector'),
            ('TriDF', run, 'p_fake', 'explainer'), ('TriDF', run, 'p_det', 'detector')]
    for ax, (ds, R, key, who) in zip(axs, sets):
        real = [r[key] for r in R.values() if r['truth'] == 'real']
        fake = [r[key] for r in R.values() if r['truth'] == 'fake']
        ax.hist(real, bins=bins, color=BLUE, alpha=0.75, label='real')
        ax.hist(fake, bins=bins, color=ORANGE, alpha=0.75, label='fake')
        ax.axvline(0.5, color='#666666', lw=0.8, ls='--')
        ax.set_title(f'{ds}: {who}', fontsize=8)
        ax.set_xlabel('p(fake)', fontsize=7); ax.tick_params(labelsize=6)
        ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel('images', fontsize=7)
    axs[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'tridf_scores.png'), dpi=220)
    plt.close(fig)


def main(a):
    os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(a.meta))
    mb = np.load(a.mb, allow_pickle=True)
    run = load_run(a.run)
    examples(a, meta, mb, run)
    scores(a, mb, run, load_run(a.ddvqa_run))
    print('saved', os.path.join(a.out, 'tridf_examples.png'), 'and', os.path.join(a.out, 'tridf_scores.png'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--images', required=True)
    p.add_argument('--meta', required=True)
    p.add_argument('--mb', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--ddvqa-run', required=True)
    p.add_argument('--out', default='../results/figures')
    main(p.parse_args())
