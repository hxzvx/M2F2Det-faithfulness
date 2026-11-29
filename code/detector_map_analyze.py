"""
Quick analysis of M2F2-Det's attention map M_b (output of detector_map_extract.py).

Answers: does M_b separate real from fake, which direction (high or low = fake),
and WHERE on the face real and fake maps differ.

Usage (Mac or HPC):  python detector_map_analyze.py ~/Downloads/mb/mb_c40_test.npz
Writes mb_analysis.png and prints a small table next to the .npz file.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def auc(scores, labels):
    """ROC AUC (fake = positive) via the rank formula; 0.5 = no separation."""
    order = np.argsort(scores)
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


path = sys.argv[1] if len(sys.argv) > 1 else 'outputs/mb/mb_c40_test.npz'
d = np.load(path)
maps, labels, probs, names = d['maps_raw'], d['labels'], d['probs'], d['images']
flat = maps.reshape(len(maps), -1)

print(f'{len(labels)} images: {labels.sum()} fake, {(1 - labels).sum()} real')
print(f'Detector alone (p_fake = probs[:,1] > 0.5): acc = {((probs[:, 1] > 0.5) == labels).mean():.3f}, '
      f'AUC = {auc(probs[:, 1], labels):.3f}')
print('\nHow well does each M_b summary separate fake from real? (AUC; <0.5 means LOW value = fake)')
stats = {
    'mean': flat.mean(1), 'max': flat.max(1), 'min': flat.min(1), 'std': flat.std(1),
    'top10%': np.sort(flat, 1)[:, -58:].mean(1), 'bottom10%': np.sort(flat, 1)[:, :58].mean(1),
}
for k, v in stats.items():
    a = auc(v, labels)
    print(f'  {k:10s} AUC = {a:.3f}   (best-direction AUC = {max(a, 1 - a):.3f})')

# By manipulation type (filename prefix; 5 = real)
print('\nMean M_b by filename prefix:')
pref = np.array([n.split('_')[0] for n in names])
for p in sorted(set(pref)):
    m = pref == p
    print(f'  prefix {p}: n={m.sum():3d}  mean M_b={flat[m].mean():+.3f}  detector p_fake={probs[m, 1].mean():.2f}')

# Where do real and fake maps differ? Average maps + per-cell AUC
mean_real, mean_fake = maps[labels == 0].mean(0), maps[labels == 1].mean(0)
cell_auc = np.array([auc(flat[:, i], labels) for i in range(flat.shape[1])]).reshape(24, 24)

fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
vmin, vmax = min(mean_real.min(), mean_fake.min()), max(mean_real.max(), mean_fake.max())
for a, m, t in [(ax[0], mean_real, 'Mean M_b: real'), (ax[1], mean_fake, 'Mean M_b: fake')]:
    im = a.imshow(m, cmap='viridis', vmin=vmin, vmax=vmax); a.set_title(t); fig.colorbar(im, ax=a, fraction=0.046)
im = ax[2].imshow(mean_fake - mean_real, cmap='RdBu_r', vmin=-np.abs(mean_fake - mean_real).max(),
                  vmax=np.abs(mean_fake - mean_real).max())
ax[2].set_title('Fake minus real'); fig.colorbar(im, ax=ax[2], fraction=0.046)
im = ax[3].imshow(cell_auc, cmap='RdBu_r', vmin=0, vmax=1)
ax[3].set_title('Per-cell AUC (red = high means fake)'); fig.colorbar(im, ax=ax[3], fraction=0.046)
for a in ax: a.set_xticks([]); a.set_yticks([])
plt.tight_layout()
out = os.path.join(os.path.dirname(path) or '.', 'mb_analysis.png')
plt.savefig(out, dpi=130)
print(f'\nSaved {out}')
print(f'Per-cell AUC range: {cell_auc.min():.3f} to {cell_auc.max():.3f}')
