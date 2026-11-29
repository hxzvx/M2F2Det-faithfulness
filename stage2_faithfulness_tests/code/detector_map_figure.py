"""
Redraw the detector maps (M_b) with one colour rule for the whole report:
RED = where the detector sees forgery evidence (low M_b), BLUE = looks real.

The earlier overlays showed raw M_b, where LOW values mean fake, so blue was the
suspicious area. Here we plot E = -z(M_b): M_b is z-scored within each image and negated,
then drawn on a fixed scale (-2.5..2.5) so colours mean the same thing in every picture.

Usage (Mac, inside ~/Downloads/mb):  python3 detector_map_figure.py            (per-image scale)
                                      python3 detector_map_figure.py --global   (one scale for all)
Needs: images/*.jpg, mb_c40_test.npz
Writes: overlays_v2/<name>.png for all 144 images, and overlays_v2/grid.png (4 fake + 4 real)
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

VMAX = 2.5


def evidence(mb, size, mu=None, sd=None):
    mu = mb.mean() if mu is None else mu
    sd = mb.std() if sd is None else sd
    e = -(mb - mu) / (sd + 1e-8)
    return np.array(Image.fromarray(e.astype(np.float32)).resize(size, Image.BILINEAR))


def draw(ax_img, ax_map, img, ev, title):
    ax_img.imshow(img); ax_img.axis('off'); ax_img.set_title(title, fontsize=9)
    ax_map.imshow(img); ax_map.axis('off')
    return ax_map.imshow(ev, cmap='jet', alpha=0.45, vmin=-VMAX, vmax=VMAX)


def main(grid_names, scale):
    d = np.load('mb_c40_test.npz', allow_pickle=True)
    os.makedirs('overlays_v2', exist_ok=True)
    # 'image': z-score within each image -> shows WHERE the detector looks (every map has some red)
    # 'global': one mean/std over all 144 maps -> also shows HOW MUCH (fakes come out redder overall)
    mu, sd = (float(d['maps_raw'].mean()), float(d['maps_raw'].std())) if scale == 'global' else (None, None)
    info = {}
    for k, fn in enumerate(map(str, d['images'])):
        img = Image.open(os.path.join('images', fn)).convert('RGB')
        truth = 'fake' if int(d['labels'][k]) == 1 else 'real'
        p = float(d['probs'][k, 1])
        ev = evidence(d['maps_raw'][k], img.size, mu, sd)
        info[fn[:-4]] = (img, ev, f'{fn}  truth: {truth}  p(fake)={p:.2f}')
        fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.6))
        im = draw(ax[0], ax[1], img, ev, info[fn[:-4]][2])
        ax[1].set_title('detector map (red = suspicious)', fontsize=9)
        fig.colorbar(im, ax=ax[1], fraction=0.046, pad=0.02, label='forgery evidence (z)')
        plt.savefig(os.path.join('overlays_v2', fn[:-4] + '.png'), dpi=130, bbox_inches='tight')
        plt.close(fig)

    names = grid_names or ['0_078_955', '0_044_945', '0_114_102', '0_314_347',
                           '5_000', '5_035', '5_012', '5_024']
    fig, ax = plt.subplots(2, 4, figsize=(14, 7.6))
    ax = ax.ravel()
    for a, n in zip(ax, names):
        img, ev, t = info[n]
        a.imshow(img); a.imshow(ev, cmap='jet', alpha=0.45, vmin=-VMAX, vmax=VMAX)
        a.axis('off'); a.set_title(t.replace('  truth', '\ntruth'), fontsize=9)
    sm = plt.cm.ScalarMappable(cmap='jet', norm=plt.Normalize(-VMAX, VMAX))
    fig.colorbar(sm, ax=ax.tolist(), fraction=0.02, pad=0.01, label='forgery evidence (red = suspicious)')
    how = 'one scale for all images' if scale == 'global' else 'normalised within each image'
    fig.suptitle(f'M2F2-Det detector map M_b, {how} (top: fake, bottom: real)', fontsize=12)
    out = 'grid_global.png' if scale == 'global' else 'grid.png'
    plt.savefig(os.path.join('overlays_v2', out), dpi=160, bbox_inches='tight')
    print(f'saved overlays_v2/ (144 images + {out})')


if __name__ == '__main__':
    args = sys.argv[1:]
    scale = 'global' if '--global' in args else 'image'
    main([x for x in args if not x.startswith('--')], scale)
