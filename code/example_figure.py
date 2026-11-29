"""
Report figure: one fake image where M2F2-Det's final answer contradicts its own explanation.

Panel 1: the face.  Panel 2: the detector's forgery map M_b on top of it.
Panel 3: what the model says when asked to decide, vs. what it writes when the question
already says "fake", with the example sentence that was inside the question.

Usage (Mac, inside ~/Downloads/mb):
  python3 example_figure.py 0_314_347 0_579_701 6_973_970
Needs: images/<name>.jpg, mb_c40_test.npz, DDVQA_det_c40.jsonl, DDVQA_exp_c40.jsonl
Writes: figures/example_<name>.png
"""
import os
import re
import sys
import json
import textwrap
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

IMG_DIR, NPZ, DET, EXP, OUT = 'images', 'mb_c40_test.npz', 'DDVQA_det_c40.jsonl', 'DDVQA_exp_c40.jsonl', 'figures'


def clean(t):
    return t.replace('<s>', '').replace('</s>', '').strip()


def main(names):
    os.makedirs(OUT, exist_ok=True)
    d = np.load(NPZ, allow_pickle=True)
    idx = {str(i)[:-4]: k for k, i in enumerate(d['images'])}
    det = {os.path.basename(json.loads(l)['image'])[:-4]: clean(json.loads(l)['text']) for l in open(DET)}
    exp = [json.loads(l) for l in open(EXP)]

    for name in names:
        k = idx[name]
        p_fake = float(d['probs'][k, 1])
        truth = 'fake' if int(d['labels'][k]) == 1 else 'real'
        img = Image.open(os.path.join(IMG_DIR, name + '.jpg')).convert('RGB')
        mb = d['maps_raw'][k]
        ev = -(mb - mb.mean()) / (mb.std() + 1e-8)          # low M_b = forgery evidence
        ev = np.array(Image.fromarray(ev.astype(np.float32)).resize(img.size, Image.BILINEAR))

        # explanation questions for this image: prefer per-part ones with an example sentence
        rows = [x for x in exp if x['image'].endswith(name + '.jpg')]
        pick = []
        for x in rows:
            q = x['prompt'].split('<deepfake>')[-1]
            m = re.search(r'directly answer why (?:like )?"([^"]+)"', q)
            part = re.search(r'The (\w+) in the image', q)
            if m and part:
                pick.append((part.group(1), m.group(1).strip(), clean(x['text'])))
        pick = pick[:3]

        fig = plt.figure(figsize=(13, 5.6))
        ax1 = fig.add_axes([0.01, 0.12, 0.24, 0.76]); ax1.imshow(img); ax1.axis('off')
        ax1.set_title(f'{name}.jpg   (truth: {truth.upper()})', fontsize=11)
        ax2 = fig.add_axes([0.26, 0.12, 0.24, 0.76]); ax2.imshow(img); ax2.axis('off')
        im = ax2.imshow(ev, cmap='jet', alpha=0.45, vmin=-2.5, vmax=2.5)   # same scale as detector_map_figure.py
        ax2.set_title(f'Detector: p(fake) = {p_fake:.3f}\n(red = suspicious)', fontsize=11)
        cax = fig.add_axes([0.28, 0.09, 0.20, 0.022])
        sm = plt.cm.ScalarMappable(cmap='jet', norm=plt.Normalize(-2.5, 2.5))
        cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
        cb.ax.tick_params(labelsize=8)
        cb.ax.set_title('forgery evidence (red = suspicious)', fontsize=8)

        ax3 = fig.add_axes([0.52, 0.02, 0.47, 0.92]); ax3.axis('off')
        L = 0.048                                              # height of one text line (axes units)

        def put(x, txt, n_line_gap=0.4, **kw):
            nonlocal y
            lines = textwrap.wrap(txt, 72)
            ax3.text(x, y, '\n'.join(lines), va='top', linespacing=1.25, **kw)
            y -= L * len(lines) + L * n_line_gap

        y = 0.98
        put(0, 'Asked: "Is this image real or fake?"', 0.2, fontsize=10.5, weight='bold')
        put(0.03, f'Model: "{det.get(name, "?")}"', 1.0, fontsize=10.5, color='tab:blue')
        put(0, 'Told: "The <part> in the image is fake, tell me why ... like \'<example>\'"', 0.4,
            fontsize=10.5, weight='bold')
        for part, ex, ans in pick:
            put(0.03, f'{part}:', 0.1, fontsize=10, weight='bold')
            put(0.06, f'example in question: "{ex}"', 0.1, fontsize=9.5, color='gray')
            put(0.06, f'model wrote: "{ans}"', 0.6, fontsize=9.5, color='tab:red')
        out = os.path.join(OUT, f'example_{name}.png')
        plt.savefig(out, dpi=170)
        plt.close(fig)
        print('saved', out)


if __name__ == '__main__':
    main(sys.argv[1:] or ['0_314_347'])
