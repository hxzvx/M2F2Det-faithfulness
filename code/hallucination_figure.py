"""
Figure for the hallucination check: every fake the model explained with facial hair
(beard or moustache), with the claim and the team's label (is it visible?).

Usage (Mac, in the folder with the test images in images/):
  python3 hallucination_figure.py hallucination_labels.csv images claimed_facial_hair.png
"""
import sys
import csv
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from hallucination_check import resolve


def main(sheet, img_dir, out, feature='facial hair', cols=7):
    rows = [r for r in csv.DictReader(open(sheet)) if r['feature'] == feature]
    n = len(rows)
    nr = math.ceil(n / cols)
    fig, axs = plt.subplots(nr, cols, figsize=(cols * 1.55, nr * 1.85))
    for ax in axs.ravel():
        ax.axis('off')
    colour = {'yes': 'tab:green', 'no': 'tab:red', 'unsure': 'tab:orange'}
    for ax, r in zip(axs.ravel(), rows):
        ax.imshow(Image.open(f"{img_dir}/{r['image']}").convert('RGB'))
        lab = resolve(r)
        word = 'moustache' if 'mustache' in r['claim_in_explanation'].lower() else 'beard'
        ax.set_title(f"{r['image'][:-4]}\nclaims {word}; visible: {lab or '?'}", fontsize=6.5,
                     color=colour.get(lab, 'black'))
    plt.tight_layout(pad=0.3)
    plt.savefig(out, dpi=220)
    print('saved', out, n, 'images')


if __name__ == '__main__':
    main(*sys.argv[1:4])
