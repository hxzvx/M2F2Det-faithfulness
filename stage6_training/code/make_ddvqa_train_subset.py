"""
Pick a class-balanced, reproducible subset of DD-VQA TRAINING-split images (symlinks, no copies), leaving out every
image that shares a source-video id with any test image, so the 144 test images stay a clean held-out set.
Standard library only (runs in any Python).

Usage:  python make_ddvqa_train_subset.py --src utils/DDVQA_images/c40/train --test utils/DDVQA_images/c40/test \
            --per-class 300 --out outputs/ddvqa_train/images
"""
import os
import random
import argparse


def vids(fn):
    return set(os.path.splitext(fn)[0].split('_')[1:])


def main(a):
    test = [f for f in os.listdir(a.test) if f.endswith('.jpg')]
    test_v = set().union(*[vids(f) for f in test])
    files = sorted(f for f in os.listdir(a.src) if f.endswith('.jpg'))
    clean = [f for f in files if f not in test and not (vids(f) & test_v)]
    real = [f for f in clean if f.startswith('5')]
    fake = [f for f in clean if not f.startswith('5')]
    rng = random.Random(0)
    rng.shuffle(real)
    rng.shuffle(fake)
    pick = real[:a.per_class] + fake[:a.per_class]
    os.makedirs(a.out, exist_ok=True)
    for f in pick:
        dst = os.path.join(a.out, f)
        if not os.path.exists(dst):
            os.symlink(os.path.abspath(os.path.join(a.src, f)), dst)
    print(f'training split: {len(files)} images; {len(files) - len(clean)} removed (share a video with the test set); '
          f'picked {min(len(real), a.per_class)} real + {min(len(fake), a.per_class)} fake -> {a.out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--src', required=True)
    p.add_argument('--test', required=True)
    p.add_argument('--per-class', type=int, default=300)
    p.add_argument('--out', required=True)
    main(p.parse_args())
