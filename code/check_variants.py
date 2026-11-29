"""
Is it the detector, or our data preparation?  Builds three image folders for detector-only runs. CPU, ~1 min.

  ddvqa_reenc  POSITIVE CONTROL. The 144 DD-VQA test images passed through exactly the TriDF preparation
               (resize to 256x256, JPEG quality 95). If the detector stays near its usual 71.5% here,
               our preparation is not what breaks it.
  tridf_orig   The same 400 TriDF images as in our run, but the ORIGINAL files: original size and format
               (PNG stays PNG), only renamed with the 5_/1_ label prefix.
  tridf_crop   The same 400 images cropped tighter, closer to DD-VQA's face crops: the central face box of
               the aligned photo (left 17.5%, top 20%, right 82.5%, bottom 85% of the image), resized to
               224x224 and saved as PNG (no extra compression).

If AUC on tridf_orig and tridf_crop stays near 0.68, the preparation is not the cause: the detector is.

Usage:
  python check_variants.py --ddvqa /shared/g00111314/projects/M2F2_Det/utils/DDVQA_images/c40/test \
      --tridf-root /shared/g00111314/data/TriDF --tridf-meta /shared/g00111314/data/TriDF_m2f2/tridf_meta.json \
      --out /shared/g00111314/data/checks
"""
import os
import json
import glob
import argparse

from PIL import Image

CROP = (0.175, 0.20, 0.825, 0.85)


def main(a):
    # 1. positive control
    d1 = os.path.join(a.out, 'ddvqa_reenc'); os.makedirs(d1, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.ddvqa, '*.jpg')))
    for f in files:
        Image.open(f).convert('RGB').resize((256, 256), Image.BICUBIC).save(
            os.path.join(d1, os.path.basename(f)), quality=95)
    print(f'ddvqa_reenc: {len(files)} images')

    meta = json.load(open(a.tridf_meta))
    d2 = os.path.join(a.out, 'tridf_orig'); os.makedirs(d2, exist_ok=True)
    d3 = os.path.join(a.out, 'tridf_crop'); os.makedirs(d3, exist_ok=True)
    sizes = {}
    for m in meta:
        src = os.path.join(a.tridf_root, m['source'])
        stem = os.path.splitext(m['image'])[0]            # e.g. 1_fs_DiffSwap_0003
        ext = os.path.splitext(src)[1].lower()
        img = Image.open(src).convert('RGB')
        sizes[img.size] = sizes.get(img.size, 0) + 1
        # original file, untouched pixels (JPEG/PNG kept as they are)
        if ext in ('.jpg', '.jpeg'):
            with open(src, 'rb') as fi, open(os.path.join(d2, stem + '.jpg'), 'wb') as fo:
                fo.write(fi.read())
        else:
            img.save(os.path.join(d2, stem + '.png'))
        w, h = img.size
        box = (int(CROP[0] * w), int(CROP[1] * h), int(CROP[2] * w), int(CROP[3] * h))
        img.crop(box).resize((224, 224), Image.BICUBIC).save(os.path.join(d3, stem + '.png'))
    print(f'tridf_orig and tridf_crop: {len(meta)} images each; original sizes: {sizes}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ddvqa', required=True)
    p.add_argument('--tridf-root', required=True)
    p.add_argument('--tridf-meta', required=True)
    p.add_argument('--out', required=True)
    main(p.parse_args())
