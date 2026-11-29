"""
Face landmarks, part masks + grounding of M_b.

1. Detects 468 face landmarks on each DD-VQA c40 test image (MediaPipe face mesh
   model run with LiteRT) and builds region masks on the 24x24 M_b grid:
   eyes, eyebrows, nose, mouth, skin (face minus the other parts).
2. Reads the explanation file and the DD-VQA annotated regions for each fake image
   (the region list inside "This image is fake. Describe ... based on <regions>").
3. Grounding test: is the model's forgery evidence (low M_b, z-scored inside the
   face) higher in the annotated regions than in the non-annotated ones?

Usage:
  python landmarks_grounding.py --mb mb_c40_test.npz --exp DDVQA_exp_c40.jsonl \
      --images <folder with c40/test jpgs> --landmark-model face_landmark.tflite --out grounding_out
"""
import os
import re
import json
import argparse
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

REGIONS = {
    'eyes': [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
             263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
    'eyebrows': [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
    'nose': [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 97, 326, 327, 64, 294, 48, 278, 115, 344, 129, 358, 220, 440],
    'mouth': [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185],
}
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
             148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
# Left/right halves are drawn as separate polygons so the two eyes don't merge into one blob.
SPLIT = {'eyes': 16, 'eyebrows': 10}
PARTS = ['eyes', 'eyebrows', 'nose', 'mouth', 'skin']


def convex_hull(pts):
    pts = sorted(map(tuple, pts))
    def cross(o, a, b): return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0: lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0: upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def landmarks(interp, img):
    """468 (x, y) landmarks in image pixel coords. Image is a tight face crop: pad 25% like MediaPipe."""
    w, h = img.size
    pad = int(0.25 * w)
    canvas = Image.new('RGB', (w + 2 * pad, h + 2 * pad))
    canvas.paste(img, (pad, pad))
    x = np.asarray(canvas.resize((192, 192), Image.BILINEAR), dtype=np.float32)[None] / 255.0
    inp, outs = interp.get_input_details()[0], interp.get_output_details()
    interp.set_tensor(inp['index'], x)
    interp.invoke()
    lm = interp.get_tensor(outs[0]['index']).reshape(468, 3)[:, :2]
    score = float(interp.get_tensor(outs[1]['index']).reshape(-1)[0])
    lm = lm / 192.0 * canvas.size[0] - pad
    return lm, score


def region_masks(lm, size, grid=24, dilate=3):
    """Pixel masks -> fraction of each grid cell covered, per region."""
    masks = {}
    for name, idx in REGIONS.items():
        m = Image.new('L', size, 0)
        d = ImageDraw.Draw(m)
        groups = [idx[:SPLIT[name]], idx[SPLIT[name]:]] if name in SPLIT else [idx]
        for g in groups:
            d.polygon([tuple(p) for p in convex_hull(lm[g])], fill=255)
        m = np.array(m) > 0
        if dilate:
            from scipy.ndimage import binary_dilation
            m = binary_dilation(m, iterations=dilate)
        masks[name] = m
    face = Image.new('L', size, 0)
    ImageDraw.Draw(face).polygon([tuple(p) for p in lm[FACE_OVAL]], fill=255)
    face = np.array(face) > 0
    other = np.zeros_like(face)
    for v in masks.values(): other |= v
    masks['skin'] = face & ~other
    masks['face'] = face
    out = {}
    for k, m in masks.items():
        mm = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((grid, grid), Image.BOX)) / 255.0
        out[k] = mm
    return out


def smooth3(m):
    p = np.pad(m, 1, mode='edge')
    return sum(p[i:i + m.shape[0], j:j + m.shape[1]] for i in range(3) for j in range(3)) / 9.0


def auc(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels)
    order = np.argsort(scores, kind='mergesort')
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    for v in np.unique(scores):
        t = scores == v
        if t.sum() > 1: ranks[t] = ranks[t].mean()
    pos = labels == 1
    return (ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())


def main(a):
    from ai_edge_litert.interpreter import Interpreter
    os.makedirs(a.out, exist_ok=True)
    d = np.load(a.mb)
    names, labels, maps, probs = list(d['images']), d['labels'], d['maps_raw'], d['probs']

    interp = Interpreter(a.landmark_model); interp.allocate_tensors()
    reg, lm_all, lm_score = {}, {}, {}
    for n in names:
        img = Image.open(os.path.join(a.images, n)).convert('RGB')
        lm, s = landmarks(interp, img)
        lm_all[n], lm_score[n] = lm, s
        reg[n] = region_masks(lm, img.size)
    np.savez_compressed(os.path.join(a.out, 'regions.npz'), images=np.array(names),
                        landmarks=np.stack([lm_all[n] for n in names]),
                        **{f'mask_{k}': np.stack([reg[n][k] for n in names]) for k in PARTS + ['face']})

    # Landmark sanity overlays
    for n in names[:4] + [x for x in names if x[0] != '5'][:4]:
        img = Image.open(os.path.join(a.images, n)).convert('RGB').resize((448, 448))
        dr = ImageDraw.Draw(img); s = 448 / 224
        for k, col in zip(REGIONS, ['red', 'yellow', 'lime', 'cyan']):
            for i in REGIONS[k]:
                x, y = lm_all[n][i] * s; dr.ellipse([x - 2, y - 2, x + 2, y + 2], fill=col)
        img.save(os.path.join(a.out, f'landmarks_{n.replace(".jpg", ".png")}'))

    # Evidence map: low M_b = suspicious. z-score inside the face, light smoothing.
    def evidence(i, n):
        m = smooth3(maps[i]); f = reg[n]['face'] > 0.5
        mu, sd = m[f].mean(), m[f].std() + 1e-6
        return -(m - mu) / sd

    def region_score(E, w):
        return float((E * w).sum() / (w.sum() + 1e-6)) if w.sum() > 0.5 else np.nan

    # DD-VQA annotated regions for fakes ("This image is fake. Describe ... based on <list>")
    exp = [json.loads(l) for l in open(a.exp)]
    ann = defaultdict(set)
    for x in exp:
        p = x['prompt'].split('<deepfake>\n')[1]
        m = re.search(r'This image is fake\. Describe the authenticity of the image based on (.*?)\.', p)
        if m:
            for r in m.group(1).split(','):
                r = r.strip()
                if r in PARTS: ann[x['image']].add(r)

    rows, pair_s, pair_y, hits, rand_hits = [], [], [], [], []
    for i, n in enumerate(names):
        E = evidence(i, n)
        scores = {r: region_score(E, reg[n][r]) for r in PARTS}
        row = {'image': n, 'label': int(labels[i]), 'p_fake': float(probs[i, 1]), 'landmark_conf': lm_score[n],
               'annotated': sorted(ann.get(n, [])), **{f'E_{r}': scores[r] for r in PARTS}}
        rows.append(row)
        A = ann.get(n, set())
        valid = [r for r in PARTS if not np.isnan(scores[r])]
        if labels[i] == 1 and A and len(A) < len(valid):      # need both annotated and non-annotated regions
            for r in valid:
                pair_s.append(scores[r]); pair_y.append(int(r in A))
            top = max(valid, key=lambda r: scores[r])
            hits.append(int(top in A)); rand_hits.append(len(A & set(valid)) / len(valid))

    json.dump(rows, open(os.path.join(a.out, 'per_image_region_evidence.json'), 'w'), indent=1)

    res = {
        'n_images': len(names),
        'n_fake_with_annotation': int(sum(1 for n in names if ann.get(n))),
        'n_fake_used_in_grounding': len(hits),
        'region_pairs': len(pair_y),
        'grounding_AUC_annotated_vs_not': float(auc(pair_s, pair_y)) if pair_y else None,
        'pointing_hit_rate_top_region': float(np.mean(hits)) if hits else None,
        'pointing_hit_rate_random_baseline': float(np.mean(rand_hits)) if hits else None,
        'mean_evidence_by_region_fake': {r: float(np.nanmean([x[f'E_{r}'] for x in rows if x['label'] == 1])) for r in PARTS},
        'mean_evidence_by_region_real': {r: float(np.nanmean([x[f'E_{r}'] for x in rows if x['label'] == 0])) for r in PARTS},
        'landmark_conf_min': float(min(lm_score.values())),
    }
    json.dump(res, open(os.path.join(a.out, 'grounding_summary.json'), 'w'), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mb', required=True)
    p.add_argument('--exp', required=True)
    p.add_argument('--images', required=True)
    p.add_argument('--landmark-model', required=True)
    p.add_argument('--out', default='grounding_out')
    main(p.parse_args())
