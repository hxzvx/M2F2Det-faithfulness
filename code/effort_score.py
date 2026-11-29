"""
Run the Effort detector (Yan et al., ICML 2025; checkpoint trained on FaceForensics++) on a folder of images
and save its fake probability for every image. No training.

Uses the authors' own code (DeepfakeBench/training/demo.py): their model loader, their dlib face alignment
(81-point landmarks, 224x224 aligned crop) and their CLIP-style preprocessing. If dlib finds no face in an
image, the whole image is resized to 224x224 instead, and the image is marked face_found=false.

Labels follow the DD-VQA/TriDF naming rule used everywhere in this project: names starting with 5 are real.
Output: one JSON file {"<image stem>": {"p_fake": .., "face_found": ..}} plus a summary
(accuracy at 0.5, AUC, images called fake, fakes caught; TriDF also per type).

Run from anywhere (the script adds the Effort code to the path):
  python effort_score.py --effort-root /shared/g00111314/projects/Effort-AIGI-Detection/DeepfakeBench \
      --weights <...>/effort_ffpp.pth --landmarks <...>/shape_predictor_81_face_landmarks.dat \
      --images /shared/g00111314/data/checks/tridf_orig --out ../results/effort/effort_TriDF.json
"""
import os
import sys
import json
import glob
import argparse

import numpy as np


def auc(s, y):
    s, y = np.asarray(s), np.asarray(y)
    pos, neg = s[y == 1][:, None], s[y == 0][None]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def summary(name, stems, probs):
    y = np.array([0 if s.startswith('5') else 1 for s in stems])
    p = np.array(probs)
    pred = (p > 0.5).astype(int)
    print(f"{name:14} n={len(y):4}  acc@0.5={100 * (pred == y).mean():5.1f}  AUC={auc(p, y):.3f}  "
          f"called fake={int(pred.sum()):4}  fakes caught={100 * pred[y == 1].mean():5.1f}%")


def main(a):
    training = os.path.join(a.effort_root, 'training')
    sys.path.insert(0, training)
    os.chdir(a.effort_root)                       # the authors' config paths are relative to DeepfakeBench/
    import cv2
    import torch
    import dlib
    import demo                                    # authors' inference code

    cfg = a.config or os.path.join(training, 'config', 'detector', 'effort.yaml')
    model = demo.load_detector(cfg, a.weights)
    device = demo.device
    face_detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(a.landmarks)

    files = sorted(glob.glob(os.path.join(a.images, '*.jpg')) + glob.glob(os.path.join(a.images, '*.png')))
    print(f'{len(files)} images, device {device}', flush=True)
    out, n_noface = {}, 0
    for k, f in enumerate(files):
        img = cv2.imread(f)
        if img is None:
            print('could not read', f); continue
        face, found = None, False
        try:
            r = demo.extract_aligned_face_dlib(face_detector, predictor, img, res=224)
            if isinstance(r, tuple) and len(r) == 3 and r[0] is not None:
                face, found = r[0], True
        except Exception:
            face = None
        if face is None:
            n_noface += 1
            face = cv2.resize(img, (224, 224), interpolation=cv2.INTER_CUBIC)
        x = demo.preprocess_face(face).to(device)
        data = {'image': x, 'label': torch.tensor([0]).to(device)}
        with torch.inference_mode():
            preds = demo.inference(model, data)
        p = float(np.asarray(preds['prob'].squeeze().cpu().numpy()).reshape(-1)[0])
        out[os.path.splitext(os.path.basename(f))[0]] = {'p_fake': p, 'face_found': found}
        if (k + 1) % 50 == 0:
            print(f'{k + 1}/{len(files)}', flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print(f'saved {a.out}; no face found (whole image used) for {n_noface} images\n')
    stems = list(out)
    summary('all', stems, [out[s]['p_fake'] for s in stems])
    for t in ('fs', 'fa'):
        sub = [s for s in stems if f'_{t}_' in s]
        if sub:
            summary(f'  {t}', sub, [out[s]['p_fake'] for s in sub])
    found = [s for s in stems if out[s]['face_found']]
    if 0 < len(found) < len(stems):
        summary('  face found', found, [out[s]['p_fake'] for s in found])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--effort-root', required=True, help='the DeepfakeBench folder inside Effort-AIGI-Detection')
    p.add_argument('--weights', required=True)
    p.add_argument('--landmarks', required=True, help='shape_predictor_81_face_landmarks.dat')
    p.add_argument('--images', required=True)
    p.add_argument('--config', default=None, help='default: training/config/detector/effort.yaml')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    a.weights, a.landmarks, a.images, a.out = map(os.path.abspath, (a.weights, a.landmarks, a.images, a.out))
    if a.config:
        a.config = os.path.abspath(a.config)
    main(a)
