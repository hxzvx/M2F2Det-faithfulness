"""
Run the GenD detector (Yermakov et al., 2025; Hugging Face checkpoint, CLIP ViT-L/14) on a folder of face
images and save its fake probability per image. No training. Same output format as effort_score.py, so
gate_score_updated.py --pdet-json works unchanged.

Which output index means "fake" is read from the model config (id2label) if it is there; otherwise index 1.
Use --fake-index to override. The summary prints the AUC: an AUC far below 0.5 means the index is flipped.

Labels follow the project rule: image names starting with 5 are real.

Usage:
  python gend_score.py --gend-root /shared/g00111314/projects/GenD --images <folder> --out ../results/gend/gend_X.json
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
    print(f"{name:12} n={len(y):4}  acc@0.5={100 * (pred == y).mean():5.1f}  AUC={auc(p, y):.3f}  "
          f"called fake={int(pred.sum()):4}  fakes caught={100 * pred[y == 1].mean():5.1f}%", flush=True)


def main(a):
    sys.path.insert(0, a.gend_root)
    import torch
    from PIL import Image
    from src.hf.modeling_gend import GenD

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = GenD.from_pretrained(a.model).to(device).eval()
    id2label = getattr(getattr(model, 'config', None), 'id2label', None) or {}
    fake_idx = a.fake_index
    if fake_idx is None:
        fake_idx = next((int(k) for k, v in id2label.items() if 'fake' in str(v).lower()), 1)
    print(f'model {a.model} on {device}; id2label={id2label}; using index {fake_idx} as fake', flush=True)

    files = sorted(glob.glob(os.path.join(a.images, '*.jpg')) + glob.glob(os.path.join(a.images, '*.png')))
    out = {}
    for i in range(0, len(files), a.batch):
        chunk = files[i:i + a.batch]
        x = torch.stack([model.feature_extractor.preprocess(Image.open(f).convert('RGB')) for f in chunk]).to(device)
        with torch.no_grad():
            prob = model(x).softmax(dim=-1)[:, fake_idx].float().cpu().numpy()
        for f, p in zip(chunk, prob):
            out[os.path.splitext(os.path.basename(f))[0]] = {'p_fake': float(p)}
        print(f'{min(i + a.batch, len(files))}/{len(files)}', flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print(f'saved {a.out}\n')
    stems = list(out)
    summary('all', stems, [out[s]['p_fake'] for s in stems])
    for t in ('fs', 'fa'):
        sub = [s for s in stems if f'_{t}_' in s]
        if sub:
            summary(f'  {t}', sub, [out[s]['p_fake'] for s in sub])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--gend-root', required=True, help='the cloned GenD repository (contains src/)')
    p.add_argument('--model', default='yermandy/GenD_CLIP_L_14')
    p.add_argument('--images', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--fake-index', type=int, default=None)
    main(p.parse_args())
