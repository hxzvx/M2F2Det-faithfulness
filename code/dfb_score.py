"""
Run a DeepfakeBench detector (released FF++ c23 checkpoint, e.g. Xception or UCF) on a folder of face images
and save its fake probability per image. No training. Same output format as effort_score.py / gend_score.py,
so gate_score_updated.py --pdet-json works unchanged.

Preprocessing: our images are already face crops, so each image is resized to the detector's input
resolution and normalised with the mean/std from its DeepfakeBench config.
The script prints how many checkpoint weights were loaded / missing; both 'missing' and 'unexpected' should be
(close to) zero, otherwise the checkpoint does not match the model and the scores are meaningless.

Usage:
  python dfb_score.py --dfb-root /shared/g00111314/projects/DeepfakeBench --detector xception \
      --images <folder> --out ../results/dfb/xception_X.json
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
    training = os.path.join(a.dfb_root, 'training')
    sys.path.insert(0, training)
    os.chdir(a.dfb_root)                     # DeepfakeBench config paths are relative to its root
    import yaml
    import torch
    from PIL import Image
    # DeepfakeBench imports imgaug (for training-time augmentation), which still uses np.sctypes,
    # removed in NumPy 2. Restore it before the import; it is not used at inference.
    if not hasattr(np, 'sctypes'):
        np.sctypes = {'float': [np.float16, np.float32, np.float64],
                      'int': [np.int8, np.int16, np.int32, np.int64],
                      'uint': [np.uint8, np.uint16, np.uint32, np.uint64],
                      'complex': [np.complex64, np.complex128],
                      'others': [bool, object, bytes, str, np.void]}
    from detectors import DETECTOR

    cfg = yaml.safe_load(open(os.path.join(training, 'config', 'detector', f'{a.detector}.yaml')))
    test_cfg = os.path.join(training, 'config', 'test_config.yaml')
    if os.path.exists(test_cfg):
        for k, v in (yaml.safe_load(open(test_cfg)) or {}).items():
            cfg.setdefault(k, v)
    res = int(cfg.get('resolution', 256))
    mean = np.array(cfg.get('mean', [0.5, 0.5, 0.5]), dtype=np.float32)
    std = np.array(cfg.get('std', [0.5, 0.5, 0.5]), dtype=np.float32)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = DETECTOR[cfg['model_name']](cfg).to(device).eval()
    ckpt = torch.load(a.weights or os.path.join(training, 'weights', f'{a.detector}_best.pth'), map_location='cpu')
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        ckpt = ckpt['state_dict']
    ckpt = {k[7:] if k.startswith('module.') else k: v for k, v in ckpt.items()}
    r = model.load_state_dict(ckpt, strict=False)
    print(f'{a.detector}: resolution {res}, mean {mean.tolist()}, std {std.tolist()}, device {device}; '
          f'missing keys {len(r.missing_keys)}, unexpected keys {len(r.unexpected_keys)}', flush=True)
    if r.missing_keys:
        print('  e.g. missing:', r.missing_keys[:5], flush=True)

    files = sorted(glob.glob(os.path.join(a.images, '*.jpg')) + glob.glob(os.path.join(a.images, '*.png')))
    out, k_first = {}, True
    for i in range(0, len(files), a.batch):
        chunk = files[i:i + a.batch]
        arr = [((np.asarray(Image.open(f).convert('RGB').resize((res, res), Image.BICUBIC), np.float32) / 255.0)
                - mean) / std for f in chunk]
        x = torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).contiguous().to(device)
        data = {'image': x, 'label': torch.zeros(len(chunk), dtype=torch.long, device=device)}
        with torch.no_grad():
            pred = model(data, inference=True)
        if 'prob' in pred:
            prob = pred['prob']
        else:                                   # e.g. UCF in inference mode returns only logits
            logits = pred['cls'] if 'cls' in pred else next(v for v in pred.values() if torch.is_tensor(v))
            prob = torch.softmax(logits, dim=1)[:, 1] if logits.dim() == 2 and logits.shape[1] == 2 else torch.sigmoid(logits)
        if k_first:
            print('model outputs:', {k: tuple(v.shape) for k, v in pred.items() if torch.is_tensor(v)}, flush=True)
            k_first = False
        prob = prob.reshape(-1).float().cpu().numpy()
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
    p.add_argument('--dfb-root', required=True, help='the cloned DeepfakeBench repository')
    p.add_argument('--detector', required=True, help='config name, e.g. xception or ucf')
    p.add_argument('--weights', default=None, help='default: training/weights/<detector>_best.pth')
    p.add_argument('--images', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--batch', type=int, default=32)
    a = p.parse_args()
    a.images, a.out = os.path.abspath(a.images), os.path.abspath(a.out)
    if a.weights:
        a.weights = os.path.abspath(a.weights)
    main(a)
