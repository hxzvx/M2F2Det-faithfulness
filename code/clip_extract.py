"""
Frozen CLIP ViT-L/14 image embeddings for the trained linear-probe referee (clip_probe.py).   GPU, ~1-3 min per set.
The CLIP model is the vision encoder family M2F2-Det itself builds on; only its output embedding is used,
no weights change. Output per set: clip_<NAME>.npz with images and E (n x 768, L2-normalised, float16).

Usage (any environment with torch + transformers, e.g. the M2F2-Det conda env):
  python -u clip_extract.py --set DDVQA=utils/DDVQA_images/c40/test --set TriDF=/.../images --out-dir outputs/clip
"""
import os
import argparse

import numpy as np


def main(a):
    import torch
    from PIL import Image
    from tqdm import tqdm
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    try:
        proc = CLIPImageProcessor.from_pretrained(a.model, local_files_only=True)
        model = CLIPVisionModelWithProjection.from_pretrained(a.model, local_files_only=True)
    except Exception:
        proc = CLIPImageProcessor.from_pretrained(a.model)
        model = CLIPVisionModelWithProjection.from_pretrained(a.model)
    model = model.half().cuda().eval()
    os.makedirs(a.out_dir, exist_ok=True)
    for spec in a.set:
        name, d = spec.split('=', 1)
        out = os.path.join(a.out_dir, f'clip_{name}.npz')
        if os.path.exists(out):
            print(f'{out} exists, skipped', flush=True)
            continue
        images = sorted(f for f in os.listdir(d) if f.lower().endswith(('.jpg', '.png')))
        E = []
        for i in tqdm(range(0, len(images), a.batch), desc=name):
            batch = [Image.open(os.path.join(d, f)).convert('RGB') for f in images[i:i + a.batch]]
            x = proc(images=batch, return_tensors='pt')['pixel_values'].half().cuda()
            with torch.inference_mode():
                e = model(pixel_values=x).image_embeds.float()
            E.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        np.savez_compressed(out, images=np.array(images), E=np.concatenate(E).astype(np.float16))
        print(f'wrote {out}: {len(images)} images', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='openai/clip-vit-large-patch14-336')
    p.add_argument('--set', action='append', required=True, help='NAME=image_dir (repeatable)')
    p.add_argument('--out-dir', default='outputs/clip')
    p.add_argument('--batch', type=int, default=32)
    main(p.parse_args())
