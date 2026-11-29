"""detector_map_extract_v2: same as detector_map_extract.py, but also reads .png images (for the preprocessing checks)."""
"""
Extract M2F2-Det's forgery attention map M_b and the detector's fake probability
for every DD-VQA c40 test image.

In the released code, M_b is `clip_scores` inside M2F2Det.forward
(llava/model/deepfake/M2F2Det/model.py): the cosine similarity between each of
the 576 CLIP patch features (a 24x24 grid) and the learned forgery-prompt text
embedding. We patch that forward to keep a copy, then run the normal M2F2-Det
pipeline but generate only 1 token (no long text generation is needed).

Outputs (in outputs/mb/):
  mb_c40_test.npz   - images, labels, maps_raw [N,24,24], maps_scaled [N,24,24],
                      logits [N,2], probs [N,2]
  summary.json      - sanity checks (which logit index is "fake", map stats)
  overlays/*.png    - heatmaps on 12 example images (6 real, 6 fake)

Run from the repo root on a GPU node:  python detector_map_extract.py
"""
import os
import json
import glob
import argparse

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from tqdm import tqdm

from llava.constants import IMAGE_TOKEN_INDEX, DEEPFAKE_TOKEN_INDEX
from llava.model.builder import load_deepfake_model
from llava.mm_utils import tokenizer_hybrid_token, get_model_name_from_path
from llava.model.deepfake.M2F2Det import model as m2f2_module

CAPTURE = {}


def patched_forward(self, images, clip_vision_features=None, use_cached_clip_text_features=False):
    """Copy of M2F2Det.forward that also stores clip_scores (M_b) and logits."""
    new_embeds = images
    B, C, H, W = new_embeds.shape
    if clip_vision_features is None:
        clip_vision_features = self.clip_vision_encoder(new_embeds.to(self.clip_vision_encoder.model.device))
    if use_cached_clip_text_features:
        if self.cached_clip_text_features is None:
            self.cached_clip_text_features = clip_text_features = self.clip_text_encoder()
        else:
            clip_text_features = self.cached_clip_text_features
    else:
        clip_text_features = self.clip_text_encoder()
    clip_vision_features = clip_vision_features.to(self.vision_proj[0].weight.dtype)
    clip_vision_features = self.vision_proj(clip_vision_features)
    clip_text_features = self.text_proj(clip_text_features)
    clip_vision_cls, clip_vision_patches = clip_vision_features[:, 0, :], clip_vision_features[:, 1:, :]
    clip_scores = F.cosine_similarity(
        clip_vision_patches,
        clip_text_features.unsqueeze(1).repeat(B, clip_vision_patches.shape[1], 1),
        dim=-1,
    )
    CAPTURE['mb_raw'] = clip_scores.detach().float().cpu()            # [B, 576], cosine in [-1, 1]
    deepfake_features = self.deepfake_encoder(
        new_embeds.to(self.deepfake_dtype).to(next(self.deepfake_encoder.parameters()).device))
    deepfake_features = self.avgpool2d(deepfake_features).view(B, -1)
    deepfake_features = self.deepfake_proj(deepfake_features)
    clip_vision_cls = self.clip_vision_alpha * clip_vision_cls
    clip_scores = self.clip_text_alpha * clip_scores
    CAPTURE['mb_scaled'] = clip_scores.detach().float().cpu()         # what the classifier sees
    features = torch.cat([clip_scores, clip_vision_cls, deepfake_features], dim=-1)
    output = self.output(features)
    CAPTURE['logits'] = output.detach().float().cpu()                 # [B, 2]
    return output


def save_overlay(img, mb, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    m = (mb - mb.min()) / (mb.max() - mb.min() + 1e-8)
    m_up = np.array(Image.fromarray((m * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)) / 255.0
    fig, ax = plt.subplots(1, 2, figsize=(6, 3))
    ax[0].imshow(img); ax[0].set_title(title, fontsize=8); ax[0].axis('off')
    ax[1].imshow(img); ax[1].imshow(m_up, cmap='jet', alpha=0.5); ax[1].set_title('M_b', fontsize=8); ax[1].axis('off')
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close(fig)


def main(args):
    m2f2_module.M2F2Det.forward = patched_forward     # patch before model creation

    model_name = get_model_name_from_path(args.model_path)
    tokenizer, model, _, _ = load_deepfake_model(args.model_path, None, model_name, False, False, device='cuda')
    model.eval()
    model = model.to('cuda')
    model.load_deepfake_encoder(model.config.deepfake_model_path, verbose=True)

    files = sorted(glob.glob(os.path.join(args.image_dir, '*.jpg')) + glob.glob(os.path.join(args.image_dir, '*.png')))
    print(f'Found {len(files)} images', flush=True)
    os.makedirs(os.path.join(args.out_dir, 'overlays'), exist_ok=True)

    prompt = ("Assistant: A chat between a curious human and an artificial intelligence assistant. "
              "The assistant gives helpful, detailed, and polite answers to the human's questions."
              "###Human: <image>\n <deepfake>\n Determine the authenticity. Is the image real or fake? ###Assistant:")
    input_ids = tokenizer_hybrid_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, DEEPFAKE_TOKEN_INDEX,
                                       return_tensors='pt').unsqueeze(0).to(model.device)

    names, labels, maps_raw, maps_scaled, logits = [], [], [], [], []
    for f in tqdm(files):
        img = Image.open(f).convert('RGB')
        CAPTURE.clear()
        with torch.inference_mode():
            model.generate(input_ids, images=[img], image_sizes=[img.size], deepfake_inputs=[img],
                           do_sample=False, num_beams=1, max_new_tokens=1, use_cache=True)
        if 'mb_raw' not in CAPTURE:
            raise RuntimeError('M_b was not captured - the patched forward did not run.')
        name = os.path.basename(f)
        names.append(name)
        labels.append(0 if name.startswith('5') else 1)   # same rule as eval/eval_judgement.py: 5_* = real
        maps_raw.append(CAPTURE['mb_raw'][0].view(24, 24).numpy())
        maps_scaled.append(CAPTURE['mb_scaled'][0].view(24, 24).numpy())
        logits.append(CAPTURE['logits'][0].numpy())

    labels = np.array(labels)
    maps_raw = np.stack(maps_raw); maps_scaled = np.stack(maps_scaled); logits = np.stack(logits)
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    np.savez_compressed(os.path.join(args.out_dir, 'mb_c40_test.npz'), images=np.array(names), labels=labels,
                        maps_raw=maps_raw, maps_scaled=maps_scaled, logits=logits, probs=probs)

    # Sanity checks: which logit index means "fake", and does M_b differ between real and fake?
    acc1 = float(((probs[:, 1] > 0.5).astype(int) == labels).mean())
    acc0 = float(((probs[:, 0] > 0.5).astype(int) == labels).mean())
    mean_map = maps_raw.reshape(len(labels), -1).mean(1)
    summary = {
        'n_images': int(len(labels)), 'n_fake': int(labels.sum()), 'n_real': int((1 - labels).sum()),
        'detector_acc_if_index1_is_fake': acc1, 'detector_acc_if_index0_is_fake': acc0,
        'mb_raw_mean_real': float(mean_map[labels == 0].mean()), 'mb_raw_mean_fake': float(mean_map[labels == 1].mean()),
        'mb_raw_min': float(maps_raw.min()), 'mb_raw_max': float(maps_raw.max()),
        'clip_text_alpha': float(model.deepfake_encoder.clip_text_alpha.float().item()),
    }
    json.dump(summary, open(os.path.join(args.out_dir, 'summary.json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2), flush=True)

    # 6 real + 6 fake overlays to eyeball
    for cls in (0, 1):
        for i in np.where(labels == cls)[0][:6]:
            img = Image.open(os.path.join(args.image_dir, names[i])).convert('RGB')
            title = f"{names[i]} {'fake' if cls else 'real'} p1={probs[i,1]:.2f}"
            save_overlay(img, maps_raw[i], os.path.join(args.out_dir, 'overlays', os.path.splitext(names[i])[0] + '.png'), title)
    print('Done.', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model-path', default='./checkpoints/llava-v1.5-7b-M2F2-Det')
    p.add_argument('--image-dir', default='./utils/DDVQA_images/c40/test')
    p.add_argument('--out-dir', default='./outputs/mb')
    main(p.parse_args())
