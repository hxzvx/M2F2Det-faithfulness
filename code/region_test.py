"""
Region-removal test. Does removing the face part an explanation blames change M2F2-Det's
decision more than removing a same-shaped, non-blamed patch of the same face?

Method and sources
  * Remove-what-the-explanation-says-matters, measure the probability change: deletion metric,
    RISE (Petsiuk et al., BMVC 2018).
  * How to remove a region (three operators, conclusions trusted only if they agree;
    removal choice matters: Covert, Lundberg & Lee, JMLR 2021):
      lama  - generative inpainting with LaMa (big-lama), main operator. Generative fill keeps the
              image closer to natural images (Agarwal & Nguyen, ACCV 2020; Chang et al., ICLR 2019).
      blur  - Gaussian blur, sigma = 10 px at 224 px (Fong & Vedaldi, ICCV 2017).
      mean  - constant fill with the mean face colour (Fong & Vedaldi 2017; ROAR, Hooker et al. 2019).
    All three are composited with the same feathered mask so edges look alike.
  * Face-part masks: convex hulls of facial landmarks, dilated and softened (Tolosana et al. 2020;
    Schwarcz & Chellappa 2021). Landmarks = MediaPipe 468 points from landmarks_grounding.py (regions.npz).
  * Control: the SAME mask shape moved to another spot on the same face, not touching any part
    (3 positions). Any effect of the edit itself (out-of-distribution, ROAR) hits both.
  * Positive control: the whole face removed.

Measured for every edited image
  p_llm   - LLM probability of "fake" vs "real" after "The image is", authors' detection question
  p_det   - detector probability of fake (M2F2Det head)
  checks that the region was really removed:
    pix_corr_in    - correlation of original vs edited pixels inside the mask (low = content replaced)
    hf_ratio_in    - high-frequency energy inside the mask after/before (low = fine detail gone)
    pix_change_out - mean change outside the mask (should be ~0)
    feat_sim_in / feat_sim_out - cosine similarity of the model's own CLIP patch features (24x24)
                     before vs after, inside vs outside the region: does the MODEL see the change,
                     and only there?
Also, once per clean image: the model's own explanation without a label (which parts it blames).

Outputs (outputs/causal/): causal_raw.jsonl, causal_expl.jsonl, examples/*.png
Run from the repo root on a GPU node:  python region_test.py
"""
import os
import re
import json
import zlib
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PARTS = ['eyes', 'eyebrows', 'nose', 'mouth']
REGIONS = {
    'eyes': [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
             263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
    'eyebrows': [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
    'nose': [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 97, 326, 327, 64, 294, 48, 278, 115, 344, 129, 358, 220, 440],
    'mouth': [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185],
}
SPLIT = {'eyes': 16, 'eyebrows': 10}
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
             148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
OPS = ['lama', 'blur', 'mean']
SYS = ("Assistant: A chat between a curious human and an artificial intelligence assistant. "
       "The assistant gives helpful, detailed, and polite answers to the human's questions.")
DET_PROMPT = f"{SYS}###Human: <image>\n <deepfake>\n Determine the authenticity. Is the image real or fake? ###Assistant:"


# ----------------------------------------------------------------------------- masks
def _hull(pts):
    pts = sorted(map(tuple, pts))
    def cross(o, a, b): return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


def part_masks(lm, size, dilate=3):
    """Binary pixel masks for each part + the face oval (same recipe as landmarks_grounding.py)."""
    from scipy.ndimage import binary_dilation
    out = {}
    for name, idx in REGIONS.items():
        m = Image.new('L', size, 0); d = ImageDraw.Draw(m)
        groups = [idx[:SPLIT[name]], idx[SPLIT[name]:]] if name in SPLIT else [idx]
        for g in groups:
            d.polygon([tuple(p) for p in _hull(lm[g])], fill=255)
        out[name] = binary_dilation(np.array(m) > 0, iterations=dilate)
    f = Image.new('L', size, 0)
    ImageDraw.Draw(f).polygon([tuple(p) for p in lm[FACE_OVAL]], fill=255)
    out['face'] = np.array(f) > 0
    return out


def shifted_controls(mask, face, forbidden, n=3, seed=0, tries=400, max_overlap=0.10, min_inside=0.90):
    """Same mask shape moved to other places on the face, not touching any part."""
    rng = np.random.default_rng(seed)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return []
    H, W = mask.shape
    area = len(ys)
    out = []
    for _ in range(tries):
        dy, dx = rng.integers(-H // 2, H // 2), rng.integers(-W // 2, W // 2)
        yy, xx = ys + dy, xs + dx
        ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        if not ok.all():
            continue
        m = np.zeros_like(mask); m[yy, xx] = True
        if (m & face).sum() / area < min_inside or (m & forbidden).sum() / area > max_overlap:
            continue
        if any((m & c).sum() / area > 0.5 for c in out):      # keep the 3 controls apart
            continue
        out.append(m)
        if len(out) == n:
            break
    return out


def feather(mask, sigma=2.0):
    m = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma))
    return np.asarray(m, np.float32)[..., None] / 255.0


# ----------------------------------------------------------------------------- edits
class Remover:
    def __init__(self, lama_path=None, device='cpu'):
        self.lama = None
        self.device = device
        if lama_path:
            import torch
            self.torch = torch
            self.lama = torch.jit.load(lama_path, map_location=device).eval()

    def fill(self, img, mask, face, op):
        """Returns the filled image (before compositing)."""
        a = np.asarray(img, np.float32)
        if op == 'blur':
            return np.asarray(img.filter(ImageFilter.GaussianBlur(10)), np.float32)   # PIL radius = sigma
        if op == 'mean':
            keep = face & ~mask
            mu = a[keep].mean(0) if keep.any() else a.reshape(-1, 3).mean(0)
            return np.broadcast_to(mu, a.shape).astype(np.float32)
        if op == 'lama':
            t = self.torch
            x = t.from_numpy(a / 255.0).permute(2, 0, 1)[None].float().to(self.device)
            m = t.from_numpy(mask.astype(np.float32))[None, None].to(self.device)
            H, W = a.shape[:2]
            ph, pw = (8 - H % 8) % 8, (8 - W % 8) % 8
            if ph or pw:
                x = t.nn.functional.pad(x, (0, pw, 0, ph), mode='reflect')
                m = t.nn.functional.pad(m, (0, pw, 0, ph), mode='reflect')
            with t.no_grad():
                y = self.lama(x, m)[0, :, :H, :W].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0
            return y.astype(np.float32)
        raise ValueError(op)

    def apply(self, img, mask, face, op):
        a = np.asarray(img, np.float32)
        w = feather(mask)
        y = w * self.fill(img, mask, face, op) + (1 - w) * a
        return Image.fromarray(np.clip(y, 0, 255).astype(np.uint8))


def image_checks(orig, edit, mask):
    from scipy.ndimage import laplace
    a = np.asarray(orig, np.float32).mean(-1); b = np.asarray(edit, np.float32).mean(-1)
    inside = mask.astype(bool)
    core = inside.copy()
    if inside.sum() > 50:                      # avoid the feathered border when measuring "inside"
        from scipy.ndimage import binary_erosion
        e = binary_erosion(inside, iterations=3)
        core = e if e.sum() > 20 else inside
    out_ = ~inside
    va, vb = a[core], b[core]
    corr = float(np.corrcoef(va, vb)[0, 1]) if va.std() > 1e-6 and vb.std() > 1e-6 else 0.0
    la, lb = laplace(a), laplace(b)
    hf = float((lb[core] ** 2).mean() / ((la[core] ** 2).mean() + 1e-6))
    from scipy.ndimage import binary_dilation
    far = out_ & ~binary_dilation(inside, iterations=8)
    return {'pix_corr_in': round(corr, 4), 'hf_ratio_in': round(hf, 4),
            'pix_change_out': round(float(np.abs(a[far] - b[far]).mean()) if far.any() else 0.0, 4)}


def grid24(mask):
    return np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize((24, 24), Image.BOX), np.float32) / 255.0


def annotated_parts(questions_path):
    ann = {}
    for line in open(questions_path):
        d = json.loads(line); k = list(d)[0]
        img = '_'.join(k.split('_')[:-1]) + '.jpg'
        m = re.search(r'This image is fake\. Describe the authenticity of the image based on (.*?)\.', d[k]['question'])
        if m:
            ann.setdefault(img, set()).update(r.strip() for r in m.group(1).split(',') if r.strip() in PARTS + ['skin'])
    return {k: sorted(v) for k, v in ann.items()}


# ----------------------------------------------------------------------------- model
CAP = {}


def patch_detector():
    import torch
    from torch.nn import functional as F
    from llava.model.deepfake.M2F2Det import model as m2f2_module

    def fwd(self, images, clip_vision_features=None, use_cached_clip_text_features=False):
        B = images.shape[0]
        if clip_vision_features is None:
            clip_vision_features = self.clip_vision_encoder(images.to(self.clip_vision_encoder.model.device))
        if use_cached_clip_text_features:
            if self.cached_clip_text_features is None:
                self.cached_clip_text_features = t = self.clip_text_encoder()
            else:
                t = self.cached_clip_text_features
        else:
            t = self.clip_text_encoder()
        v = self.vision_proj(clip_vision_features.to(self.vision_proj[0].weight.dtype))
        t = self.text_proj(t)
        cls, patches = v[:, 0, :], v[:, 1:, :]
        CAP['patches'] = patches.detach().float().cpu()
        s = F.cosine_similarity(patches, t.unsqueeze(1).repeat(B, patches.shape[1], 1), dim=-1)
        dfeat = self.deepfake_encoder(images.to(self.deepfake_dtype).to(next(self.deepfake_encoder.parameters()).device))
        dfeat = self.deepfake_proj(self.avgpool2d(dfeat).view(B, -1))
        out = self.output(torch.cat([self.clip_text_alpha * s, self.clip_vision_alpha * cls, dfeat], dim=-1))
        CAP['logits'] = out.detach().float().cpu()
        return out
    m2f2_module.M2F2Det.forward = fwd


def main(a):
    import torch
    from tqdm import tqdm
    patch_detector()
    from llava.constants import IMAGE_TOKEN_INDEX, DEEPFAKE_TOKEN_INDEX
    from llava.model.builder import load_deepfake_model
    from llava.mm_utils import tokenizer_hybrid_token, get_model_name_from_path

    tokenizer, model, _, _ = load_deepfake_model(a.model_path, None, get_model_name_from_path(a.model_path),
                                                 False, False, device='cuda')
    model.eval(); model = model.to('cuda')
    model.load_deepfake_encoder(model.config.deepfake_model_path, verbose=True)
    rem = Remover(a.lama, device='cuda')

    def tid(w):
        i = tokenizer.convert_tokens_to_ids('▁' + w)
        return i if i not in (None, tokenizer.unk_token_id) else tokenizer(w, add_special_tokens=False).input_ids[-1]
    ID = {'real': tid('real'), 'fake': tid('fake')}
    print('token ids:', ID, flush=True)

    ids_prob = tokenizer_hybrid_token(DET_PROMPT + ' The image is', tokenizer, IMAGE_TOKEN_INDEX, DEEPFAKE_TOKEN_INDEX,
                                      return_tensors='pt').unsqueeze(0).to(model.device)

    def score(img):
        CAP.clear()
        with torch.inference_mode():
            out = model.generate(ids_prob, images=[img], image_sizes=[img.size], deepfake_inputs=[img], do_sample=False,
                                 num_beams=1, max_new_tokens=1, use_cache=True, return_dict_in_generate=True,
                                 output_scores=True)
        lp = torch.log_softmax(out['scores'][0][0].float(), -1)
        lr, lf = lp[ID['real']].item(), lp[ID['fake']].item()
        return {'p_llm': float(1 / (1 + np.exp(lr - lf))), 'mass': float(np.exp(lr) + np.exp(lf)),
                'p_det': float(torch.softmax(CAP['logits'][0], -1)[1]), 'patches': CAP['patches'][0]}

    def text(prompt, img, n):
        ids = tokenizer_hybrid_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, DEEPFAKE_TOKEN_INDEX,
                                     return_tensors='pt').unsqueeze(0).to(model.device)
        with torch.inference_mode():
            o = model.generate(ids, images=[img], image_sizes=[img.size], deepfake_inputs=[img], do_sample=False,
                               num_beams=1, max_new_tokens=n, use_cache=True, return_dict_in_generate=True)
        return tokenizer.decode(o['sequences'][0]).replace('<s>', '').replace('</s>', '').replace('###', '').strip()

    R = np.load(a.regions, allow_pickle=True)
    lms = {str(n): R['landmarks'][i] for i, n in enumerate(R['images'])}
    ann = annotated_parts(a.questions)
    os.makedirs(os.path.join(a.out, 'examples'), exist_ok=True)
    raw_p, exp_p = os.path.join(a.out, 'causal_raw.jsonl'), os.path.join(a.out, 'causal_expl.jsonl')
    done = set()
    if os.path.exists(exp_p):
        done = {json.loads(l)['image'] for l in open(exp_p)}
    images = [f for f in sorted(os.listdir(a.image_dir)) if f.endswith('.jpg') and f in lms]
    if a.limit:
        images = images[:a.limit]
    print(f'images: {len(images)} | done: {len(done)}', flush=True)

    for k, fn in enumerate(tqdm([f for f in images if f not in done])):
        img = Image.open(os.path.join(a.image_dir, fn)).convert('RGB')
        M = part_masks(lms[fn], img.size)
        forbidden = np.zeros_like(M['face'])
        for p in PARTS: forbidden |= M[p]
        targets = {p: M[p] for p in PARTS}
        for p in PARTS:
            for j, c in enumerate(shifted_controls(M[p], M['face'], forbidden, seed=zlib.crc32(f'{fn}/{p}'.encode()))):
                targets[f'ctrl_{p}_{j}'] = c
        targets['face'] = M['face']

        base = score(img)
        rows = [{'image': fn, 'op': 'none', 'target': 'clean', 'p_llm': base['p_llm'], 'p_det': base['p_det'],
                 'mass': base['mass']}]
        for op in OPS:
            for name, m in targets.items():
                e = rem.apply(img, m, M['face'], op)
                s = score(e)
                g = grid24(m).reshape(-1)
                sim = torch.nn.functional.cosine_similarity(base['patches'], s['patches'], dim=-1).numpy()
                inn, out_ = g > 0.5, g < 0.05
                rows.append({'image': fn, 'op': op, 'target': name, 'area_px': int(m.sum()),
                             'p_llm': s['p_llm'], 'p_det': s['p_det'], 'mass': s['mass'],
                             'feat_sim_in': float(sim[inn].mean()) if inn.any() else None,
                             'feat_sim_out': float(sim[out_].mean()) if out_.any() else None,
                             **image_checks(img, e, m)})
                if k < a.n_examples and (name in PARTS or name == 'ctrl_nose_0' or name == 'face'):
                    e.save(os.path.join(a.out, 'examples', f"{fn[:-4]}__{op}__{name}.png"))
        if k < a.n_examples:
            img.save(os.path.join(a.out, 'examples', f"{fn[:-4]}__orig.png"))

        ans = text(DET_PROMPT, img, 40)
        expl = text(f"{DET_PROMPT} {ans}###Human: Describe the authenticity of the image. ###Assistant:", img, 200)
        with open(raw_p, 'a') as f:
            for r in rows: f.write(json.dumps(r) + '\n')
        with open(exp_p, 'a') as f:
            f.write(json.dumps({'image': fn, 'truth': 'real' if fn.startswith('5') else 'fake', 'answer': ans,
                                'explanation': expl, 'annotated_parts': ann.get(fn, [])}) + '\n')
    print('Done.', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model-path', default='./checkpoints/llava-v1.5-7b-M2F2-Det')
    p.add_argument('--image-dir', default='./utils/DDVQA_images/c40/test')
    p.add_argument('--questions', default='./utils/DDVQA_eval/c40/test.jsonl')
    p.add_argument('--regions', default='./outputs/causal/regions.npz')
    p.add_argument('--lama', default='./utils/weights/big-lama.pt')
    p.add_argument('--out', default='./outputs/causal')
    p.add_argument('--n-examples', type=int, default=4)
    p.add_argument('--limit', type=int, default=0, help='only the first N images (quick test)')
    main(p.parse_args())
