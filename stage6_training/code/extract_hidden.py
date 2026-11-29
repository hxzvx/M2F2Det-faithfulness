"""
Save M2F2-Det's internal state for the authors' detection question (no hint), for the hidden-state probe.
GPU, ~0.3 s per image. Run from the M2F2_Det folder (needs grounded_prompt.py there for the exact prompt).

For each image: one forward step on  <system> ###Human: <image> <deepfake> Determine the authenticity.
Is the image real or fake? ###Assistant: The image is   and the hidden state of the LAST position (the state
from which the model picks "real" or "fake") at layers 4, 8, ..., 32, plus p(fake) as a consistency check
against the saved runs. No weights change.
Output: one .npz per set: images, layers, H (n_images x n_layers x 4096, float16), p_fake.

Usage:  python -u extract_hidden.py --set DDVQA=utils/DDVQA_images/c40/test \
            --set TriDF=$DATA/TriDF_m2f2/images --out-dir outputs/hidden
"""
import os
import sys
import argparse

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, os.path.join(_ROOT, 'common'))   # shared code of the repository

import numpy as np

LAYERS = [4, 8, 12, 16, 20, 24, 28, 32]


def main(a):
    import torch
    from PIL import Image
    from tqdm import tqdm
    from llava.constants import IMAGE_TOKEN_INDEX, DEEPFAKE_TOKEN_INDEX
    from llava.model.builder import load_deepfake_model
    from llava.mm_utils import tokenizer_hybrid_token, get_model_name_from_path
    from grounded_prompt import QUESTION, ANSWER_PREFIX, first_prompt

    tokenizer, model, _, _ = load_deepfake_model(a.model_path, None, get_model_name_from_path(a.model_path),
                                                 False, False, device='cuda')
    model.eval()
    model = model.to('cuda')
    model.load_deepfake_encoder(model.config.deepfake_model_path, verbose=True)

    def tok_id(word):
        i = tokenizer.convert_tokens_to_ids('▁' + word)
        if i is None or i == tokenizer.unk_token_id:
            i = tokenizer(word, add_special_tokens=False).input_ids[-1]
        return i
    ID = {'real': tok_id('real'), 'fake': tok_id('fake')}
    prompt = first_prompt(QUESTION) + ANSWER_PREFIX
    ids = tokenizer_hybrid_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, DEEPFAKE_TOKEN_INDEX,
                                 return_tensors='pt').unsqueeze(0).to(model.device)
    os.makedirs(a.out_dir, exist_ok=True)
    for spec in a.set:
        name, d = spec.split('=', 1)
        out = os.path.join(a.out_dir, f'hidden_{name}.npz')
        if os.path.exists(out):
            print(f'{out} exists, skipped (delete it to redo)', flush=True)
            continue
        images = sorted(f for f in os.listdir(d) if f.lower().endswith(('.jpg', '.png')))
        H, P = [], []
        for fn in tqdm(images, desc=name):
            image = Image.open(os.path.join(d, fn)).convert('RGB')
            with torch.inference_mode():
                o = model.generate(ids, images=[image], image_sizes=[image.size], deepfake_inputs=[image],
                                   do_sample=False, num_beams=1, max_new_tokens=1, use_cache=True,
                                   return_dict_in_generate=True, output_scores=True, output_hidden_states=True)
            hs = o['hidden_states'][0]                          # tuple over layers (embeddings + 32 blocks)
            if hs is None or len(hs) < max(LAYERS) + 1:
                raise SystemExit('generate() returned no hidden states; this M2F2-Det build does not pass '
                                 'output_hidden_states through.')
            H.append(np.stack([hs[l][0, -1].float().cpu().numpy() for l in LAYERS]).astype(np.float16))
            lp = torch.log_softmax(o['scores'][0][0].float(), -1)
            P.append(float(torch.softmax(torch.stack([lp[ID['real']], lp[ID['fake']]]), 0)[1]))
        np.savez_compressed(out, images=np.array(images), layers=np.array(LAYERS), H=np.stack(H), p_fake=np.array(P))
        print(f'wrote {out}: {len(images)} images', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model-path', default='./checkpoints/llava-v1.5-7b-M2F2-Det')
    p.add_argument('--set', action='append', required=True, help='NAME=image_dir (repeatable)')
    p.add_argument('--out-dir', default='outputs/hidden')
    main(p.parse_args())
