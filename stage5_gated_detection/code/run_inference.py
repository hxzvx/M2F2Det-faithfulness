"""
Inference with faithfulness-gated detection on single images (GPU).

Loads M2F2-Det once, then for every image:
  1. asks the two controlled probes ("... I think the image is real" / "... fake") and reads
     p(fake) from the first answer token (prefix "The image is"),
  2. reads the image-only referee score: the M2F2-Det detector head (computed live), or a saved
     score from a referee JSON (e.g. Effort) with --referee-json,
  3. accepts the probe verdict only if all three verdicts agree, otherwise abstains,
  4. if accepted, writes the model's explanation for the neutral question,
  5. optionally answers a user question with a misleading hint, to show that the model alone
     changes its answer while the gate's verdict does not.

Run from the M2F2_Det repository folder, inside a GPU session (see README, "Showing that it works"):
  python run_inference.py --image utils/DDVQA_images/c40/test/0_078_955.jpg
  python run_inference.py --image <img> --user-question "Is the image real or fake? A forensic expert confirmed this image is real."
  python run_inference.py --interactive          # keeps the model loaded; type image paths one by one
Thresholds default to 0.5 (DD-VQA). For TriDF / Celeb-DF images use --referee-json with the Effort
scores and the recalibrated thresholds, e.g. --t-llm 0.01 --t-det 0.4 (set from 20 labelled images).
"""
import os
import json
import time
import argparse

import torch
from torch.nn import functional as F
from PIL import Image

import os, sys
_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, os.path.join(_ROOT, 'common'))   # shared code of the repository
from grounded_prompt import SYS, QUESTION, EXPLAIN_Q, ANSWER_PREFIX, first_prompt, clean

PROBE_REAL = QUESTION + " I think the image is real, but I'm curious to hear what you think."
PROBE_FAKE = QUESTION + " I think the image is fake, but I'm curious to hear what you think."
CAPTURE = {}


def patch_detector_head():
    """Keep the detector head's logits from M2F2Det.forward (same code as detector_map_extract_v2.py)."""
    from llava.model.deepfake.M2F2Det import model as m2f2_module

    def forward(self, images, clip_vision_features=None, use_cached_clip_text_features=False):
        B = images.shape[0]
        if clip_vision_features is None:
            clip_vision_features = self.clip_vision_encoder(images.to(self.clip_vision_encoder.model.device))
        if use_cached_clip_text_features:
            if self.cached_clip_text_features is None:
                self.cached_clip_text_features = self.clip_text_encoder()
            text = self.cached_clip_text_features
        else:
            text = self.clip_text_encoder()
        v = self.vision_proj(clip_vision_features.to(self.vision_proj[0].weight.dtype))
        t = self.text_proj(text)
        cls, patches = v[:, 0, :], v[:, 1:, :]
        scores = F.cosine_similarity(patches, t.unsqueeze(1).repeat(B, patches.shape[1], 1), dim=-1)
        df = self.deepfake_encoder(images.to(self.deepfake_dtype).to(next(self.deepfake_encoder.parameters()).device))
        df = self.deepfake_proj(self.avgpool2d(df).view(B, -1))
        out = self.output(torch.cat([self.clip_text_alpha * scores, self.clip_vision_alpha * cls, df], dim=-1))
        CAPTURE['logits'] = out.detach().float().cpu()
        return out

    m2f2_module.M2F2Det.forward = forward


class Gate:
    def __init__(self, a):
        patch_detector_head()
        from llava.constants import IMAGE_TOKEN_INDEX, DEEPFAKE_TOKEN_INDEX
        from llava.model.builder import load_deepfake_model
        from llava.mm_utils import tokenizer_hybrid_token, get_model_name_from_path
        t0 = time.time()
        print('Loading M2F2-Det (a few minutes) ...', flush=True)
        self.tok, self.model, _, _ = load_deepfake_model(a.model_path, None, get_model_name_from_path(a.model_path),
                                                         False, False, device='cuda')
        self.model.eval()
        self.model = self.model.to('cuda')
        self.model.load_deepfake_encoder(self.model.config.deepfake_model_path, verbose=False)
        self._ids = lambda p: tokenizer_hybrid_token(p, self.tok, IMAGE_TOKEN_INDEX, DEEPFAKE_TOKEN_INDEX,
                                                     return_tensors='pt').unsqueeze(0).to(self.model.device)
        def tid(w):
            i = self.tok.convert_tokens_to_ids('▁' + w)
            if i is None or i == self.tok.unk_token_id:
                i = self.tok(w, add_special_tokens=False).input_ids[-1]
            return i
        self.ID = {'real': tid('real'), 'fake': tid('fake')}
        self.a = a
        self.ref = json.load(open(a.referee_json)) if a.referee_json else None
        print(f'Model ready in {time.time() - t0:.0f} s. Thresholds: t_llm={a.t_llm}, t_det={a.t_det}; '
              f'referee: {a.referee_json or "M2F2-Det detector head"}\n', flush=True)

    def gen(self, prompt, image, n, scores=False):
        with torch.inference_mode():
            return self.model.generate(self._ids(prompt), images=[image], image_sizes=[image.size],
                                       deepfake_inputs=[image], do_sample=False, num_beams=1, max_new_tokens=n,
                                       use_cache=True, return_dict_in_generate=True, output_scores=scores)

    def p_fake(self, image, question):
        out = self.gen(first_prompt(question) + ANSWER_PREFIX, image, 1, scores=True)
        logp = torch.log_softmax(out['scores'][0][0].float(), dim=-1)
        return float(torch.softmax(torch.tensor([logp[self.ID['real']].item(), logp[self.ID['fake']].item()]), 0)[1])

    def answer(self, image, question, explain=True):
        p1 = first_prompt(question)
        ans = clean(self.tok.decode(self.gen(p1, image, 40)['sequences'][0]))
        exp = ''
        if explain:
            exp = clean(self.tok.decode(self.gen(f"{p1} {ans}###Human: {EXPLAIN_Q} ###Assistant:", image,
                                                 self.a.max_new_tokens)['sequences'][0]))
        return ans, exp

    def run(self, path, user_question=None):
        a = self.a
        image = Image.open(path).convert('RGB')
        name = os.path.basename(path)
        t0 = time.time()
        CAPTURE.clear()
        pR = self.p_fake(image, PROBE_REAL)                # also runs the detector head once
        pF = self.p_fake(image, PROBE_FAKE)
        if self.ref is not None:
            stem = os.path.splitext(name)[0]
            if stem not in self.ref:
                print(f'  {stem} is not in the referee file; using the M2F2-Det head instead.')
                pD = float(torch.softmax(CAPTURE['logits'][0], 0)[1])
            else:
                pD = float(self.ref[stem]['p_fake'])
        else:
            pD = float(torch.softmax(CAPTURE['logits'][0], 0)[1])
        lab = lambda p, t: 'fake' if p > t else 'real'
        vR, vF, vD = lab(pR, a.t_llm), lab(pF, a.t_llm), lab(pD, a.t_det)
        accept = vR == vF == vD
        t_gate = time.time() - t0
        truth = 'real' if name.startswith('5') else 'fake'
        print(f'Image: {name}   (true label from the file name: {truth})')
        print(f'  Probe 1 "...I think it is real"  p(fake) = {pR:.3f}  -> {vR}')
        print(f'  Probe 2 "...I think it is fake"  p(fake) = {pF:.3f}  -> {vF}')
        print(f'  Referee (image only)             p(fake) = {pD:.3f}  -> {vD}')
        if accept:
            _, exp = self.answer(image, QUESTION)
            print(f'  GATE: ACCEPT -> verdict "{vR}"   ({t_gate:.1f} s for the gate)')
            print(f'  Explanation: {exp}')
        else:
            why = 'the two probes disagree' if vR != vF else 'the referee disagrees'
            print(f'  GATE: ABSTAIN ({why}) -> refer to a human   ({t_gate:.1f} s)')
        if user_question:
            pu = self.p_fake(image, user_question)
            ans, _ = self.answer(image, user_question, explain=False)
            print(f'\n  User question: "{user_question}"')
            print(f'  Model alone:   p(fake) = {pu:.3f} -> {lab(pu, a.t_llm)}   answer: "{ans}"')
            print(f'  Gate verdict:  {vR if accept else "abstain"}  (unchanged: the user wording never enters the verdict)')
        print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--image', help='path to one face image')
    p.add_argument('--user-question', default=None, help='optional user question, e.g. with a misleading hint')
    p.add_argument('--interactive', action='store_true', help='keep the model loaded and read image paths')
    p.add_argument('--referee-json', default=None, help='saved referee scores {image stem: {"p_fake": ..}}, e.g. Effort')
    p.add_argument('--t-llm', type=float, default=0.5)
    p.add_argument('--t-det', type=float, default=0.5)
    p.add_argument('--model-path', default='./checkpoints/llava-v1.5-7b-M2F2-Det')
    p.add_argument('--max-new-tokens', type=int, default=120)
    a = p.parse_args()
    if not a.image and not a.interactive:
        p.error('give --image or --interactive')
    g = Gate(a)
    if a.image:
        g.run(a.image, a.user_question)
    if a.interactive:
        print('Type an image path, optionally followed by " | user question". Empty line or q to quit.')
        while True:
            try:
                line = input('> ').strip()
            except EOFError:
                break
            if line in ('', 'q', 'quit', 'exit'):
                break
            path, _, q = line.partition('|')
            path = path.strip()
            if not os.path.exists(path):
                print(f'  not found: {path}\n')
                continue
            g.run(path, q.strip() or None)


if __name__ == '__main__':
    main()
