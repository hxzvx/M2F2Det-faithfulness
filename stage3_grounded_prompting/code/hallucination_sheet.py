"""
Hand labels for the grounded-prompt hallucination check (replaces the keyword counts in Table IX).
CPU only, seconds. Same procedure as hallucination_check.py: two team members label every claim
separately; they settle disagreements together.

Claims: explanations (no hint) of fakes that the model calls fake, under three prompts:
original, grounded and other_regions. One row per claim of bangs or facial hair (beard, moustache).

The sheets are BLIND: rows are shuffled with a fixed seed and the prompt name is hidden, so a reader
cannot tell which prompt wrote the claim. The mapping is kept in a separate key file.

Step 1 (export):
  python3 hallucination_sheet.py export --run <M2F2_Det>/outputs/DDVQA/DDVQA_grounded_c40.jsonl \
      --out ../results/hallucination_grounded
  Writes sheet_reader1.csv, sheet_reader2.csv (identical, blind) and key.csv (do not open while labelling).

Step 2 (label): open each image from the DD-VQA c40 test folder and fill 'label' with
  yes    = the feature is visible in the image (the claim could be right)
  no     = the feature is not there (hallucinated)
  unsure = cannot tell (low quality, hidden by hair, etc.)

Step 3 (score):
  python3 hallucination_sheet.py score --dir ../results/hallucination_grounded [--final final.csv]
  The optional final.csv has columns claim_id,final_label for the claims you settled together.
  Prints per prompt: claims, % not visible with a Wilson interval, the difference from 'original'
  with a bootstrap interval over images, and agreement between the readers (raw and Cohen's kappa).
"""
import os
import re
import csv
import json
import random
import argparse

import numpy as np

import os, sys
_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, os.path.join(_ROOT, 'common'))   # shared code of the repository
sys.path.insert(0, os.path.join(_ROOT, 'stage2_faithfulness_tests', 'code'))   # shared code of the repository
from verdicts import llm_verdict
from hallucination_check import wilson, kappa

CONDS = ['original', 'grounded', 'other_regions']
FEATS = {'bangs': r'\bbangs\b', 'facial_hair': r'\b(beard|mustache|moustache|facial hair)\b'}


def sentence_with(pat, text):
    for s in re.split(r'(?<=[.!?])\s+', text):
        if re.search(pat, s, re.I):
            return s.strip()
    return ''


def export(a):
    claims = []
    for l in open(a.run):
        x = json.loads(l)
        if x['condition'] not in CONDS or x['hint'] != 'none':
            continue
        if x['truth'] != 'fake' or llm_verdict(x['answer']) != 'fake':
            continue
        exp = x.get('explanation', '')
        for feat, pat in FEATS.items():
            if re.search(pat, exp, re.I):
                claims.append({'condition': x['condition'], 'image': x['image'], 'feature': feat,
                               'claim': sentence_with(pat, exp)})
    random.Random(0).shuffle(claims)
    for k, c in enumerate(claims, 1):
        c['claim_id'] = f'C{k:03d}'
    os.makedirs(a.out, exist_ok=True)
    for r in ('reader1', 'reader2'):
        with open(os.path.join(a.out, f'sheet_{r}.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['claim_id', 'image', 'feature', 'claim', 'label', 'note'])
            w.writeheader()
            for c in claims:
                w.writerow({'claim_id': c['claim_id'], 'image': c['image'], 'feature': c['feature'],
                            'claim': c['claim'], 'label': '', 'note': ''})
    with open(os.path.join(a.out, 'key.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['claim_id', 'condition', 'image', 'feature'])
        w.writeheader()
        w.writerows({k: c[k] for k in ['claim_id', 'condition', 'image', 'feature']} for c in claims)
    for c in CONDS:
        print(f"{c}: {sum(x['condition'] == c for x in claims)} claims")
    print(f'{len(claims)} claims -> {a.out}/sheet_reader1.csv, sheet_reader2.csv (blind), key.csv')


def score(a):
    rd = lambda n: {r['claim_id']: r for r in csv.DictReader(open(os.path.join(a.dir, n)))}
    key, r1, r2 = rd('key.csv'), rd('sheet_reader1.csv'), rd('sheet_reader2.csv')
    fin = {}
    if a.final:
        fin = {r['claim_id']: r['final_label'].strip().lower() for r in csv.DictReader(open(a.final))}
    lab, pairs, unresolved = {}, [], []
    for cid in key:
        x, y = r1[cid]['label'].strip().lower(), r2[cid]['label'].strip().lower()
        if x and y:
            pairs.append((x, y))
        l = fin.get(cid) or (x if x and x == y else '')
        if l:
            lab[cid] = l
        elif x and y:
            unresolved.append(cid)
    res = {'agreement': {'pairs': len(pairs),
                         'raw_pct': round(100 * sum(p == q for p, q in pairs) / len(pairs), 1) if pairs else None,
                         'kappa': kappa(pairs) if pairs else None},
           'unresolved_disagreements': unresolved, 'per_prompt': {}}
    per_img = {}
    for c in CONDS:
        ids = [i for i in key if key[i]['condition'] == c and i in lab]
        n, no = len(ids), sum(lab[i] == 'no' for i in ids)
        res['per_prompt'][c] = {'claims_labelled': n, 'not_visible': no,
                                'not_visible_pct': round(100 * no / n, 1) if n else None, 'wilson_ci95': wilson(no, n)}
        d = {}
        for i in ids:
            d.setdefault(key[i]['image'], []).append(lab[i] == 'no')
        per_img[c] = d
    rng = np.random.default_rng(0)
    imgs = sorted(set().union(*[set(per_img[c]) for c in CONDS]))
    for c in CONDS[1:]:
        diffs = []
        for _ in range(5000):
            s = [imgs[j] for j in rng.integers(0, len(imgs), len(imgs))]
            rate = lambda cc: (lambda v: 100 * np.mean(v) if v else np.nan)([z for im in s for z in per_img[cc].get(im, [])])
            diffs.append(rate(c) - rate('original'))
        diffs = np.array(diffs)
        diffs = diffs[~np.isnan(diffs)]
        b, o = res['per_prompt'][c]['not_visible_pct'], res['per_prompt']['original']['not_visible_pct']
        res['per_prompt'][c]['diff_vs_original'] = round(b - o, 1) if b is not None and o is not None else None
        res['per_prompt'][c]['diff_ci95'] = [round(float(np.percentile(diffs, 2.5)), 1),
                                             round(float(np.percentile(diffs, 97.5)), 1)] if len(diffs) else None
    print(json.dumps(res, indent=2))
    json.dump(res, open(os.path.join(a.dir, 'hallucination_grounded_results.json'), 'w'), indent=2)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('export')
    e.add_argument('--run', required=True)
    e.add_argument('--out', default='../results/hallucination_grounded')
    s = sub.add_parser('score')
    s.add_argument('--dir', default='../results/hallucination_grounded')
    s.add_argument('--final', default=None)
    a = p.parse_args()
    export(a) if a.cmd == 'export' else score(a)
