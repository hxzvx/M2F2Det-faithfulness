"""
Check that an output file is complete and has no duplicates (for example after a job was
resubmitted, or after the authors' scripts appended to an old file). Exits with status 1 on any
problem, so a job script stops when the output is wrong.

  --det  detection answers:   exactly 144 distinct test images, one record each, every record has text
  --exp  explanation answers: exactly 1,070 records over 144 images, every record has text
         (DD-VQA asks some images the same question twice, so repeated (image, question) pairs are normal)
  --raw  region-test scores:  every one of the 144 images has its clean row and, for each removal
         method (lama, blur, mean), the four parts and the whole face; no (image, method, target) twice

Usage:  python check_outputs.py --det outputs/DDVQA/DDVQA_det_c40.jsonl
        python check_outputs.py --exp outputs/DDVQA/DDVQA_exp_c40.jsonl
        python check_outputs.py --raw outputs/causal/causal_raw.jsonl
"""
import os
import sys
import json
import argparse
from collections import Counter

N_IMAGES, N_EXP = 144, 1070
OPS, PARTS = ('lama', 'blur', 'mean'), ('eyes', 'eyebrows', 'nose', 'mouth', 'face')


def lines(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main(a):
    problems = []
    if not (a.det or a.exp or a.raw):
        problems.append('no file given')
    if a.det:
        r = lines(a.det)
        c = Counter(os.path.basename(x['image']) for x in r)
        dup = sorted(k for k, v in c.items() if v > 1)
        empty = sum(1 for x in r if not str(x.get('text', '')).strip())
        print(f'detection: {len(r)} records, {len(c)} distinct images, {len(dup)} duplicated, {empty} empty')
        if len(c) != N_IMAGES:
            problems.append(f'detection: expected {N_IMAGES} images, found {len(c)}')
        if dup:
            problems.append(f'detection: duplicated images, e.g. {dup[:3]}')
        if empty:
            problems.append(f'detection: {empty} records without text')
    if a.exp:
        r = lines(a.exp)
        imgs = {os.path.basename(x['image']) for x in r}
        empty = sum(1 for x in r if not str(x.get('text', '')).strip())
        print(f'explanation: {len(r)} records over {len(imgs)} images, {empty} empty')
        if len(r) != N_EXP:
            problems.append(f'explanation: expected {N_EXP} records, found {len(r)}')
        if len(imgs) != N_IMAGES:
            problems.append(f'explanation: expected {N_IMAGES} images, found {len(imgs)}')
        if empty:
            problems.append(f'explanation: {empty} records without text')
    if a.raw:
        r = lines(a.raw)
        c = Counter((x['image'], x['op'], x['target']) for x in r)
        dup = [k for k, v in c.items() if v > 1]
        imgs = {x['image'] for x in r}
        missing = [(i, op, t) for i in imgs for (op, t) in [('none', 'clean')] + [(o, p) for o in OPS for p in PARTS]
                   if (i, op, t) not in c]
        print(f'region test: {len(r)} rows, {len(imgs)} images, {len(dup)} duplicated keys, '
              f'{len(missing)} required rows missing')
        if len(imgs) != N_IMAGES:
            problems.append(f'region test: expected {N_IMAGES} images, found {len(imgs)}')
        if dup:
            problems.append(f'region test: duplicated rows, e.g. {dup[:3]}')
        if missing:
            problems.append(f'region test: missing rows, e.g. {missing[:3]}')
    if problems:
        print('PROBLEM:\n  ' + '\n  '.join(problems))
        sys.exit(1)
    print('OK')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--det'); p.add_argument('--exp'); p.add_argument('--raw')
    main(p.parse_args())
