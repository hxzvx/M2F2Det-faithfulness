"""
Data-leakage check for DD-VQA: do the test images come from source videos that are also in the training data?
CPU, seconds.

FaceForensics++ names encode the source videos: a real frame 5_035 comes from video 035; a fake 0_138_142
uses target video 138 and source video 142. The script pulls every such name out of the training file(s)
and the test folder, and reports
  - test videos that also appear in training (any role), and
  - test fakes whose exact pair (method + target + source) also appears in training.
Zero overlap = no video-level leakage. Some overlap = the high DD-VQA accuracy may be partly inflated.

Usage:
  python leakage_check.py --train <training json/jsonl file(s)> --test-dir <DD-VQA c40 test image folder>
Find the training file with:  find /shared/g00111314/projects/M2F2_Det -iname "*train*" -name "*.json*"
"""
import os
import re
import glob
import argparse

PAT = re.compile(r'(?<![\d_])([0-6])_(\d{3})(?:_(\d{3}))?(?![\d])')


def parse(text):
    vids, pairs = set(), set()
    for m, a, b in PAT.findall(text):
        vids.add(a)
        if b:
            vids.add(b)
            pairs.add((m, a, b))
        elif m == '5':
            pairs.add(('5', a, ''))
    return vids, pairs


def main(a):
    tr_v, tr_p = set(), set()
    for f in a.train:
        v, p = parse(open(f, errors='ignore').read())
        tr_v |= v; tr_p |= p
        print(f'{f}: {len(v)} videos, {len(p)} image names')
    names = [os.path.basename(f) for f in glob.glob(os.path.join(a.test_dir, '*.*g'))]
    te_v, te_p = parse(' '.join(names))
    print(f'test folder: {len(names)} images, {len(te_v)} videos')
    shared_v = sorted(te_v & tr_v)
    shared_p = sorted(te_p & tr_p)
    print(f'\ntest videos also in training: {len(shared_v)} of {len(te_v)}')
    if shared_v:
        print('  e.g.', shared_v[:20])
    print(f'test image names (method+videos) also in training: {len(shared_p)} of {len(te_p)}')
    if shared_p:
        print('  e.g.', ['_'.join(x for x in p if x) for p in shared_p[:20]])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--train', nargs='+', required=True)
    p.add_argument('--test-dir', required=True)
    main(p.parse_args())
