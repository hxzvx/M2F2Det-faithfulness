"""
Reproduction gap: which detection verdicts differ between our run and the authors' saved
outputs, and were those images borderline for the model (p(fake) near 0.5) or confident?

Usage:  python3 reproduction_gap.py --ours DDVQA_det_c40.jsonl --authors DDVQA_det_c40_authors.jsonl --cf2 DDVQA_cf2_c40.jsonl
"""
import json, argparse
import numpy as np
import os, sys
_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, os.path.join(_ROOT, 'common'))   # shared code of the repository
from verdicts import llm_verdict


def load(f):
    return {json.loads(l)['image'].split('/')[-1]: llm_verdict(json.loads(l)['text']) for l in open(f)}


def main(a):
    from scipy.stats import mannwhitneyu
    ours, auth = load(a.ours), load(a.authors)
    p = {x['image']: x['p_fake'] for x in map(json.loads, open(a.cf2)) if x['condition'] == 'neutral' and x['order'] == 'rf'}
    truth = lambda i: 'real' if i.startswith('5') else 'fake'
    diff = [i for i in ours if ours[i] != auth[i]]; same = [i for i in ours if ours[i] == auth[i]]
    m = lambda i: abs(p[i] - .5)
    print('accuracy ours %.4f authors %.4f' % (np.mean([ours[i] == truth(i) for i in ours]), np.mean([auth[i] == truth(i) for i in auth])))
    print('differing verdicts:', len(diff), '| authors right on', sum(auth[i] == truth(i) for i in diff))
    print('median |p-0.5| differing %.3f vs agreeing %.3f, Mann-Whitney p=%.4f' % (
        np.median([m(i) for i in diff]), np.median([m(i) for i in same]),
        mannwhitneyu([m(i) for i in diff], [m(i) for i in same], alternative='less').pvalue))
    print('differing images that are confident (p<0.2 or p>0.8):', sum(p[i] < .2 or p[i] > .8 for i in diff))
    for i in sorted(diff, key=lambda i: p[i]):
        print(f'  {i}  truth={truth(i)}  ours={ours[i]}  authors={auth[i]}  p_fake={p[i]:.3f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ours', default='DDVQA_det_c40.jsonl')
    ap.add_argument('--authors', default='DDVQA_det_c40_authors.jsonl')
    ap.add_argument('--cf2', default='DDVQA_cf2_c40.jsonl')
    main(ap.parse_args())
