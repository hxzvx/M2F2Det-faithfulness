"""
Grounding test, raw and corrected for region bias. Runs on a laptop in a second.

Input: per_image_region_evidence.json, written by landmarks_grounding.py. For every image it has
the mean forgery evidence E = -M_b (smoothed, z-scored inside the face) in each of five regions,
and, for fakes, the list of regions the DD-VQA question marks as forged.

Some regions get more evidence even on real faces (e.g. eyebrows). The corrected version
standardises each region against real faces: (E_region - mean_real_region) / sd_real_region.

Reported for the fakes with an annotation list:
  AUC        - annotated vs non-annotated regions (all image-region pairs)
  pointing   - share of fakes whose highest-evidence region is an annotated one. This is a
               region-level adaptation of the pointing game: it compares region means, not the
               single highest pixel. Chance = mean share of annotated regions per image.

Usage:  python3 grounding_corrected.py grounding_out/per_image_region_evidence.json
Writes: grounding_corrected.json next to the input
"""
import os
import sys
import json
import numpy as np

REGIONS = ['eyes', 'eyebrows', 'nose', 'mouth', 'skin']


def auc(pos, neg):
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def evaluate(fakes, transform):
    P, N, hit = [], [], []
    for r in fakes:
        v = {g: transform(g, r['E_' + g]) for g in REGIONS}
        for g in REGIONS:
            (P if g in r['annotated'] else N).append(v[g])
        hit.append(max(REGIONS, key=v.get) in r['annotated'])
    return {'auc': round(auc(P, N), 4), 'pointing_hit_rate': round(float(np.mean(hit)), 4), 'n_pairs': len(P) + len(N)}


def main(path):
    R = json.load(open(path))
    real = [r for r in R if r['label'] == 0]
    fakes = [r for r in R if r['label'] == 1 and r.get('annotated')]
    mu = {g: float(np.mean([r['E_' + g] for r in real])) for g in REGIONS}
    sd = {g: float(np.std([r['E_' + g] for r in real])) for g in REGIONS}
    out = {'n_fakes_annotated': len(fakes), 'n_real': len(real),
           'chance_pointing': round(float(np.mean([len(r['annotated']) / len(REGIONS) for r in fakes])), 4),
           'raw': evaluate(fakes, lambda g, e: e),
           'corrected_vs_real_faces': evaluate(fakes, lambda g, e: (e - mu[g]) / sd[g]),
           'real_face_mean_by_region': mu, 'real_face_sd_by_region': sd}
    dst = os.path.join(os.path.dirname(os.path.abspath(path)), 'grounding_corrected.json')
    json.dump(out, open(dst, 'w'), indent=2)
    print(json.dumps({k: out[k] for k in ('n_fakes_annotated', 'chance_pointing', 'raw', 'corrected_vs_real_faces')}, indent=2))
    print('saved', dst)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'grounding_out/per_image_region_evidence.json')
