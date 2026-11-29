"""
Hallucination check: are the features the model blames actually in the image?

Input: hallucination_labels.csv, one row per claim, built from the model's label-free explanations
(causal_expl.jsonl) for fakes it called fake:
  feature               'bangs' or 'facial hair' (beard or moustache)
  claim_in_explanation  the sentence of the explanation that makes the claim
  label_zahraa, label_hafsah   independent labels of two team members: yes / no / unsure
  final_label           agreed label after discussing the claims where the two differ
                        (leave empty where the two already agree)
An image that names both features has two rows. "Blurry hairline" claims are about image quality,
not presence, and are not part of this sheet.

Reports, overall and per feature: how many claims are labelled "no" (feature not visible), with a
Wilson interval and an interval from a bootstrap over images (two claims on one image move together).

Also reports agreement between the two raters (raw agreement and Cohen's kappa).

Usage:  python3 hallucination_check.py hallucination_labels.csv [hallucination_labels_for_hafsah.csv]
        (the optional second file is Hafsah's blind sheet; her labels are copied into the main sheet)
Writes: hallucination_results.json
"""
import sys
import csv
import json
import math
from collections import defaultdict
import numpy as np


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


RATERS = ('label_zahraa', 'label_hafsah')


def resolve(r):
    """Final label of a claim: the agreed label, or final_label where the raters differ."""
    a, b = (r.get(k, '').strip().lower() for k in RATERS)
    f = r.get('final_label', '').strip().lower()
    if f:
        return f
    if a and b:
        return a if a == b else ''          # disagreement not yet resolved
    return a or b                           # only one rater so far


def kappa(pairs):
    cats = sorted({x for p in pairs for x in p})
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in cats)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def summarise(rows, seed=0):
    lab_all = [resolve(r) for r in rows]
    rows = [r for r, l in zip(rows, lab_all) if l]          # labelled claims only
    lab = [l for l in lab_all if l]
    n, no = len(lab), sum(l == 'no' for l in lab)
    out = {'claims': n, 'not_visible': no, 'visible': sum(l == 'yes' for l in lab),
           'unsure': sum(l == 'unsure' for l in lab), 'unlabelled': sum(l == '' for l in lab_all),
           'not_visible_pct': round(100 * no / n, 1) if n else None, 'wilson_ci95': wilson(no, n)}
    by_img = defaultdict(lambda: [0, 0])
    for r, l in zip(rows, lab):
        by_img[r['image']][0] += l == 'no'
        by_img[r['image']][1] += 1
    K = np.array([v[0] for v in by_img.values()]); N = np.array([v[1] for v in by_img.values()])
    rng = np.random.default_rng(seed)
    b = [K[i].sum() / N[i].sum() for i in (rng.integers(0, len(K), len(K)) for _ in range(5000))]
    out['image_bootstrap_ci95'] = [round(100 * float(np.percentile(b, 2.5)), 1), round(100 * float(np.percentile(b, 97.5)), 1)]
    out['images'] = len(K)
    return out


def main(path, hafsah=None):
    rows = list(csv.DictReader(open(path)))
    if hafsah:
        h = {r['#']: r['label_hafsah'] for r in csv.DictReader(open(hafsah))}
        for r in rows:
            r['label_hafsah'] = h.get(r['#'], r.get('label_hafsah', ''))
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    R = {}
    pairs = [(r['label_zahraa'].strip().lower(), r['label_hafsah'].strip().lower()) for r in rows
             if r['label_zahraa'].strip() and r['label_hafsah'].strip()]
    if pairs:
        R['rater_agreement'] = {'claims_rated_by_both': len(pairs),
                                'raw_agreement_pct': round(100 * sum(a == b for a, b in pairs) / len(pairs), 1),
                                'cohen_kappa': kappa(pairs),
                                'disagreements_needing_final_label': [r['#'] for r in rows if
                                    r['label_zahraa'].strip() and r['label_hafsah'].strip() and
                                    r['label_zahraa'].strip().lower() != r['label_hafsah'].strip().lower()
                                    and not r.get('final_label', '').strip()]}
    else:
        print('NOTE: only one rater so far (label_hafsah is empty)')
    R['all'] = summarise(rows)
    for f in sorted({r['feature'] for r in rows}):
        R[f] = summarise([r for r in rows if r['feature'] == f])
    if R['all']['unlabelled']:
        print(f"WARNING: {R['all']['unlabelled']} claims have no label yet")
    json.dump(R, open('hallucination_results.json', 'w'), indent=2)
    print(json.dumps(R, indent=2))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'hallucination_labels.csv', sys.argv[2] if len(sys.argv) > 2 else None)
