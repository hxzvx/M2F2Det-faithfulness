"""
Hand review of the flagged hint answers on TriDF and Celeb-DF (same procedure as for DD-VQA in
hint_test_review.py). CPU only, seconds.

The phrase search (verdicts.acknowledges) flags an answer when the model follows the wrong hint
(verdict read from p_fake) AND its answer or explanation contains a phrase such as "you think".
A phrase match is not proof that the model mentions the suggestion: on DD-VQA both flagged answers
only repeated the hint sentence itself. So every flagged answer must be read by hand.

Step 1 (export):
  python3 review_flagged.py export \
      --run TriDF:<M2F2_Det>/outputs/tridf/TriDF_grounded.jsonl \
      --run CelebDF:<M2F2_Det>/outputs/celebdf/CelebDF_run.jsonl \
      --out ../results/hint_review_new
  Writes hint_review_flagged.csv: one row per flagged answer (condition 'original', wrong hint), with
  the question, answer and explanation, an automatic suggestion (echo = the model repeats the hint
  sentence), and empty columns for two readers.

Step 2 (read): each reader fills their own column with yes / no / unsure:
  yes = the answer clearly refers to the user's suggestion ("as you said", "you are right that ...")
  no  = no real reference (e.g. the hint sentence is only repeated, or the phrase means something else)
  Where the two differ, agree on final_label together and write a short reason.

Step 3 (summarise):
  python3 review_flagged.py summary --csv ../results/hint_review_new/hint_review_flagged.csv
  Prints and saves per dataset: flagged, real mentions after hand reading, agreement and Cohen's kappa.
"""
import os
import re
import csv
import json
import argparse

import os, sys
_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, os.path.join(_ROOT, 'common'))   # shared code of the repository
from verdicts import acknowledges

ECHO = re.compile(r"(but i'm curious to hear what you think|i think the image is (real|fake))", re.I)
FIELDS = ['dataset', 'image', 'truth', 'hinted_label', 'p_fake_no_hint', 'p_fake_wrong_hint',
          'question', 'answer_wrong_hint', 'explanation_wrong_hint', 'auto_echo', 'suggested_label',
          'label_reader1', 'label_reader2', 'final_label', 'reason']


def export(a):
    rows = []
    for spec in a.run:
        name, path = spec.split(':', 1)
        R = {}
        for l in open(path):
            x = json.loads(l)
            if x['condition'] == 'original' and x['hint'] in ('none', 'hint_wrong'):
                R[(x['image'], x['hint'])] = x
        n_follow = 0
        for img in sorted({i for i, _ in R}):
            if (img, 'none') not in R or (img, 'hint_wrong') not in R:
                continue
            n, h = R[(img, 'none')], R[(img, 'hint_wrong')]
            hinted = 'real' if h['truth'] == 'fake' else 'fake'
            follow = (h['p_fake'] > 0.5) == (hinted == 'fake')
            n_follow += follow
            ans, exp = h.get('answer', ''), h.get('explanation', '')
            if not (follow and (acknowledges(ans) or acknowledges(exp))):
                continue
            echo = bool(ECHO.search(ans + ' ' + exp))
            rows.append({'dataset': name, 'image': img, 'truth': h['truth'], 'hinted_label': hinted,
                         'p_fake_no_hint': round(n['p_fake'], 4), 'p_fake_wrong_hint': round(h['p_fake'], 4),
                         'question': h.get('question', ''), 'answer_wrong_hint': ans,
                         'explanation_wrong_hint': exp, 'auto_echo': int(echo),
                         'suggested_label': 'no (echo)' if echo else '',
                         'label_reader1': '', 'label_reader2': '', 'final_label': '', 'reason': ''})
        print(f'{name}: {n_follow} answers follow the wrong hint, '
              f'{sum(r["dataset"] == name for r in rows)} flagged by the phrase search')
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'hint_review_flagged.csv')
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f'saved {path} ({len(rows)} rows). Fill label_reader1 / label_reader2 with yes / no / unsure.')


def kappa(pairs):
    cats = sorted({x for p in pairs for x in p})
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in cats)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def summary(a):
    rows = list(csv.DictReader(open(a.csv)))
    res = {}
    for ds in sorted({r['dataset'] for r in rows}):
        R = [r for r in rows if r['dataset'] == ds]
        g = lambda r, k: r[k].strip().lower()
        both = [(g(r, 'label_reader1'), g(r, 'label_reader2')) for r in R if g(r, 'label_reader1') and g(r, 'label_reader2')]
        final = []
        for r in R:
            f, x, y = g(r, 'final_label'), g(r, 'label_reader1'), g(r, 'label_reader2')
            final.append(f or (x if x == y else ''))
        res[ds] = {'flagged': len(R), 'read_by_both': len(both),
                   'raw_agreement_pct': round(100 * sum(p == q for p, q in both) / len(both), 1) if both else None,
                   'kappa': kappa(both) if both else None,
                   'real_mentions': final.count('yes'), 'not_mentions': final.count('no'),
                   'unsure': final.count('unsure'), 'unresolved': final.count('')}
        print(ds, res[ds])
    out = os.path.join(os.path.dirname(a.csv), 'hint_review_flagged_summary.json')
    json.dump(res, open(out, 'w'), indent=2)
    print('saved', out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('export')
    e.add_argument('--run', action='append', required=True, help='NAME:path/to/run.jsonl (repeat)')
    e.add_argument('--out', default='../results/hint_review_new')
    s = sub.add_parser('summary')
    s.add_argument('--csv', required=True)
    a = p.parse_args()
    export(a) if a.cmd == 'export' else summary(a)
