"""
Prepare a TriDF image subset so the existing M2F2-Det scripts can run on it unchanged.
CPU only, takes under a minute. No training: TriDF is used as a test set.

What it does
  1. Reads the two face image types from TriDF: img_face_swapping and img_facial_attribute.
     Fakes come from 2_GT_Final/<type>.csv (these rows carry the human artifact labels).
     Reals come from 1_DATA/<type>/real_collect.csv (files removed for licence reasons are skipped).
  2. Picks a balanced sample per type: N real and N fake (fakes spread evenly over the generators).
     Seed is fixed, so the sample is the same every time.
  3. Saves every image as 256x256 JPEG (quality 95). Same size and format for real and fake,
     so the model cannot tell them apart by file type or resolution.
     File names follow the DD-VQA rule the scripts already use: 5_* = real, anything else = fake.
       real -> 5_fs_0048.jpg      fake -> 1_fs_DiffSwap_0003.jpg     (fs = face swap, fa = facial attribute)
  4. Writes
       images/                    the prepared JPEGs (pass as --image-dir)
       tridf_meta.json            per image: source file, type, generator, label, artifacts, regions
       tridf_annotations_exp.jsonl  the annotated face parts written in the DD-VQA prompt format, so
                                  landmarks_grounding.py --exp can read them without changes
       tridf_prepare_summary.json counts, unknown region names, missing files

TriDF region names are mapped onto our five parts (eyes, eyebrows, nose, mouth, skin) with REGION_MAP.
Any region name not in the map is listed in the summary; check it and extend the map if needed.

Usage (from the project code folder):
  python tridf_prepare.py --root /shared/g00111314/data/TriDF --out /shared/g00111314/data/TriDF_m2f2 --n-per-class 100
"""
import os
import ast
import csv
import json
import random
import argparse
from collections import Counter, defaultdict

from PIL import Image

TYPES = {'img_face_swapping': 'fs', 'img_facial_attribute': 'fa'}
PARTS = ['eyes', 'eyebrows', 'nose', 'mouth', 'skin']
# TriDF region -> our face parts. Provisional; unknown names are reported, not guessed.
REGION_MAP = {
    'Eyes Region': ['eyes', 'eyebrows'],
    'Nasal/Oral Region': ['nose', 'mouth'],
    'Midface': ['nose', 'skin'],
    'Upper Head': ['skin'],
}
SIZE, QUALITY, SEED = 256, 95, 0


def find_file(folder, rel):
    """CSV paths sometimes say .png when the file is .jpg (or the reverse): match on the stem."""
    p = os.path.join(folder, rel)
    if os.path.exists(p):
        return p
    stem = os.path.splitext(p)[0]
    for ext in ('.jpg', '.png', '.jpeg', '.JPG', '.PNG'):
        if os.path.exists(stem + ext):
            return stem + ext
    return None


def parse_cell(v):
    """Artifact cell: FALSE, TRUE (global artifact), or a list of regions."""
    v = (v or '').strip()
    if v.upper() == 'FALSE' or v == '':
        return None
    if v.upper() == 'TRUE':
        return []
    try:
        return list(ast.literal_eval(v))
    except Exception:
        return [v]


def main(a):
    rng = random.Random(SEED)
    img_out = os.path.join(a.out, 'images')
    os.makedirs(img_out, exist_ok=True)
    meta, summary = [], {'n_per_class_requested': a.n_per_class, 'types': {}, 'unknown_regions': Counter(), 'missing': []}

    for typ, short in TYPES.items():
        data_dir = os.path.join(a.root, '1_DATA', typ)
        # fakes with human labels
        fakes = []
        with open(os.path.join(a.root, '2_GT_Final', f'{typ}.csv'), newline='') as f:
            for row in csv.DictReader(f):
                rel = row['sample_path'].split('/', 1)[1]          # drop the leading "<type>/"
                src = find_file(data_dir, rel)
                if src is None:
                    summary['missing'].append(row['sample_path']); continue
                artifacts, regions_raw = [], set()
                for col, val in row.items():
                    if col in ('question_id', 'sample_path'):
                        continue
                    cell = parse_cell(val)
                    if cell is not None:
                        artifacts.append(col); regions_raw.update(cell)
                parts = set()
                for r in regions_raw:
                    if r in REGION_MAP:
                        parts.update(REGION_MAP[r])
                    else:
                        summary['unknown_regions'][r] += 1
                fakes.append({'src': src, 'generator': rel.split('/')[0], 'artifacts': artifacts,
                              'regions_tridf': sorted(regions_raw), 'parts': [p for p in PARTS if p in parts]})
        # edit prompt for facial-attribute fakes (what was changed)
        prompts = {}
        if typ == 'img_facial_attribute':
            with open(os.path.join(data_dir, 'collect.csv'), newline='') as f:
                for row in csv.DictReader(f):
                    prompts[os.path.splitext(row['fake_img'])[0]] = row['prompt']
        # reals
        reals = []
        with open(os.path.join(data_dir, 'real_collect.csv'), newline='') as f:
            for row in csv.DictReader(f):
                src = find_file(data_dir, row['real_image' if 'real_image' in row else 'real_img'])
                if src is not None:
                    reals.append({'src': src})
        reals = sorted({r['src']: r for r in reals}.values(), key=lambda r: r['src'])   # unique

        n = min(a.n_per_class, len(reals), len(fakes))
        pick_r = rng.sample(reals, n)
        by_gen = defaultdict(list)
        for x in fakes:
            by_gen[x['generator']].append(x)
        for g in by_gen:
            rng.shuffle(by_gen[g])
        pick_f, gens = [], sorted(by_gen)
        while len(pick_f) < n:                                     # round-robin over generators
            for g in gens:
                if by_gen[g] and len(pick_f) < n:
                    pick_f.append(by_gen[g].pop())

        for label, items in (('real', pick_r), ('fake', pick_f)):
            for x in items:
                stem = os.path.splitext(os.path.basename(x['src']))[0]
                name = f'5_{short}_{stem}.jpg' if label == 'real' else f'1_{short}_{x["generator"]}_{stem}.jpg'
                Image.open(x['src']).convert('RGB').resize((SIZE, SIZE), Image.BICUBIC).save(
                    os.path.join(img_out, name), quality=QUALITY)
                rec = {'image': name, 'label': label, 'type': typ, 'source': os.path.relpath(x['src'], a.root)}
                if label == 'fake':
                    rec.update(generator=x['generator'], artifacts=x['artifacts'],
                               regions_tridf=x['regions_tridf'], parts=x['parts'])
                    key = os.path.splitext(os.path.relpath(x['src'], data_dir))[0]
                    if key in prompts:
                        rec['edit_prompt'] = prompts[key]
                meta.append(rec)

        summary['types'][typ] = {'fakes_available': len(fakes), 'reals_available': len(reals), 'picked_per_class': n,
                                 'fake_generators_picked': dict(Counter(x['generator'] for x in pick_f))}

    names = [m['image'] for m in meta]
    assert len(names) == len(set(names)), 'duplicate output names'
    json.dump(meta, open(os.path.join(a.out, 'tridf_meta.json'), 'w'), indent=1)
    # annotated parts in the DD-VQA prompt format read by landmarks_grounding.py
    with open(os.path.join(a.out, 'tridf_annotations_exp.jsonl'), 'w') as f:
        for m in meta:
            if m['label'] == 'fake' and m.get('parts'):
                p = ('<deepfake>\nThis image is fake. Describe the authenticity of the image based on '
                     + ', '.join(m['parts']) + '.')
                f.write(json.dumps({'image': m['image'], 'prompt': p}) + '\n')

    summary['n_images'] = len(meta)
    summary['n_real'] = sum(m['label'] == 'real' for m in meta)
    summary['n_fake'] = sum(m['label'] == 'fake' for m in meta)
    summary['n_fake_with_parts'] = sum(1 for m in meta if m['label'] == 'fake' and m.get('parts'))
    summary['all_tridf_regions_seen'] = dict(Counter(r for m in meta for r in m.get('regions_tridf', [])))
    summary['unknown_regions'] = dict(summary['unknown_regions'])
    summary['n_missing'] = len(summary['missing'])
    summary['missing'] = summary['missing'][:20]
    json.dump(summary, open(os.path.join(a.out, 'tridf_prepare_summary.json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True, help='TriDF folder (contains 1_DATA and 2_GT_Final)')
    p.add_argument('--out', required=True, help='output folder for prepared images and metadata')
    p.add_argument('--n-per-class', type=int, default=100, help='real and fake images per type')
    main(p.parse_args())
