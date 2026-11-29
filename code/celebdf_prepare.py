"""
Prepare a Celeb-DF (v2) test subset for the M2F2-Det and Effort runs. CPU, ~5-15 min. No training.

Uses only the official TEST videos (List_of_testing_videos.txt, which ships with Celeb-DF v2), so neither
model has seen them: M2F2-Det was trained on DD-VQA (FaceForensics++) and the Effort checkpoint on FF++.

For every chosen video: take the middle frame, find the largest face with dlib, crop it with a 30% margin
on every side (square), resize to 256x256 and save as JPEG quality 95 - the same size and format we used
for TriDF. Videos where no face is found are skipped and listed in the summary.
Balanced: all real test videos and the same number of fake test videos (random, seed 0).
Names follow the project rule: 5_cdf_<video> = real, 1_cdf_<video> = fake.

Usage:
  python celebdf_prepare.py --root /shared/g00111314/data/Celeb-DF-v2 --out /shared/g00111314/data/CelebDF_m2f2
  (--root must contain List_of_testing_videos.txt and the folders named in it,
   e.g. Celeb-real/, YouTube-real/, Celeb-synthesis/)
"""
import os
import json
import random
import argparse

import cv2

MARGIN, SIZE, QUALITY, SEED = 0.30, 256, 95, 0


def middle_frame(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 2))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def crop_face(frame, detector):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray, 1)
    if not faces:
        return None
    f = max(faces, key=lambda r: r.width() * r.height())
    cx, cy = (f.left() + f.right()) / 2, (f.top() + f.bottom()) / 2
    side = max(f.width(), f.height()) * (1 + 2 * MARGIN)
    h, w = frame.shape[:2]
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    crop = frame[y0:y1, x0:x1]
    return cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC) if crop.size else None


def main(a):
    import dlib
    detector = dlib.get_frontal_face_detector()
    rows = []
    for line in open(os.path.join(a.root, 'List_of_testing_videos.txt')):
        parts = line.split()
        if len(parts) == 2:
            rel = parts[1]             # official format: "<flag> Celeb-real/id0_0001.mp4"
            # label from the folder name (Celeb-synthesis = fake; Celeb-real, YouTube-real = real),
            # so we do not depend on the meaning of the flag column
            rows.append(('fake' if 'synthesis' in rel.lower() else 'real', rel))
    real = [r for r in rows if r[0] == 'real']
    fake = [r for r in rows if r[0] == 'fake']
    rng = random.Random(SEED)
    n = min(len(real), len(fake), a.max_per_class)
    pick = rng.sample(real, n) + rng.sample(fake, n)
    out_img = os.path.join(a.out, 'images'); os.makedirs(out_img, exist_ok=True)
    meta, skipped = [], []
    for lab, rel in pick:
        src = os.path.join(a.root, rel)
        frame = middle_frame(src) if os.path.exists(src) else None
        face = crop_face(frame, detector) if frame is not None else None
        if face is None:
            skipped.append(rel); continue
        stem = os.path.splitext(rel)[0].replace('/', '_')
        name = f"{'5' if lab == 'real' else '1'}_cdf_{stem}.jpg"
        cv2.imwrite(os.path.join(out_img, name), face, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
        meta.append({'image': name, 'label': lab, 'source': rel, 'type': 'celebdf'})
    json.dump(meta, open(os.path.join(a.out, 'celebdf_meta.json'), 'w'), indent=1)
    s = {'test_videos': len(rows), 'real_available': len(real), 'fake_available': len(fake),
         'picked_per_class': n, 'saved_real': sum(m['label'] == 'real' for m in meta),
         'saved_fake': sum(m['label'] == 'fake' for m in meta), 'skipped_no_face_or_missing': len(skipped),
         'skipped_examples': skipped[:10]}
    json.dump(s, open(os.path.join(a.out, 'celebdf_prepare_summary.json'), 'w'), indent=2)
    print(json.dumps(s, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--max-per-class', type=int, default=200)
    main(p.parse_args())
