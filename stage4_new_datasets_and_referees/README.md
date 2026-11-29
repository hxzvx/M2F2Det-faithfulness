# Stage 4: New datasets and referees

We rebuild our TriDF (400 images) and Celeb-DF v2 (356 frames) subsets, run M2F2-Det on them, and score every image with four image-only detectors (Effort, GenD, Xception, UCF) that serve as referees. Also the data checks of Sec. VI (leakage and preprocessing) and the hand reading of the flagged hint answers.

The notebook `notebook.ipynb` walks through this stage: it explains each step, reruns the CPU analyses from the
saved model outputs and checks them against `results/`.

## How to run

CPU analyses run on a laptop, from this stage's `code/` folder (see the notebook or the commands in the main README).
GPU jobs run on the cluster with `sbatch <file>`, from the M2F2_Det folder after copying the scripts there
(main README, Section 3.2), except the referee jobs, which are submitted from this `code/` folder.

## Files in `code/`

| File | Type | What it does |
| --- | --- | --- |
| `celebdf_prepare.py` | script | Prepare a Celeb-DF (v2) test subset for the M2F2-Det and Effort runs. CPU, ~5-15 min. No training. |
| `check_variants.py` | script | Is it the detector, or our data preparation?  Builds three image folders for detector-only runs. CPU, ~1 min. |
| `detector_check.py` | script | Detector-only results for several image folders, side by side. CPU, seconds. |
| `dfb_score.py` | script | Runs a DeepfakeBench detector (Xception or UCF, FF++ checkpoint) on a folder of face images. |
| `effort_score.py` | script | Runs the Effort detector (FF++ checkpoint) on a folder of images. |
| `gend_score.py` | script | Runs the GenD detector (Hugging Face checkpoint) on a folder of face images. |
| `leakage_check.py` | script | Data-leakage check for DD-VQA: do the test images come from source videos that are also in the training data? |
| `review_flagged.py` | script | Hand review of the flagged hint answers on TriDF and Celeb-DF: export the sheet, then summarize two readers. |
| `run_celebdf.sh` | GPU job | Celeb-DF test subset (from celebdf_prepare.py): the same pipeline as TriDF, settings fixed in advance. |
| `run_checks.sh` | GPU job | Detector-only runs on the three check folders made by check_variants.py (~30-45 min, mostly model loading). |
| `run_dfb.sh` | GPU job | Xception and UCF (DeepfakeBench FF++ c23 checkpoints) on DD-VQA, TriDF (our images) and Celeb-DF. ~15-20 min. |
| `run_effort.sh` | GPU job | Effort detector (FaceForensics++ checkpoint) on DD-VQA test, TriDF originals and our prepared TriDF images. |
| `run_gend.sh` | GPU job | GenD detector on DD-VQA, TriDF (our prepared images) and Celeb-DF. ~10-20 min. |
| `run_tridf.sh` | GPU job | M2F2-Det on the 400 TriDF images: forgery map, landmarks, 3 prompts x 2 hint settings (~3.5 h). |
| `signal_check.py` | script | Is the signal still there under the new data, or is it gone?  CPU only, seconds. No new GPU queries. |
| `tridf_prepare.py` | script | Builds our TriDF subset (400 images) so the M2F2-Det scripts run on it unchanged. |

## Saved results in `results/`

- `checks`
- `dfb`
- `effort`
- `gend`
- `hint_review_new`
