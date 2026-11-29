# Stage 1: Reproduction

We run the released M2F2-Det on the 144 DD-VQA c40 test images and compare with the authors' saved answers (Table VII). We get 88.9% against their 92.4%; the 13 images where the runs differ are mostly ones where the model is unsure.

The notebook `notebook.ipynb` walks through this stage: it explains each step, reruns the CPU analyses from the
saved model outputs and checks them against `results/`.

## How to run

CPU analyses run on a laptop, from this stage's `code/` folder (see the notebook or the commands in the main README).
GPU jobs run on the cluster with `sbatch <file>`, from the M2F2_Det folder after copying the scripts there
(main README, Section 3.2), except the referee jobs, which are submitted from this `code/` folder.

## Files in `code/`

| File | Type | What it does |
| --- | --- | --- |
| `check_outputs.py` | script | Checks that an output file is complete and has no duplicates (for example after a job was restarted). |
| `reproduction_gap.py` | script | Which verdicts differ between our run and the authors' saved answers, and why (Table VII). |
| `run_baseline_det.sh` | GPU job | The authors' detection run on the 144 DD-VQA test images. |
| `run_baseline_exp.sh` | GPU job | The authors' explanation run (1,070 questions). |

## Saved results in `results/`

- `DDVQA_det_c40.jsonl`
- `DDVQA_det_c40_authors.jsonl`
- `DDVQA_exp_c40.jsonl`
