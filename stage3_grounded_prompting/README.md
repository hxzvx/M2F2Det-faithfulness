# Stage 3: Detector-grounded prompting

We name the two face regions the detector flags in the prompt and compare with a generic "look first" prompt, wrong regions, and regions plus the detector score, each with and without a wrong hint (Table X). The claims about bangs and facial hair were labelled blind by two readers (Fig. 8). The prompts themselves are in `common/grounded_prompt.py`.

The notebook `notebook.ipynb` walks through this stage: it explains each step, reruns the CPU analyses from the
saved model outputs and checks them against `results/`.

## How to run

CPU analyses run on a laptop, from this stage's `code/` folder (see the notebook or the commands in the main README).
GPU jobs run on the cluster with `sbatch <file>`, from the M2F2_Det folder after copying the scripts there
(main README, Section 3.2), except the referee jobs, which are submitted from this `code/` folder.

## Files in `code/`

| File | Type | What it does |
| --- | --- | --- |
| `grounded_score.py` | script | Score the detector-grounded prompting run (grounded_prompt.py) against the original M2F2-Det. |
| `hallucination_sheet.py` | script | Blind hand-labelling sheets for the grounded-prompt hallucination check: export, then score (Fig. 8). |
| `run_grounded.sh` | GPU job | Five prompts x with/without wrong hint on DD-VQA (1,440 queries, ~3 h). |

## Saved results in `results/`

- `celebdf_grounded`
- `grounded`
- `hallucination_grounded`
- `tridf_grounded`
