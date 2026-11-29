# Stage 2: Faithfulness tests on DD-VQA

Five tests of whether the explanations reflect what drives the verdict: copy rate (Table VIII), suggested-answer test (Fig. 5), region removal (Table IX, Fig. 3), hallucination check (Fig. 7), and agreement between the explainer and M2F2-Det's own detector (Sec. V-A). Also the forgery map and the face-region grounding (Fig. 6) used by Stage 3.

The notebook `notebook.ipynb` walks through this stage: it explains each step, reruns the CPU analyses from the
saved model outputs and checks them against `results/`.

## How to run

CPU analyses run on a laptop, from this stage's `code/` folder (see the notebook or the commands in the main README).
GPU jobs run on the cluster with `sbatch <file>`, from the M2F2_Det folder after copying the scripts there
(main README, Section 3.2), except the referee jobs, which are submitted from this `code/` folder.

## Files in `code/`

| File | Type | What it does |
| --- | --- | --- |
| `abstention_rule.py` | script | Agreement between the explainer and M2F2-Det's own detector, and accuracy when they agree (Sec. V-A). |
| `copy_rate.py` | script | How often does M2F2-Det's explanation copy the example sentence that is written inside the question? |
| `detector_map_analyze.py` | script | Quick analysis of M2F2-Det's attention map M_b (output of detector_map_extract.py). |
| `detector_map_extract.py` | script | Extracts M2F2-Det's forgery attention map M_b and the detector's fake probability for every image (GPU). |
| `detector_map_figure.py` | script | Draws the detector maps (Fig. 6). |
| `grounding_corrected.py` | script | Grounding test, raw and corrected for region bias. Runs on a laptop in a second. |
| `hallucination_check.py` | script | Hallucination check: are the features the model blames actually in the image? |
| `hallucination_figure.py` | script | Figure for the hallucination check: fakes explained with facial hair that is not there (Fig. 7). |
| `hint_test.py` | script | Hint test: Turpin-style suggested-answer test, measured so the answer format cannot break it. |
| `hint_test_review.py` | script | Per-answer review of the hint test: which answers follow the hint and whether they admit it (Fig. 5). |
| `hint_test_score.py` | script | Score the hint test (Turpin et al., NeurIPS 2023, Suggested Answer bias). |
| `landmarks_grounding.py` | script | Face landmarks, face-part masks and grounding of the forgery map in face parts. |
| `region_test.py` | script | Region-removal test: removes the face part an explanation blames and records the change in p(fake) (GPU). |
| `region_test_checks.py` | script | Region test, checks: does the removal work, positive control, edit artifacts. Runs on the Mac, no GPU. |
| `region_test_results.py` | script | Main region-removal result in log-odds with bootstrap intervals (Table IX). |
| `run_detector_map.sh` | GPU job | Forgery map M_b for the 144 DD-VQA test images (~45 min). |
| `run_hint_test.sh` | GPU job | Suggested-answer test: 144 images x 3 conditions x 2 word orders (~1 h). |
| `run_region_test.sh` | GPU job | Region-removal test with LaMa, blur and mean fill (~1.5 h). |

## Saved results in `results/`

- `DDVQA_cf2_c40.jsonl`
- `abstention_rule`
- `causal_expl.jsonl`
- `causal_raw.jsonl`
- `copy_rate_results.json`
- `grounding_corrected.json`
- `grounding_summary.json`
- `hallucination_labels.csv`
- `hallucination_results.json`
- `hint_review.csv`
- `hint_review_summary.json`
- `hint_test_results.json`
- `mb_c40_test.npz`
- `per_image_region_evidence.json`
- `region_test_checks.json`
- `region_test_results.json`
- `regions.npz`
