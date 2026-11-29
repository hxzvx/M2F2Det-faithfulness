# Stage 6: Training extensions

Small models trained on top of the frozen M2F2-Det: a learned gate and an adaptive fusion network (Table XIX), a prompt-sensitivity predictor, per-image referee selection, a CLIP linear-probe referee and linear probes on M2F2-Det's hidden states (Sec. V-F). Inputs never include the user's wording.

The notebook `notebook.ipynb` walks through this stage: it explains each step, reruns the CPU analyses from the
saved model outputs and checks them against `results/`.

## How to run

CPU analyses run on a laptop, from this stage's `code/` folder (see the notebook or the commands in the main README).
GPU jobs run on the cluster with `sbatch <file>`, from the M2F2_Det folder after copying the scripts there
(main README, Section 3.2), except the referee jobs, which are submitted from this `code/` folder.

## Files in `code/`

| File | Type | What it does |
| --- | --- | --- |
| `clip_extract.py` | script | Frozen CLIP ViT-L/14 image embeddings for the trained linear-probe referee (clip_probe.py).   GPU, ~1-3 min per set. |
| `clip_probe.py` | script | Trains a linear head (and a small MLP) on frozen CLIP embeddings and compares it with Effort. |
| `extract_hidden.py` | script | Save M2F2-Det's internal state for the authors' detection question (no hint), for the hidden-state probe. |
| `hidden_probe.py` | script | Training extension 5: does M2F2-Det KNOW more than it SAYS?  Linear probes on its hidden states.   CPU, ~2-5 min. |
| `learned_fusion.py` | script | Learned faithfulness gate (LFG), adaptive fusion (ADF) and logistic regression, compared with the rule gate and the referees. |
| `make_ddvqa_train_subset.py` | script | Picks a class-balanced subset of DD-VQA training images with no source video shared with the test set. |
| `referee_select.py` | script | Learns, for each image, which referee to trust, and compares with fixed choices. |
| `run_clip_probe.sh` | GPU job | CLIP embeddings (GPU) and the CLIP linear-probe referee. |
| `run_ddvqa_train_scores.sh` | GPU job | Scores 600 DD-VQA training-split images and retrains the learned gate on them (~2 h). |
| `run_hidden_probe.sh` | GPU job | Saves M2F2-Det's hidden states (GPU) and trains the linear probes. |
| `run_learned_fusion.sh` | CPU job | Training extension 1+2 (CPU, ~10-20 min): learned faithfulness gate (LFG) + adaptive fusion (ADF). |
| `run_referee_select.sh` | CPU job | Training extension 4 (CPU, ~3 min): learn which referee to trust for each image. |
| `run_sensitivity.sh` | CPU job | Training extension 3 (CPU, ~5 min): predict prompt-sensitive images without running the probes. |
| `sensitivity_predictor.py` | script | Training extension 3: predict which images are PROMPT-SENSITIVE before running the two probes.   CPU, ~3-5 min. |
| `train.sh` | CPU job | Quick training run (CPU, under 1 minute, no GPU): trains the learned faithfulness gate (MLP) and the adaptive |
| `train_common.py` | script | Shared helpers for the training scripts (data loading, folds, metrics). |

## Saved results in `results/`

- `clip_probe`
- `ddvqa_train`
- `hidden_probe`
- `learned_fusion`
- `learned_fusion_trainsplit`
- `referee_select`
- `sensitivity_predictor`
