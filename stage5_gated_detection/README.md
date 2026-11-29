# Stage 5: Faithfulness-gated detection

The final system: two fixed probes with opposite suggestions plus an image-only referee; a verdict is accepted only when all three agree. This stage scores the gate (Table XI), tests it under new hint wordings (Fig. 9), compares it with confidence-based abstention (Table XVI, Figs. 10, 11, 13), fixes the class collapse with per-probe thresholds (Table XIV), compares referees (Table XVIII, Fig. 12), measures the cost (Table XXI), and contains the trained calibrator baselines (Tables XV, XVII). `run_inference.py` runs the gate on single images.

The notebook `notebook.ipynb` walks through this stage: it explains each step, reruns the CPU analyses from the
saved model outputs and checks them against `results/`.

## How to run

CPU analyses run on a laptop, from this stage's `code/` folder (see the notebook or the commands in the main README).
GPU jobs run on the cluster with `sbatch <file>`, from the M2F2_Det folder after copying the scripts there
(main README, Section 3.2), except the referee jobs, which are submitted from this `code/` folder.

## Files in `code/`

| File | Type | What it does |
| --- | --- | --- |
| `abstention_baselines.py` | script | Baseline: is disagreement between the two parts a better warning than the explainer's own confidence? |
| `abstention_tta.py` | script | Baseline: test-time augmentation uncertainty (Tables XV, XVII). |
| `attack_score.py` | script | Attack with other wordings, and a fix for the gate.   CPU only, about a minute per dataset. |
| `calibrator.py` | script | Trained "when to trust M2F2-Det" model (random forest calibrator with augmentation), a baseline for the gate. |
| `check_numbers.sh` | CPU job | Re-compute the main gate results from the saved model outputs. CPU only, ~3 min, no GPU and no model needed. |
| `extra_checks.py` | script | Three extra checks of the faithfulness gate (fix_probe), on the saved outputs.   CPU only, ~1-2 min per dataset. |
| `fusion_check.py` | script | Using the probes better: hint-cancelled midpoint, probe gap, fusion with one or two referees.   CPU, ~2 min per dataset. |
| `fusion_check2.py` | script | Second round of fixes, all fixed in advance (choose on TriDF, confirm unchanged on Celeb-DF).   CPU, ~3 min per run. |
| `gate_score.py` | script | Faithfulness-gated detection: which answers can be trusted?   CPU only, seconds. |
| `hybrid_check.py` | script | Does the probe-stability check add anything on top of the referee's own confidence?   CPU only, ~1 min per dataset. |
| `probe_thresholds.py` | script | Can the class collapse of the recalibrated gate be fixed?   CPU only, ~1 min per dataset. |
| `referee_paired.py` | script | Paired comparison of referees: is the gate really better with a stronger referee?   CPU only, ~1 min per dataset. |
| `run_attack2.sh` | GPU job | Two new hint wordings that differ from the gate's probes, on all 900 images (Fig. 9). |
| `run_attack_score.sh` | CPU job | Score the attack wordings and the gate fix (CPU, ~3 min). |
| `run_extra_checks.sh` | CPU job | Equal-coverage comparison, class-specific coverage, calibration sweep (CPU, ~5 min). |
| `run_fusion_check.sh` | CPU job | Probe midpoint / gap, fusion with one or two referees (CPU, ~5 min). |
| `run_fusion_check2.sh` | CPU job | Second round of fixes (CPU, ~10 min). |
| `run_hybrid_check.sh` | CPU job | Stability check on top of referee confidence (CPU, ~3 min). |
| `run_inference.py` | script | Inference with faithfulness-gated detection on single images (GPU). |
| `run_inference.sh` | GPU job | Runs the gate on three example images as a batch job. |
| `run_new_checks.sh` | CPU job | Gate under every referee and hint wording (Tables XI, XVIII) and the hand-labelling sheets. CPU only, a few minutes. |
| `run_probe_thresholds.sh` | CPU job | Per-probe thresholds and the referee-led variant (CPU, ~3 min). |
| `run_referee_paired.sh` | CPU job | Paired referee comparison (CPU, ~3 min). |
| `run_stability.sh` | GPU job | Second probe: asks every image again with the hint naming the other label. |
| `run_timing.sh` | GPU job | Computational overhead: 30 DD-VQA images x 3 questions (no hint and the two probes), about 10 min. |
| `timing_summary.py` | script | Summarise run_timing.sh output: seconds per query and per image for the model alone vs the gate. |

## Saved results in `results/`

- `abstention_baselines_results.json`
- `attack_wordings`
- `calibrator_full_outputs.json`
- `calibrator_oof_confidence.json`
- `calibrator_results.json`
- `extra_checks`
- `fusion_check`
- `fusion_check2`
- `gate_v2`
- `probe_thresholds`
- `referee_paired`
- `tta_results.json`
