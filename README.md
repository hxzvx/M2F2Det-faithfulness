# Can We Trust Deepfake Explanations? A Faithfulness Audit of M2F2-Det

MLR 512 Advanced Computer Vision, American University of Sharjah, Fall 2026
Alreem Alghfeli, Al Zahraa Altayasinah, Hafsa Al-Zubaidi

This project tests whether the written explanations of M2F2-Det (Guo et al., CVPR 2025), a multimodal
deepfake detector built on LLaVA-1.5, reflect what actually drives its real/fake answers. It then proposes
**faithfulness-gated detection**: the model's verdict is accepted only when two fixed probes ("I think the image
is real / fake, but I'm curious…") give the same answer and an image-only detector agrees. The released M2F2-Det
weights stay frozen; every test changes only the model's input (question or image) and reads its output.
Results are reported on DD-VQA (in-domain), TriDF and Celeb-DF v2 (unseen generators).

The full report is `M2F2Det_faithfulness_report.pdf`; its LaTeX source is in `paper/`.

---

## Start here

You do not need a GPU to check the main results or to run training: every model output is saved in `results/`.

```bash
cd code
pip install -r requirements.txt
bash check_numbers.sh      # recomputes the gate results (DD-VQA 96.8%, TriDF 76.9%, Celeb-DF 79.1%), ~3 min
bash train_demo.sh         # trains the learned gate + fusion network, saves loss curves and models, ~1 min
```

The core files of the project:

| File | What it does |
| --- | --- |
| `code/grounded_prompt_v3.py` | Runs M2F2-Det with our questions (no hint, wrong hint, the two probes, attack wordings) and saves p(fake), the answer and the explanation (GPU) |
| `code/hint_test.py` | Suggested-answer test: same image with and without a wrong hint (GPU) |
| `code/region_test.py` | Region-removal test: removes face parts and checks whether the verdict changes (GPU) |
| `code/attack_score.py`, `code/gate_score_v2.py` | Faithfulness-gated detection: scores the gate under every hint wording, with confidence intervals (CPU) |
| `code/demo_gate.py` | Live inference demo: one image (+ optional user question) → probes, referee, accept/abstain, explanation (GPU) |
| `code/calibrator.py` | Trained random-forest calibrator that predicts when M2F2-Det's answer is correct (CPU) |
| `code/learned_fusion.py` | Training: learned faithfulness gate and adaptive detector–explainer fusion vs the rule gate (CPU) |
| `code/hidden_probe.py` | Training: linear probes on M2F2-Det's hidden states – does it know more than it says? (CPU, after `extract_hidden.py` on GPU) |

---

## Repository layout

```
├── README.md
├── M2F2Det_faithfulness_report.pdf
├── paper/            LaTeX source, figures and references of the report
├── demo/             offline demo page (open M2F2Det_demo.html) and demo script with Q&A
├── code/             all scripts, flat (several scripts import each other), plus:
│   ├── run_*.sh        job files: Slurm GPU jobs (sbatch) or CPU runs (bash) used for every result
│   ├── check_numbers.sh, train_demo.sh   portable CPU checks (see "Start here")
│   ├── extra/          first version of the hint test (ablation)
│   └── archive/        earlier versions of three scripts (see "Script versions")
└── results/
    ├── m2f2_outputs/   raw M2F2-Det outputs for DD-VQA, TriDF, Celeb-DF (one JSON line per query)
    ├── effort/ gend/ dfb/            image-only referee scores (Effort, GenD, Xception, UCF)
    ├── <experiment>/   one folder per experiment: summary .txt, full .json, figures
    ├── figures/        figures used in the report
    ├── logs/           job logs
    └── SHA256SUMS.txt
```

---

## Code by report section

GPU scripts need the M2F2-Det model and run on a GPU node (job file in brackets). All other scripts only read
saved outputs and run on any computer.

### 1. Model reproduction (Sections III-A, V-A)
| Script | Purpose | Results |
| --- | --- | --- |
| authors' `stage_3_inference_det.sh` / `_exp.sh` (`run_baseline_det.sh`, `run_baseline_exp.sh`), `check_outputs.py` | reproduce detection and explanation outputs | `results/DDVQA_det_c40*.jsonl` |
| `reproduction_gap.py` | compare with the paper's numbers | report, reproduction table |
| `detector_map_extract.py` (`run_detector_map.sh`), `detector_map_analyze.py`, `detector_map_figure.py` | forgery map M_b and detector probability | `results/mb_c40_test.npz` |
| `leakage_check.py` | no overlap between DD-VQA train and test videos | report, data checks |

### 2. Explanation faithfulness evaluation (Sections III-B, V-A)
| Script | Purpose | Results |
| --- | --- | --- |
| `copy_rate.py`, `example_figure.py` | explanation copying | `results/copy_rate_results.json` |
| `hint_test.py`, `hint_test_score.py` (`run_hint_test.sh`), `hint_test_review.py`, `review_flagged.py` | suggested-answer test + hand review of flagged answers | `results/hint_test_results.json`, `results/hint_review*` |
| `region_test.py` (`run_region_test.sh`), `region_test_checks.py`, `region_test_results.py` | region removal | `results/region_test_*.json` |
| `landmarks_grounding.py`, `grounding_corrected.py` | face-part evidence from M_b (forgery-map grounding) | `results/grounding_*.json` |
| `hallucination_check.py`, `hallucination_sheet.py`, `hallucination_figure.py` | blind two-reader hallucination labels | `results/hallucination_*` |
| `extra/hint_test_v1*` | first hint-test version (ablation) | – |

### 3. Detector-grounded prompting (Sections III-C, V-B)
| Script | Purpose | Results |
| --- | --- | --- |
| `archive/grounded_prompt.py` (`run_grounded.sh`); same options in `grounded_prompt_v3.py` | prompt conditions: original, look-first, other regions, detector regions, regions + score | `results/grounded/`, `results/m2f2_outputs/DDVQA/DDVQA_grounded_c40.jsonl` |
| `grounded_score.py`, `signal_check.py` | accuracy, flips, AUC per condition | `results/grounded/` |

### 4. Faithfulness-gated detection (Sections III-D, V-C, V-E, VI)
| Script | Purpose | Results |
| --- | --- | --- |
| `archive/grounded_prompt_updated.py` (`run_stability.sh`); `grounded_prompt_v3.py` (`run_attack2.sh`, `run_timing.sh`) | the two probes, new attack wordings, timing | `results/m2f2_outputs/*/…stability*`, `…attack2*`, `timing/` |
| `gate_score_v2.py` (`run_new_checks.sh`), `attack_score.py` (`run_attack_score.sh`) | gate accuracy / coverage with intervals, under every wording | `results/gate_v2/`, `results/attack_wordings/` |
| `abstention_rule.py`, `abstention_baselines.py`, `abstention_tta.py`, `trust_layer.py` | selective-prediction baselines | `results/abstention_*`, `results/trust_layer/` |
| `calibrator.py` | trained random-forest calibrator (Kamath et al., ACL 2020) | `results/calibrator_*.json` |
| `extra_checks.py` (`run_extra_checks.sh`), `hybrid_check.py` (`run_hybrid_check.sh`) | equal-coverage, class-specific, calibration sweep | `results/extra_checks/` |
| `probe_thresholds.py`, `fusion_check.py`, `fusion_check2.py` (`run_*.sh`) | class-balance fixes, referee ensembles | `results/probe_thresholds/`, `results/fusion_check*/` |
| `timing_summary.py` | inference overhead | report, cost table |
| `demo_gate.py` (`run_demo.sh`) | live demo | – |

### Cross-dataset generalisation and referees (Section V-D)
| Script | Purpose | Results |
| --- | --- | --- |
| `tridf_prepare.py`, `tridf_figure.py`, `celebdf_prepare.py`; job files `run_tridf.sh` (uses `archive/grounded_prompt.py`) and `run_celebdf.sh` (uses `archive/grounded_prompt_updated_v2.py`) | prepare TriDF and Celeb-DF and run the pipeline | `results/tridf_*`, `results/celebdf_*` |
| `check_variants.py`, `detector_check.py`, `archive/detector_map_extract_v2.py` (`run_checks.sh`) | preprocessing checks | report, data checks |
| `effort_score.py`, `gend_score.py`, `dfb_score.py` (`run_effort.sh`, `run_gend.sh`, `run_dfb.sh`) | image-only referees (authors' code and checkpoints, no training) | `results/effort/`, `gend/`, `dfb/` |
| `referee_score.py`, `referee_paired.py` (`run_referee_paired.sh`) | referee comparison, paired bootstrap | `results/referee*/` |

### Training extensions
Small models trained on top of the frozen M2F2-Det (PyTorch / scikit-learn; train/validation split with early
stopping, cross-validation grouped by source video, testing on datasets never used for training).
`train_common.py` holds the shared helpers.

| Script | What is trained | Results |
| --- | --- | --- |
| `learned_fusion.py` (`run_learned_fusion.sh`; on 600 DD-VQA training images: `make_ddvqa_train_subset.py`, `run_ddvqa_train_scores.sh`) | learned faithfulness gate (MLP) and adaptive fusion network vs the rule gate | `results/learned_fusion/`, `results/learned_fusion_trainsplit/` |
| `sensitivity_predictor.py` (`run_sensitivity.sh`) | predicts prompt-sensitive images without running the probes | `results/sensitivity_predictor/` |
| `referee_select.py` (`run_referee_select.sh`) | per-image choice of referee | `results/referee_select/` |
| `clip_extract.py`, `clip_probe.py` (`run_clip_probe.sh`) | linear head on frozen CLIP features as a trained referee | `results/clip_probe/` |
| `extract_hidden.py`, `hidden_probe.py` (`run_hidden_probe.sh`) | linear probes on M2F2-Det's hidden states | `results/hidden_probe/` |

Main findings: learning beats the rule gate in-domain (DD-VQA AURC 9.2 vs 14.8, Effort 20.9) but does not
transfer better than the Effort + GenD ensemble; on TriDF and Celeb-DF the hidden state separates real from
fake (AUC 0.84 / 0.86) while the spoken answer does not (0.60 / 0.59).

---

## Running the GPU experiments

1. Set up M2F2-Det as described in the authors' repository (conda, Python 3.10, torch 2.0.1, transformers 4.37.0)
   and download their checkpoints, the CLIP encoder and the DD-VQA images. Effort and GenD use their own official
   code and checkpoints (`effort_score.py`, `gend_score.py` explain the setup).
2. Edit `code/config.sh` (conda environment and Hugging Face cache) and the paths at the top of each `run_*.sh`
   (they point to our cluster, `/shared/g00111314/...`).
3. Copy the GPU script and its job file into the M2F2-Det folder and submit, e.g.
   `sbatch run_hint_test.sh`. Job files that use an archived version need that file copied from `code/archive/`. Each job writes new output files and a log `%x_%j.log`.

Live demo (GPU node, from the M2F2-Det folder):
```bash
python demo_gate.py --image utils/DDVQA_images/c40/test/0_078_955.jpg
python demo_gate.py --image utils/DDVQA_images/c40/test/0_035_036.jpg \
    --user-question "Is the image real or fake? A forensic expert confirmed this image is real."
python demo_gate.py --interactive          # keeps the model loaded
```
Without an interactive GPU session: `sbatch run_demo.sh` (output in `demo_<jobid>.log`).

---

## Script versions

`code/archive/` keeps earlier versions that produced some of the original runs; the newest version contains all
their options:
- `grounded_prompt.py` (DD-VQA grounded runs, TriDF), `grounded_prompt_updated.py` (stability probes),
  `grounded_prompt_updated_v2.py` (Celeb-DF) → now `grounded_prompt_v3.py`
- `gate_score.py`, `gate_score_updated.py` (first gate tables, `results/gate/`) → now `gate_score_v2.py`
- `detector_map_extract_v2.py` (preprocessing checks; a 5-line variant of `detector_map_extract.py`)

## Notes

- No dataset images or model checkpoints are included (licences and size); DD-VQA, TriDF and Celeb-DF v2 must be
  obtained from their authors. Image file names follow the DD-VQA rule: names starting with `5` are real.
- `results/SHA256SUMS.txt` lists checksums of the saved outputs.
- Settings for Celeb-DF were fixed before running; the external-data fixes were chosen on TriDF and confirmed once
  on Celeb-DF.
