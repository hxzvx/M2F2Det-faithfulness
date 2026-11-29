# Faithfulness-Gated Deepfake Detection: Evaluating and Improving the Reliability of Vision-Language Models

MLR 512 Advanced Computer Vision, American University of Sharjah, Fall 2026.
Alreem Alghfeli, Al Zahraa Altayasinah, Hafsa Al-Zubaidi.

We take the released M2F2-Det model (Guo et al., CVPR 2025), test whether its written explanations
reflect what drives its real/fake verdicts, and build **Faithfulness-Gated Detection**: a verdict is
accepted only if two fixed prompts with opposite suggestions ("I think it is real" / "...fake") give
the same answer and an image-only detector (the *referee*) agrees. M2F2-Det stays frozen throughout.
M2F2-Det and the referees are never retrained. On top of them we train a correctness calibrator
(`calibrator.py`) and six small models: a learned gate, an adaptive fusion network, a prompt-sensitivity
predictor, a referee selector, a CLIP linear-probe referee and linear probes on M2F2-Det's hidden states
(report Section V-F, Table XIX).
We test on DD-VQA (144 images), TriDF (400) and Celeb-DF v2 (356).

All table and figure numbers below refer to our final report (submitted separately).

---

## 1. What is in this folder

```
M2F2Det-faithfulness/
├── README.md                     <- this file
├── code/                         <- all our scripts and job files (Section 3)
├── outputs/                      <- raw model outputs of our GPU runs (input of every CPU analysis)
└── results/                      <- every number in the report, as saved by the analysis scripts (Section 7)
```

---

## 2. Quick check: reproduce the numbers without a GPU

`outputs/` already holds our GPU outputs, so every analysis can be rerun on a laptop or on the
HPC login node. **[Mac]** in a terminal:

```bash
cd M2F2Det-faithfulness/code
pip3 install -r requirements_analysis.txt
bash check_numbers.sh           # final gate under every wording: DD-VQA 96.8, TriDF 76.9, Celeb-DF 79.1 (~1 min)
bash train_demo.sh              # trains the learned gate + fusion network, quick setting (~1 min)
bash run_attack_score.sh        # Fig. 9: new hint wordings, first gate vs final gate
bash run_extra_checks.sh        # Table XVI, Fig. 11, Fig. 10, Table XIII, Fig. 13, Table XX
bash run_hybrid_check.sh        # Fig. 11 (gate ranked by referee confidence), Sec. V-E
bash run_referee_paired.sh      # Table XVIII, Fig. 12 (five referees, paired bootstrap)
bash run_probe_thresholds.sh    # Table XIV (shared vs per-probe thresholds)
bash run_fusion_check.sh        # Sec. VII (probe midpoint fusion, round 1)
bash run_fusion_check2.sh       # Sec. VII (Effort + GenD ensemble, round 2), ~10 min
bash run_new_checks.sh          # Tables XI, XVIII and gate under every referee and wording (results/gate_v2)
python3 signal_check.py --runs DDVQA=../outputs/DDVQA/DDVQA_grounded_c40.jsonl \
    TriDF=../outputs/tridf/TriDF_grounded.jsonl CelebDF=../outputs/celebdf/CelebDF_run.jsonl   # Table XII
python3 grounded_score.py --run ../outputs/DDVQA/DDVQA_grounded_c40.jsonl --out ../results/grounded   # Table X
python3 hallucination_sheet.py score --final ../results/hallucination_grounded/final.csv            # Fig. 8
python3 timing_summary.py ../outputs/timing/DDVQA_timing.jsonl                                       # Table XXI
python3 make_figures.py --results ../results --outputs ../outputs                                    # numbers of Figs. 5, 8-14
bash run_learned_fusion.sh      # Table XIX (cross-validation columns), learned gate transfer
bash run_sensitivity.sh         # Sec. V-F: prompt-sensitivity predictor
bash run_referee_select.sh      # Sec. V-F: per-image referee selection
```

The job files read `config.sh`; by default they use the outputs shipped in `../outputs`. We
checked that these commands give exactly the files in `results/`. The DD-VQA tests of Section 5
(steps A5-A7) can be rerun the same way from the files in `results/`.

---

## 3. The scripts, grouped by experiment

**GPU** scripts need the model and run on the HPC with `sbatch run_*.sh`. **CPU** scripts only read
saved outputs and run on a Mac or the HPC login node.

### 3.1 Faithfulness tests on DD-VQA (Section V-A of the report)

| Experiment | GPU (HPC) | CPU analysis | Report |
| --- | --- | --- | --- |
| Reproduction | authors' scripts via `run_baseline_det.sh`, `run_baseline_exp.sh` | `reproduction_gap.py`, `check_outputs.py` | Table VII |
| Explanation copying | – | `copy_rate.py` | Table VIII |
| Suggested-answer (hint) test, both label orders | `hint_test.py` + `hint_test_score.py` (`run_hint_test.sh`) | `hint_test_review.py` | Fig. 5, Sec. VI (word order) |
| Forgery map and grounding | `detector_map_extract.py` (`run_detector_map.sh`) | `landmarks_grounding.py`, `grounding_corrected.py`, `detector_map_analyze.py`, `detector_map_figure.py` | Fig. 6 |
| Region removal | `region_test.py` (`run_region_test.sh`) | `region_test_results.py`, `region_test_checks.py` | Table IX, Fig. 3 |
| Hallucination check | – | `hallucination_check.py`, `hallucination_figure.py` | Fig. 7 |
| Detector–explainer agreement | – | `abstention_rule.py`, `abstention_baselines.py` | Sec. V-A, Table XV |
| Trained calibrator with augmentation | – | `calibrator.py` | Tables XV, XVII, Fig. 14 |
| Test-time augmentation baseline | – | `abstention_tta.py` | Tables XV, XVII |

### 3.2 Detector-grounded prompting (Section V-B)

| Experiment | GPU (HPC) | CPU analysis | Report |
| --- | --- | --- | --- |
| Five prompts x with/without wrong hint, DD-VQA | `grounded_prompt.py` (`run_grounded.sh`) | `grounded_score.py` | Table X |
| Hand-labelled hallucination for the prompts | – | `hallucination_sheet.py` (export, then score) | Fig. 8 |
| Same prompts on TriDF | `run_tridf.sh` (step 3) | `grounded_score.py` | Table X (TriDF columns) |

### 3.3 Faithfulness-gated detection (Sections V-C to V-E)

| Experiment | GPU (HPC) | CPU analysis | Report |
| --- | --- | --- | --- |
| The two probes ("real" / "fake" hint) | `run_stability.sh` (DD-VQA, TriDF), `run_celebdf.sh` (Celeb-DF) | – | – |
| Gate: alone / referee / stable / both, default and 20-label cut-offs | – | `gate_score.py` (`run_new_checks.sh`) | Table XI |
| New hint wordings, first gate vs final gate | `run_attack2.sh` | `attack_score.py` (`run_attack_score.sh`) | Fig. 9 |
| Equal coverage, per class, calibration size | – | `extra_checks.py` (`run_extra_checks.sh`) | Table XVI, Figs. 10, 11, 13, Tables XIII, XX |
| Stability on top of referee confidence | – | `hybrid_check.py` (`run_hybrid_check.sh`) | Fig. 11, Sec. V-E |
| Per-probe thresholds (class-imbalance fix) | – | `probe_thresholds.py` (`run_probe_thresholds.sh`) | Table XIV |
| Probe fusion and referee ensembles | – | `fusion_check.py`, `fusion_check2.py` (`run_fusion_check*.sh`) | Sec. VII |
| Cost of the probes | `run_timing.sh` | `timing_summary.py` | Table XXI |

### 3.4 New datasets and referees (Sections IV-A, V-D, VI)

| Experiment | GPU (HPC) | CPU | Report |
| --- | --- | --- | --- |
| TriDF subset (400 images) | – | `tridf_prepare.py` | Table III |
| Celeb-DF subset (356 frames) | – | `celebdf_prepare.py` (needs dlib) | Table III |
| M2F2-Det on TriDF / Celeb-DF | `run_tridf.sh`, `run_celebdf.sh` | `signal_check.py` | Table XII |
| Referees: Effort, GenD, Xception, UCF | `effort_score.py` (`run_effort.sh`), `gend_score.py` (`run_gend.sh`), `dfb_score.py` (`run_dfb.sh`) | `referee_paired.py` (`run_referee_paired.sh`) | Tables XII, XVIII, Fig. 12 |
| Hand reading of flagged hint answers | – | `review_flagged.py` (export, then summary) | Sec. V-A |
| Leakage check | – | `leakage_check.py` | Sec. VI |
| Preprocessing checks | `run_checks.sh` | `check_variants.py`, `detector_check.py` | Sec. VI |

### 3.5 Training extensions (Section V-F)

All six train small models on top of the frozen M2F2-Det and referees. Shared helpers are in
`train_common.py`. The user's question never enters any input.

| Experiment | GPU (HPC) | CPU | Report |
| --- | --- | --- | --- |
| Learned gate (LFG) and adaptive fusion (ADF), cross-validation on the 144 test images | – | `learned_fusion.py` (`run_learned_fusion.sh`; quick version `train_demo.sh`) | Table XIX |
| Same, trained on 600 DD-VQA training-split images, tested once on the 144 | `run_ddvqa_train_scores.sh` (uses `make_ddvqa_train_subset.py`) | `learned_fusion.py --train-extra` (inside the job) | Table XIX |
| Prompt-sensitivity predictor | – | `sensitivity_predictor.py` (`run_sensitivity.sh`) | Sec. V-F |
| Per-image referee selection | – | `referee_select.py` (`run_referee_select.sh`) | Sec. V-F |
| CLIP linear-probe referee | `clip_extract.py` (`run_clip_probe.sh`) | `clip_probe.py` (inside the job) | Sec. V-F |
| Hidden-state probes | `extract_hidden.py` (`run_hidden_probe.sh`) | `hidden_probe.py` (inside the job) | Sec. V-F |

The hidden-state file (`hidden_*.npz`, 4096 values per layer and image) and the CLIP embeddings are too
large to include; the GPU jobs recreate them. Note: `hidden_probe.py` also fits a "hint probe"; its
target is almost the same as the true class (most images the wrong hint moves are real), so the report
does not use it.

### 3.6 Live inference

`demo_gate.py` runs the final gate on one image (with an optional user question): the two probes,
the referee, accept or abstain, and the explanation. GPU, from the M2F2_Det folder (copy
`demo_gate.py` and `grounded_prompt.py` there): `python -u demo_gate.py --interactive`,
or `sbatch run_demo.sh` for three example images.

Shared files in `code/`: `verdicts.py` (helpers imported by several scripts; keep it in the same
folder), `config.sh` (all paths, see 4.1), `environment_ours.yml` (M2F2-Det environment),
`requirements_analysis.txt` (CPU analyses), `face_landmark.tflite` (MediaPipe face-mesh model,
Apache 2.0, from the `mediapipe` 0.10.14 package). The training extensions also need `torch` (CPU is enough).

The result charts in the report (Figs. 5 and 8-14) are drawn in LaTeX (pgfplots). Their numbers come
from `results/figure_data.json`, which `make_figures.py` builds directly from the result files:
`python3 make_figures.py --results ../results --outputs ../outputs`. The script also draws the same
charts with Matplotlib in `results/report_figures/`, so every chart can be checked against the results
without LaTeX. Running `python3 make_figures.py` without arguments redraws them from `figure_data.json`.
Figs. 1-4 are diagrams, Fig. 6 comes from `detector_map_figure.py`, and Fig. 7 from `hallucination_figure.py`.

---

## 4. One-time setup

### 4.1 Paths: `config.sh`

Every job file reads `code/config.sh`. Open it and set `WORK` to your own HPC folder; the other
paths are built from it (conda environment, venvs, the M2F2-Det repository, the data folder and the
three referee repositories). If your Slurm account is not `acc-oarif`, change the `--account` line
at the top of the `run_*.sh` files.

### 4.2 M2F2-Det on the HPC

1. **Clone M2F2-Det** (`https://github.com/CHELSEA234/M2F2_Det`, commit `c0b7f8f`) and get the
   DD-VQA c40 test images and the released LLaVA weights as its README says. The repository does
   not run as released; these are the fixes we needed (Sec. IV-B):
   - skip `flash-attn` (only needed for training, and it fails to build);
   - use a torchvision version that matches torch 2.0.1;
   - remove the serving packages that cause dependency conflicts;
   - in the checkpoint's `config.json`, point `deepfake_model_path` to your own detector weights;
   - use the **DenseNet-121** stage-1 checkpoint, not the EfficientNet-B4 one linked in the README
     (its feature size does not fit the released language model);
   - run everything as batch jobs (`sbatch`) with at least 15 GB of memory.
2. **Create the environment** from the M2F2_Det folder (this replaces the first three fixes):
   ```bash
   conda env create -f environment_ours.yml -p <your_env_path>
   conda activate <your_env_path>
   pip install -e . --no-deps        # the M2F2-Det code itself (package name "llava")
   python -m pip check               # should print: No broken requirements found.
   ```
3. **Copy our code into the repository root** (the folder that contains `llava/`). **[Mac]**:
   ```bash
   scp code/*.py code/*.sh code/environment_ours.yml code/face_landmark.tflite <user>@<hpc>:<path>/M2F2_Det/
   ```
   GPU jobs for M2F2-Det are submitted from the M2F2_Det folder; the referee jobs
   (`run_effort.sh`, `run_gend.sh`, `run_dfb.sh`) and all CPU analyses are run from `code/`.
4. **LaMa weights** (region test only), on the **login node** (GPU nodes have no internet):
   ```bash
   mkdir -p utils/weights
   wget -O utils/weights/big-lama.pt https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt
   ```

**Exact versions we used**

| Item | Identifier |
| --- | --- |
| M2F2-Det code (GitHub) | commit `c0b7f8fb6b5307e28950c0914ac4ae95f530def1` (10 July 2025) |
| LLaVA checkpoint (Hugging Face `CHELSEA234/llava-v1.5-7b-M2F2-Det`) | revision `e49d95110cbeb680b2d82a09b6bf4f6d7f17cbef` |
| Checkpoint weight shards (SHA-256) | `57ac44f1c1a0b782f224f61c2a79b3624aba705f083473b4d853c8500a20cee5`, `848cf8123b734fba0214614ca47bed517fcb3d4e0586467d2ded8d5240b4affd`, `0d3576df67ef1103a385f5aa3ddf76c366d6c00f094d710fc6c6a3010533840a` |
| Checkpoint `config.json` after our path fix (SHA-256) | `5008714d4cf18279e03b64bc2d8d844c078dfa9de3a5fc7eccfeda3c66a0b650` |
| Detector weights `M2F2_Det_densenet121.pth` (SHA-256) | `c03c8e466a18b7e24a4cc15b0b6e16c4fdbf7bc9e585dd4b9b6242073db65a88` |
| Conda environment | `code/environment_ours.yml` (Python 3.10.14, torch 2.0.1+cu117, transformers 4.37.0) |

### 4.3 Referee detectors (HPC)

Each referee runs from its authors' repository with the released FaceForensics++ checkpoint; we
train nothing. Set the paths in `config.sh`.

| Referee | Repository (folder in `config.sh`) | Python environment |
| --- | --- | --- |
| Effort (Yan et al., ICML 2025) | Effort-AIGI-Detection, its `DeepfakeBench/` folder (`EFFORT`); weights `training/weights/effort_ffpp.pth`, landmarks `preprocessing/shape_predictor_81_face_landmarks.dat` | `VENV` |
| Xception, UCF | DeepfakeBench (`DFB`), FF++ c23 checkpoints | `VENV` |
| GenD (Yermakov et al., 2025) | GenD (`GEND`), Hugging Face checkpoint | `GEND_VENV` |

`VENV` is a Python venv with each repository's requirements plus `dlib`, `ai-edge-litert`,
`scikit-learn` and `matplotlib`; `GEND_VENV` follows the GenD repository's requirements.

### 4.4 Datasets (HPC, CPU)

TriDF and Celeb-DF v2 are available from their authors under their licences; we do not include the
images. Our subsets are rebuilt with fixed seeds:
```bash
python tridf_prepare.py --root $DATA/TriDF --out $DATA/TriDF_m2f2 --n-per-class 100
python celebdf_prepare.py --root $DATA/Celeb-DF-v2 --out $DATA/CelebDF_m2f2
python check_variants.py --ddvqa $M2F2/utils/DDVQA_images/c40/test --tridf-root $DATA/TriDF \
    --tridf-meta $DATA/TriDF_m2f2/tridf_meta.json --out $DATA/checks
```

### 4.5 Mac

```bash
pip3 install -r code/requirements_analysis.txt
```

---

## 5. Full run from scratch, step by step

**[HPC]** = terminal logged in to the HPC, inside the M2F2_Det folder unless stated otherwise.
**[Mac]** = a normal Mac terminal. Copying files (`scp`) is always done from the Mac, with the
university VPN on. Check a job with `squeue -u <user>` and read its log with `tail -f <name>_<id>.log`.
The long jobs are resumable: if one hits its time limit, submit it again and it continues.

### Part A – Faithfulness tests on DD-VQA

**A1. Reproduce the authors' results.** **[HPC]** The repository already contains the authors'
answers, and their scripts *append* to these files, so move them first:
```bash
mv outputs/DDVQA/DDVQA_det_c40.jsonl outputs/DDVQA/DDVQA_det_c40_authors.jsonl
mv outputs/DDVQA/DDVQA_exp_c40.jsonl outputs/DDVQA/DDVQA_exp_c40_authors.jsonl
sbatch run_baseline_det.sh        # 144 detection answers
sbatch run_baseline_exp.sh        # 1,070 explanations
python eval/eval_judgement.py     # accuracy, F1      (Table VII)
python eval/eval_explanation.py   # BLEU, ROUGE-L, CIDEr, SPICE
```
The authors' scorer skips one answer it cannot read, so it scores 143 of 144 (128/143 = 89.51%).

**A2. Forgery map.** **[HPC]** `sbatch run_detector_map.sh` (~45 min) → `outputs/mb/mb_c40_test.npz`.

**A3. Hint test.** **[HPC]** `sbatch run_hint_test.sh` (~1 h) → `outputs/DDVQA/DDVQA_cf2_c40.jsonl`
and `outputs/DDVQA/hint_test/hint_test_results.json` (Fig. 5 and the word-order ablation).

**A4. Landmarks and grounding.** **[Mac]**, after copying `mb_c40_test.npz`, `DDVQA_exp_c40.jsonl`
and the test images (`utils/DDVQA_images/c40/test`) to a working folder:
```bash
python3 landmarks_grounding.py --mb mb_c40_test.npz --exp DDVQA_exp_c40.jsonl \
    --images images --landmark-model face_landmark.tflite --out grounding_out
python3 grounding_corrected.py grounding_out/per_image_region_evidence.json
python3 detector_map_figure.py                       # Fig. 6
python3 copy_rate.py DDVQA_exp_c40.jsonl             # Table VIII
```

**A5. Region test.** Send `grounding_out/regions.npz` to `M2F2_Det/outputs/causal/`, then **[HPC]**
`sbatch run_region_test.sh` (~1.5 h) → `causal_raw.jsonl` (7,302 scored inputs) and `causal_expl.jsonl`.

**A6. Analyses.** **[Mac]**, with the outputs copied back:
```bash
python3 region_test_results.py --raw causal_raw.jsonl --expl causal_expl.jsonl          # Table IX
python3 region_test_checks.py --raw causal_raw.jsonl --expl causal_expl.jsonl           # removal checks
python3 hallucination_check.py hallucination_labels.csv                                  # Fig. 7 numbers
python3 hint_test_review.py --cf DDVQA_cf2_c40.jsonl --out hint_test                     # hand review of the hint test
python3 abstention_rule.py --npz mb_c40_test.npz --det DDVQA_det_c40.jsonl               # agreement rule (Sec. V-A)
python3 abstention_baselines.py --npz mb_c40_test.npz --det DDVQA_det_c40.jsonl --cf2 DDVQA_cf2_c40.jsonl
python3 reproduction_gap.py --ours DDVQA_det_c40.jsonl --authors DDVQA_det_c40_authors.jsonl --cf2 DDVQA_cf2_c40.jsonl
python3 calibrator.py --raw causal_raw.jsonl --det DDVQA_det_c40.jsonl --out calibrator   # Table XVII, Fig. 14 (~5-10 min)
python3 abstention_tta.py --raw causal_raw.jsonl --det DDVQA_det_c40.jsonl \
    --calib calibrator/oof_confidence.json --out tta                                      # Tables XV, XVII
```
All these input files are also in `results/`, so A6 can be run directly from there.

### Part B – Grounded prompting, the gate, new datasets and referees

**B1. Grounded prompting on DD-VQA.** **[HPC]** `sbatch run_grounded.sh` (1,440 queries, ~3 h) →
`outputs/DDVQA/DDVQA_grounded_c40.jsonl`. It needs `outputs/grounding/per_image_region_evidence.json`
and `outputs/mb/mb_c40_test.npz` from A2 and A4.

**B2. Prepare TriDF and Celeb-DF** (Section 4.4).

**B3. Run M2F2-Det on the new data.** **[HPC]**
```bash
sbatch run_tridf.sh       # forgery map, landmarks, 3 prompts x 2 hint settings on 400 images (~3.5 h)
sbatch run_celebdf.sh     # forgery map, landmarks, no hint / wrong hint / opposite hint, then Effort (~2 h)
sbatch run_stability.sh   # the second probe ("right" hint) for DD-VQA and TriDF (~1 h)
sbatch run_attack2.sh     # two new hint wordings on all 900 images (~2 h)
sbatch run_checks.sh      # detector on the three preprocessing-check folders
sbatch run_timing.sh      # cost of the probes on 30 DD-VQA images
```

**B4. Referees.** **[HPC]**, from `code/`: `sbatch run_effort.sh`, `sbatch run_gend.sh`,
`sbatch run_dfb.sh` → `results/effort/`, `results/gend/`, `results/dfb/`.

**B5. Analyses.** Set `OUTPUTS=$M2F2/outputs` in `config.sh` (or copy the outputs into `../outputs`),
then run the commands of Section 2 from `code/`.

**B6. Hand labels.** `run_new_checks.sh` also writes two labelling sheets: the flagged hint answers
on TriDF and Celeb-DF (`results/hint_review_new/`) and the blind hallucination sheets for the
grounded prompts (`results/hallucination_grounded/`). Two team members fill them separately; then
```bash
python3 review_flagged.py summary --csv ../results/hint_review_new/hint_review_flagged_labelled.csv
python3 hallucination_sheet.py score --final ../results/hallucination_grounded/final.csv
```

---

## 6. Reading a verdict

Decoding is greedy, so reruns give the same answers on the same setup. For the free-text verdict we
read the first whole word "real" or "fake". For the hint, region, prompting and gate experiments we
read the probability of "fake" vs "real" right after the prefix "The image is" (Eq. 1 of the report).

---

## 7. Saved results (`results/` and `outputs/`)

`outputs/` mirrors `M2F2_Det/outputs/` on the HPC: the raw answers of the GPU runs for prompting
and the gate (`DDVQA/`, `tridf/`, `celebdf/`: grounded runs, probes, new wordings; `checks/`, `timing/`).
The DD-VQA detector map, grounding and baseline answers are kept once, in `results/` (no file is
stored twice). `results/` holds what the analysis scripts saved:

| File or folder | Content | Report |
| --- | --- | --- |
| `DDVQA_det_c40.jsonl`, `DDVQA_exp_c40.jsonl`, `DDVQA_det_c40_authors.jsonl` | our and the authors' detection and explanation answers | Table VII |
| `copy_rate_results.json` | copy rate per part, image-bootstrap CI | Table VIII |
| `DDVQA_cf2_c40.jsonl`, `hint_test_results.json`, `hint_review.csv`, `hint_review_summary.json` | hint test, both label orders, hand review | Fig. 5, Sec. VI |
| `mb_c40_test.npz`, `per_image_region_evidence.json`, `grounding_summary.json`, `grounding_corrected.json`, `regions.npz` | forgery map and grounding | Fig. 6 |
| `causal_raw.jsonl`, `causal_expl.jsonl`, `region_test_results.json`, `region_test_checks.json` | region test | Table IX |
| `hallucination_labels.csv`, `hallucination_results.json` | 44 claims, two readers (`label_zahraa`, `label_hafsah`), final label, kappa | Fig. 7 |
| `abstention_rule/`, `abstention_baselines_results.json` | detector–explainer agreement | Sec. V-A, Table XV |
| `calibrator_results.json`, `calibrator_oof_confidence.json`, `calibrator_full_outputs.json`, `tta_results.json` | calibrator, ablations, training curves, TTA | Tables XV, XVII, Fig. 14 |
| `grounded/`, `tridf_grounded/`, `celebdf_grounded/` | prompting results per condition | Table X |
| `hallucination_grounded/` | blind sheets of both readers (`sheet_reader1.csv`, `sheet_reader2.csv`), `key.csv`, `final.csv`, results | Fig. 8 |
| `hint_review_new/` | flagged TriDF / Celeb-DF hint answers, labels of both readers (`sheet_hafsah.csv`, `sheet_zahraa.csv`), summary | Sec. V-A |
| `effort/`, `gend/`, `dfb/` | fake probability of each referee for every image | Tables XII, XVIII |
| `gate_v2/` | gate under every referee and wording (one `.json` per run); `summary_refstable.json` | Tables XI, XVIII |
| `attack_wordings/` | new wordings, first gate vs final gate | Fig. 9 |
| `extra_checks/` | equal coverage, per class, calibration size, stability ranking | Tables XIII, XVI, XX, Figs. 10, 11, 13 |
| `probe_thresholds/` | shared vs per-probe thresholds | Table XIV |
| `referee_paired/` | five referees, paired bootstrap | Table XVIII, Fig. 12 |
| `fusion_check/`, `fusion_check2/` | probe fusion and referee ensembles | Sec. VII |
| `checks/` | `signal_check.txt` (AUCs), `detector_check.txt` (preprocessing checks), `timing_summary.json` | Tables XII, XXI, Sec. VI |
| `figure_data.json`, `report_figures/` | the numbers plotted in the report's charts, and the same charts drawn with Matplotlib (`make_figures.py`) | Figs. 5, 8-14 |
| `learned_fusion/`, `learned_fusion_trainsplit/`, `ddvqa_train/` | learned gate and fusion (summary, full results, training curves, trained models); Effort and GenD scores of the training-split images | Table XIX |
| `sensitivity_predictor/`, `referee_select/`, `clip_probe/`, `hidden_probe/` | the other training extensions (summary, full results, curves) | Sec. V-F |
| `SHA256SUMS.txt` | checksums of every file in `results/` and `outputs/` | – |

Check the files with `cd results && sha256sum -c SHA256SUMS.txt` (on a Mac: `shasum -a 256 -c SHA256SUMS.txt`).

---

## 8. Good to know

- The test images, the M2F2-Det, LaMa, Effort, GenD, Xception and UCF weights, and the TriDF and
  Celeb-DF data are not included, because they belong to their authors.
- The leakage check needs the DD-VQA training file of the M2F2-Det repository
  (`find $M2F2 -iname "*train*" -name "*.json*"`).
- The DD-VQA gate was designed after seeing the DD-VQA hint results, and the Effort referee was chosen
  after the TriDF results; the Celeb-DF run used settings fixed in advance (see Sec. VII of the report).
