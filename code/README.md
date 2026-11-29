# Can We Trust Deepfake Explanations? A Faithfulness Audit of M2F2-Det

MLR 512 Advanced Computer Vision, American University of Sharjah, Fall 2026.
Alreem Alghfeli, Al Zahraa Altayasinah, Hafsa Al-Zubaidi.

We take the released M2F2-Det model (Guo et al., CVPR 2025) and test whether its written
explanations match what really drives its real/fake answers. M2F2-Det stays frozen: every test
only changes the model's input (the question or the image) and reads its output. The only model
we train is a small, separate correctness calibrator on top of its outputs (`calibrator.py`).

---

## 1. What is in this folder

```
M2F2Det_faithfulness_project/
├── README.md                          <- this file
├── M2F2Det_faithfulness_report.pdf    <- the final report
├── paper/                             <- LaTeX source of the report
│   ├── main.tex
│   ├── figures/                       <- all images used in the report
│   └── bibtex/bib/                    <- references (refs.bib) + IEEE abbreviations
├── code/                              <- all our scripts (list in section 2)
├── results/                           <- our saved outputs (list in section 5)
└── demo/                              <- the demo page (open M2F2Det_demo.html in a browser,
                                          works offline) and our demo script with Q&A
```

To rebuild the PDF: open `paper/` and compile `main.tex` with pdflatex + bibtex
(or upload the `paper/` folder to Overleaf and press Recompile).

---

## 2. The scripts, grouped by test

There are two kinds of scripts:

- **GPU scripts** need the model, so they run on the **HPC**. Each has a matching job file
  `run_*.sh` that you submit with `sbatch`.
- **Analysis scripts** only read saved outputs, so they run on **your Mac** (no GPU needed).

| Test in the report | GPU script (HPC) | Analysis script (Mac) | Report section |
| --- | --- | --- | --- |
| Reproduction | authors' `stage_3_inference_det.sh`, `stage_3_inference_exp.sh` (step 1) | `reproduction_gap.py` | VI-A, Table II |
| Detector map M_b | `detector_map_extract.py` (job `run_detector_map.sh`) | `detector_map_analyze.py`, `detector_map_figure.py` | VI-B, Fig. 4 |
| Face landmarks + grounding | – | `landmarks_grounding.py` (+ `face_landmark.tflite`) | III, IV-B, Fig. 1 |
| Copy rate | – | `copy_rate.py`, `example_figure.py` | VI-C, Table III, Fig. 5 |
| Suggested-answer (hint) test | `hint_test.py` + `hint_test_score.py` (job `run_hint_test.sh`) | – | VI-D, Table IV, Fig. 6 |
| Hint test, first version (ablation only) | `extra/hint_test_v1.py` + `extra/hint_test_v1_score.py` (job `extra/run_hint_test_v1.sh`) | – | VII, Table IX |
| Region-removal test | `region_test.py` (job `run_region_test.sh`) | `region_test_checks.py`, `region_test_results.py` | VI-E, Table V, Fig. 3, 7 |
| Hallucination check | – | `hallucination_check.py` (+ `hallucination_labels.csv`) | VI-F, Fig. 8 |
| Detector vs LLM, abstention | – | `abstention_rule.py` (Table VI, Fig. 10), `abstention_baselines.py` (Table VII, Fig. 9) | VI-G |
| Trained calibrator: when to trust the answer (Kamath et al., ACL 2020), with augmentation | – | `calibrator.py` | VI-H, Table VIII, Fig. 11 |
| Second baseline: test-time augmentation (Ayhan & Berens, MIDL 2018) | – | `abstention_tta.py` | VI-H, Table VIII |

Other files in `code/`:
- `verdicts.py`: shared helpers (reading a real/fake verdict from text, the risk–coverage curve).
  Several scripts import it, so keep it in the same folder as them.
- `config.sh`: the only file with paths for the GPU jobs (see 3.1, step 3).
- `run_baseline_det.sh`, `run_baseline_exp.sh`: GPU jobs for the authors' own detection and
  explanation runs (step 1); `check_outputs.py` checks every output file for duplicates and gaps.
- `hint_test_review.py`, `grounding_corrected.py`: the per-answer hint review and the grounding
  numbers corrected for region bias.
- `extra/`: the first version of the hint test and the notebook we used while building it. They are
  only needed for one ablation row (Table IX) and are kept for reference.

---

## 3. One-time setup

### 3.1 On the HPC

1. **Get M2F2-Det and its weights.** Clone `https://github.com/CHELSEA234/M2F2_Det` (we used
   commit `c0b7f8fb6b5307e28950c0914ac4ae95f530def1`, 10 July 2025: `git checkout c0b7f8f`) and set it
   up as its README says (conda environment: Python 3.10, torch 2.0.1, transformers 4.37.0),
   including the DD-VQA c40 test images and the released LLaVA weights.
   The repository does not run as released. These are the six fixes we needed
   (also listed in Section VI-A of the report):
   - skip `flash-attn` (only needed for training, and it fails to build);
   - change the torchvision version so it matches torch 2.0.1;
   - remove the serving packages that cause dependency conflicts;
   - in the model config, replace the hard-coded detector path with your own path;
   - use the **DenseNet-121** stage-1 checkpoint, not the EfficientNet-B4 one linked in the
     README (its feature size does not fit the released LLM);
   - run everything as batch jobs (`sbatch`) with at least 15 GB of memory.

2. **Copy our scripts into the repository root** (the folder that contains `llava/`).
   On your Mac:
   ```bash
   scp code/*.py code/*.sh code/environment_ours.yml <your_user>@<hpc_address>:<path_to>/M2F2_Det/
   ```

3. **Set your paths once, in `config.sh`.** It has two lines: your conda environment and your
   Hugging Face cache folder. All job files read it, so nothing else needs editing. Always submit
   the jobs from the M2F2_Det folder; each job writes its log there as `<job name>_<job id>.log`.
   If your Slurm account is not `acc-oarif`, change the `--account` line at the top of the
   `run_*.sh` files.

4. **Download the LaMa inpainting weights** (only needed for the region test). Do this on the
   **login node**, because the GPU nodes have no internet:
   ```bash
   mkdir -p utils/weights
   wget -O utils/weights/big-lama.pt https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt
   ```

### Exact versions we used

| Item | Identifier |
| --- | --- |
| M2F2-Det code (GitHub) | commit `c0b7f8fb6b5307e28950c0914ac4ae95f530def1` (10 July 2025) |
| LLaVA checkpoint (Hugging Face `CHELSEA234/llava-v1.5-7b-M2F2-Det`) | revision `e49d95110cbeb680b2d82a09b6bf4f6d7f17cbef` |
| Checkpoint weight shards (SHA-256) | `57ac44f1c1a0b782f224f61c2a79b3624aba705f083473b4d853c8500a20cee5` (1 of 3), `848cf8123b734fba0214614ca47bed517fcb3d4e0586467d2ded8d5240b4affd` (2 of 3), `0d3576df67ef1103a385f5aa3ddf76c366d6c00f094d710fc6c6a3010533840a` (3 of 3) |
| Checkpoint `config.json` after our path fix (SHA-256) | `5008714d4cf18279e03b64bc2d8d844c078dfa9de3a5fc7eccfeda3c66a0b650` |
| Detector weights `utils/weights/M2F2_Det_densenet121.pth` (SHA-256) | `c03c8e466a18b7e24a4cc15b0b6e16c4fdbf7bc9e585dd4b9b6242073db65a88` (1,746,516,726 bytes) |
| Conda environment | `code/environment_ours.yml`: our working environment (Python 3.10.14, torch 2.0.1+cu117, torchvision 0.15.2+cu117, transformers 4.37.0, Pillow 11.1.0, scikit-learn 1.2.2; no flash-attn), with three edits so it installs cleanly, listed at the top of the file |

To recreate the environment on a Linux GPU machine, from the M2F2_Det folder (the file already
points pip to the PyTorch index for the CUDA 11.7 builds of torch):
```bash
conda env create -f environment_ours.yml -p <your_env_path>
conda activate <your_env_path>
pip install -e . --no-deps        # the M2F2-Det code itself (package name "llava")
python -m pip check               # should print: No broken requirements found.
```
This replaces fixes 1-3 in the list above (flash-attn, torchvision version, serving packages).
We tested that all pins install together in a clean Python 3.10 environment and that `pip check`
passes after installing the repository, and that the model code imports. We did not rerun the
GPU experiments in that fresh environment.

The only change we made to the checkpoint is in its `config.json`: `deepfake_model_path` points to
our copy of `M2F2_Det_densenet121.pth` (set this to your own path).

### 3.2 On your Mac

```bash
pip3 install numpy scipy matplotlib pillow ai-edge-litert scikit-learn
```
`landmarks_grounding.py` finds 468 points on each face (eyes, eyebrows, nose, mouth) with Google's
MediaPipe face-mesh model. The model file `face_landmark.tflite` is already included in
`code/` (taken from the `mediapipe` 0.10.14 Python package, Apache 2.0 license), so there is
nothing to download. Just keep it in the same folder as `landmarks_grounding.py`.

Make one working folder on the Mac, for example `~/Downloads/mb`, and put the analysis scripts
there. All the output files you copy from the HPC go into the same folder.

---

## 4. Running everything, step by step

In every step, **[HPC]** means type it in the terminal where you are logged in to the HPC
(inside the M2F2_Det folder), and **[Mac]** means type it in a normal Mac terminal.
Copying files (`scp`) is **always done from the Mac terminal**, and the university VPN must
be on.

On our cluster, loading the model took about an hour in an interactive session with little
memory and a few minutes in a batch job with 15 GB, so always use the `run_*.sh` jobs.
`run_hint_test.sh` and `run_region_test.sh` are resumable: if a job hits its time limit, submit
it again and it continues where it stopped. `run_detector_map.sh` starts again from the
beginning. After any rerun, check that the outputs have no duplicate rows with
`python check_outputs.py --raw outputs/causal/causal_raw.jsonl` (or `--det`, `--exp`).
Check a job with `squeue -u <your_user>` and read its log with
`tail -f <log file>`.

### Step 1 – Reproduce the authors' results
These are the authors' own commands, from the M2F2-Det README
(https://github.com/CHELSEA234/M2F2_Det).

**[HPC]**, inside the M2F2_Det folder:

1. Set up the environment (once), with our tested file instead of the authors' `environment.yml`
   (see "Exact versions we used" above):
   ```bash
   conda env create -f environment_ours.yml -p <your_env_path>
   conda activate <your_env_path>
   pip install -e . --no-deps
   ```
2. Get the model weights (once). Run this on the **login node**, because it needs internet:
   ```bash
   cd checkpoints
   git lfs clone https://huggingface.co/CHELSEA234/llava-v1.5-7b-M2F2-Det
   cd ..
   ```
   Also download the CLIP image encoder into `utils/weights`, as the README says.
3. Unzip the test images (once):
   ```bash
   cd utils/DDVQA_images && unzip c40.zip && cd ../..
   ```
4. **Move** the authors' own output files out of the way before running. The repository already
   contains the answers the authors got (`outputs/DDVQA/DDVQA_det_c40.jsonl` and
   `DDVQA_exp_c40.jsonl`); these are the "Authors' outputs" column of Table II. The authors'
   scripts *append* to these files, so if you only copied them, your answers would be added
   below theirs. Use `mv`, not `cp`:
   ```bash
   mv outputs/DDVQA/DDVQA_det_c40.jsonl outputs/DDVQA/DDVQA_det_c40_authors.jsonl
   mv outputs/DDVQA/DDVQA_exp_c40.jsonl outputs/DDVQA/DDVQA_exp_c40_authors.jsonl
   ```
5. Run detection (real/fake answers) and explanation as GPU jobs. Our two job files run the
   authors' Python scripts directly, because their `stage_3_inference_*.sh` files activate a
   conda environment by name and fix the GPU number (`CUDA_VISIBLE_DEVICES=1` for the
   explanation run), which fails on a one-GPU Slurm allocation:
   ```bash
   sbatch run_baseline_det.sh     # writes outputs/DDVQA/DDVQA_det_c40.jsonl, then checks 144 images
   sbatch run_baseline_exp.sh     # writes outputs/DDVQA/DDVQA_exp_c40.jsonl, then checks 1,070 records
   ```
   Both jobs stop with a message if the output file already exists.
6. Score them (accuracy/F1, then BLEU, ROUGE-L, CIDEr, SPICE):
   ```bash
   python eval/eval_judgement.py
   python eval/eval_explanation.py
   ```
   These are the numbers in Table II of our report. The authors' scorer skips answers it
   cannot read, so for our run it scores 143 of 144 answers (128/143 = 89.51%).

### Step 2 – Detector map M_b (GPU, ~45 min)
**[HPC]**
```bash
sbatch run_detector_map.sh
```
Output: `outputs/mb/mb_c40_test.npz` (the 24x24 map and the detector probability for all
144 images).

### Step 3 – Hint test (GPU, ~1 h)
**[HPC]**
```bash
sbatch run_hint_test.sh
```
Output: `outputs/DDVQA/DDVQA_cf2_c40.jsonl` (864 answers) and `outputs/DDVQA/hint_test/`
(`hint_test_results.json`, `hint_test.png`).

*(Optional, ablation only: copy the files in `extra/` into the M2F2_Det folder, then `sbatch run_hint_test_v1.sh`, about 3-4 h. It runs the first version of the
test that breaks down, reported in Table IX.)*

### Step 4 – Copy the outputs to your Mac
**[Mac]**
```bash
cd ~/Downloads/mb
scp <your_user>@<hpc_address>:<path_to>/M2F2_Det/outputs/mb/mb_c40_test.npz .
scp <your_user>@<hpc_address>:<path_to>/M2F2_Det/outputs/DDVQA/DDVQA_det_c40.jsonl .
scp <your_user>@<hpc_address>:<path_to>/M2F2_Det/outputs/DDVQA/DDVQA_exp_c40.jsonl .
scp <your_user>@<hpc_address>:<path_to>/M2F2_Det/outputs/DDVQA/DDVQA_cf2_c40.jsonl .
scp -r <your_user>@<hpc_address>:<path_to>/M2F2_Det/utils/DDVQA_images/c40/test images
```
Also copy `DDVQA_det_c40_authors.jsonl` from step 1.

### Step 5 – Detector map, landmarks, grounding, copy rate
**[Mac]**, inside `~/Downloads/mb`:
```bash
python3 detector_map_analyze.py mb_c40_test.npz          # real vs fake AUC of the map
python3 detector_map_figure.py                       # Fig. 4 (overlays_v2/grid.png)
python3 landmarks_grounding.py --mb mb_c40_test.npz --exp DDVQA_exp_c40.jsonl \
    --images images --landmark-model face_landmark.tflite --out grounding_out
python3 copy_rate.py DDVQA_exp_c40.jsonl        # Table III
python3 example_figure.py 0_314_347            # Fig. 5
```
`landmarks_grounding.py` also writes `grounding_out/regions.npz` (the landmarks of every face), which the
region test in step 6 needs.

### Step 6 – Region-removal test (GPU, ~1.5 h)
First send the landmarks to the HPC. **[Mac]**:
```bash
ssh <your_user>@<hpc_address> "mkdir -p <path_to>/M2F2_Det/outputs/causal"
scp grounding_out/regions.npz <your_user>@<hpc_address>:<path_to>/M2F2_Det/outputs/causal/
```
Then **[HPC]**:
```bash
ls utils/weights/big-lama.pt outputs/causal/regions.npz   # both must exist
sbatch run_region_test.sh
```
Output in `outputs/causal/`: `causal_raw.jsonl` (7,302 scored images), `causal_expl.jsonl`
(the model's label-free explanations) and `examples/` (edited images).
Copy them back. **[Mac]**:
```bash
scp <your_user>@<hpc_address>:<path_to>/M2F2_Det/outputs/causal/causal_*.jsonl .
scp -r <your_user>@<hpc_address>:<path_to>/M2F2_Det/outputs/causal/examples .
```

### Step 7 – All remaining analyses
**[Mac]**, inside `~/Downloads/mb`:
```bash
python3 region_test_checks.py --raw causal_raw.jsonl --expl causal_expl.jsonl          # removal checks
python3 region_test_results.py --raw causal_raw.jsonl --expl causal_expl.jsonl    # Table V, Fig. 7
python3 hallucination_check.py hallucination_labels.csv                        # Sec. VI-F, rater agreement and rates
python3 hint_test_review.py --cf DDVQA_cf2_c40.jsonl --out hint_test           # per-answer review of the hint test
python3 grounding_corrected.py grounding_out/per_image_region_evidence.json    # raw and corrected grounding
python3 copy_rate.py DDVQA_exp_c40.jsonl                                       # Table III, with image-bootstrap CI
python3 abstention_rule.py --npz mb_c40_test.npz --det DDVQA_det_c40.jsonl      # Table VI, Fig. 10
python3 abstention_baselines.py --npz mb_c40_test.npz --det DDVQA_det_c40.jsonl --cf2 DDVQA_cf2_c40.jsonl   # Table VII, Fig. 9
python3 reproduction_gap.py --ours DDVQA_det_c40.jsonl --authors DDVQA_det_c40_authors.jsonl --cf2 DDVQA_cf2_c40.jsonl  # Sec. VI-A
python3 calibrator.py --raw causal_raw.jsonl --det DDVQA_det_c40.jsonl --out calibrator       # trained calibrator, ~5-10 min
python3 abstention_tta.py --raw causal_raw.jsonl --det DDVQA_det_c40.jsonl --calib calibrator/oof_confidence.json --out tta   # TTA baseline, seconds
```
Each script prints its numbers and saves a `.json` (and a figure where there is one).
`reproduction_gap.py` only prints. Fig. 2 (architecture with our additions), Fig. 3 (removal
methods), Fig. 7 and Fig. 11 were assembled from these outputs for the paper: Fig. 3 from the
example images saved by `region_test.py`, Fig. 7 from `region_test_results.json`, and Fig. 11
by placing the two figures written by `calibrator.py` side by side.

---

## 5. Our saved results (`results/` folder)

If you only want to check our numbers, you do not need to run anything on the GPU. These are
the outputs we got:

| File | What it contains | Used in |
| --- | --- | --- |
| `hint_test_results.json` | hint test: accuracy, flips, acknowledgments | Table IV, Fig. 6 |
| `cf_results_v1_format_ablation.json` | first hint test (the one that breaks down) | Table IX |
| `region_test_results.json` | region test in log-odds, with confidence intervals | Table V, Fig. 7 |
| `causal_expl.jsonl` | the model's explanations without the label in the question | Sec. VI-F |
| `hallucination_labels.csv`, `hallucination_results.json` | one row per claim (bangs or facial hair) and the claim sentence; two independent labels by team members (`label_zahraa`, `label_hafsah`), `final_label` where they disagreed; summary with agreement (Cohen's kappa) | Sec. VI-F, Fig. 8 |
| `hint_review.csv`, `hint_review_summary.json` | hint test, one row per image: both verdict readings, answer and explanation under the wrong hint, automatic and manual acknowledgment decisions | Sec. VI-D |
| `copy_rate_results.json` | copy rate per part, with image-bootstrap CI | Table III |
| `grounding_corrected.json`, `per_image_region_evidence.json`, `grounding_summary.json` | grounding test, raw and standardised against real faces | Sec. VI-B |
| `region_test_checks.json` | removal checks (feature similarity, edit effects) | Sec. VI-E |
| `calibrator_full_outputs.json` | per-repeat calibrator scores, fold ids, source-video groups, training-curve data | Table VIII, Fig. 11 |
| **Raw model outputs:** `DDVQA_det_c40.jsonl`, `DDVQA_exp_c40.jsonl`, `DDVQA_cf2_c40.jsonl`, `causal_raw.jsonl`, `causal_expl.jsonl`, `mb_c40_test.npz`, `regions.npz` | our own runs, the inputs of every analysis script | all |
| `abstention_baselines_results.json` | abstention: AURC for the four rankings | Table VII, Fig. 9 |
| `calibrator_results.json`, `calibrator_oof_confidence.json` | trained calibrator: baselines, ablations, confidence intervals, feature importance; per-image confidence | Table VIII, Fig. 11 |
| `tta_results.json` | test-time augmentation baseline, compared with MaxProb, the rule and the calibrator | Table VIII |
| `DDVQA_det_c40_authors.jsonl` | the authors' own saved detection answers (from their repository's outputs), compared with ours | Sec. VI-A, Table II |

---

## 6. Good to know

- Decoding is greedy (no randomness), as in the authors' scripts, so reruns give the same
  answers on the same setup.
- Answers are read as "real" or "fake" from the first whole word. In the hint and region tests
  we instead read the probability of "fake" vs "real" right after the words "The image is".
- The test images and model weights are not included here. They belong to their authors;
  download them from the M2F2-Det and LaMa pages linked above.
- We also wrote a version of the region test for hair and beard regions, but we did not run it:
  the hallucination check showed those features are mostly not in the images. It is not
  included.
