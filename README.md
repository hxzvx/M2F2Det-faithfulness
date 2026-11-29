# Faithfulness-Gated Deepfake Detection

**Evaluating and Improving the Reliability of Vision-Language Deepfake Detectors**

Alreem Alghfeli, Al Zahraa Altayasinah, Hafsa Al-Zubaidi
MLR 512 Advanced Computer Vision · American University of Sharjah · Fall 2026

<p align="center">
  <img src="assets/architecture.png" width="900">
</p>
<p align="center"><em>M2F2-Det (Guo et al., CVPR 2025) and the points where we test it.</em></p>

## 1. Project description

Multimodal deepfake detectors such as M2F2-Det return a real/fake verdict together with a written explanation.
An explanation is only useful if it is **faithful**, meaning that it reflects what actually drives the verdict.
We test this for M2F2-Det and find that it is not: the explanations copy the question, follow a suggested answer
without saying so, and describe face features that are not in the image.

Based on these findings we build **Faithfulness-Gated Detection**. The verdict never comes from the user's
question. Instead, the model is asked two fixed questions with opposite suggestions ("I think the image is real" /
"... fake"). A verdict is accepted only if both give the same answer and an image-only detector (the *referee*)
agrees; otherwise the system abstains. M2F2-Det itself is never retrained. On top of it we also train small
models (a learned gate, a fusion network, probes on the hidden states) to see whether learning helps.

We test on DD-VQA (144 images), TriDF (400) and Celeb-DF v2 (356).

### Main results

| | DD-VQA | TriDF | Celeb-DF v2 |
| --- | :---: | :---: | :---: |
| M2F2-Det accuracy, no hint → wrong hint | 88.2 → 61.1 | 51.0 → 27.5 | 52.5 → 30.6 |
| Hint-following answers that admit the hint | 0 / 56 | 1 / 290 | 0 / 247 |
| **Gated accuracy** (coverage), same under every hint wording | **96.8** (43%) | **76.9** (44%) | **79.1** (48%) |
| Real/fake AUC: spoken answer vs. linear probe on the hidden state* | 0.925 / 0.925 | 0.595 / 0.840 | 0.590 / 0.864 |

\*The probe is trained with labels from the same dataset (5-fold cross-validation).

- 82.5% of the examined explanations repeat the example sentence in the question, and 75% of the claims about
  bangs or facial hair describe features that are not visible.
- With labels from the new datasets, a linear probe on M2F2-Det's hidden state reaches AUC 0.84–0.86, while its
  spoken answer is near chance (0.59–0.60).

---

## 2. Repository structure

The code follows the order of the report. Each stage has its own scripts, saved results, a notebook that
reruns the analyses with their outputs, and a short README.

```
M2F2Det-faithfulness/
├── README.md                          this file
├── requirements.txt                   Python packages for all CPU analyses and notebooks
├── environment.yml                    conda environment for running M2F2-Det on a GPU
├── SHA256SUMS.txt                     checksums of all saved results and outputs
├── assets/architecture.png            figure above
│
├── common/                            shared by several stages
│   ├── config.sh                      all paths (the only file to edit)
│   ├── grounded_prompt.py             M2F2-Det prompts, probes and verdict reading (GPU)
│   ├── verdicts.py                    rules for reading "real"/"fake" from an answer
│   └── face_landmark.tflite           MediaPipe face-mesh model (Apache 2.0)
│
├── outputs/                           raw M2F2-Det answers from our GPU runs (input of every analysis)
│   ├── DDVQA/  tridf/  celebdf/        answers per prompt, probe and hint wording
│   ├── checks/                        detector on the preprocessing-check images
│   └── timing/                        cost measurement
│
├── stage1_reproduction/               reproduce the authors' results (Table VII)
│   ├── code/  results/  notebook.ipynb  README.md
├── stage2_faithfulness_tests/         copy rate, hint test, region removal, hallucination, detector vs. explainer
│   ├── code/  results/  notebook.ipynb  README.md
├── stage3_grounded_prompting/         the detector's regions in the prompt, with control prompts
│   ├── code/  results/  notebook.ipynb  README.md
├── stage4_new_datasets_and_referees/  TriDF, Celeb-DF, and the Effort / GenD / Xception / UCF referees
│   ├── code/  results/  notebook.ipynb  README.md
├── stage5_gated_detection/            the gate, new hint wordings, thresholds, baselines, cost, inference
│   ├── code/  results/  notebook.ipynb  README.md
├── stage6_training/                   learned gate and fusion, sensitivity predictor, referee selection,
│   ├── code/  results/  notebook.ipynb  README.md      CLIP probe, hidden-state probe
│
└── figures/                           result charts of the report (Figs. 5, 8-14)
    ├── code/make_figures.py
    └── results/                       figure_data.json and the charts as PDF
```

In every stage, `code/run_*.sh` are job files: the ones with `#SBATCH` lines run on the GPU cluster, the others
run on a laptop. The `*.py` files are the scripts they call.

---

## 3. Installation

### 3.1 Laptop (all analyses and notebooks, no GPU)

Tested with Python 3.13 on macOS.

```bash
git clone https://github.com/hxzvx/M2F2Det-faithfulness.git
cd M2F2Det-faithfulness
pip install -r requirements.txt
pip install jupyter            # only to open the notebooks
```

### 3.2 GPU cluster (only to rerun M2F2-Det or the referees)

We used the AUS HPC (Slurm, one NVIDIA A10G, at least 15 GB of memory).

1. Get M2F2-Det and its weights (links in Section 4) and create the environment from its folder:
   ```bash
   git clone https://github.com/CHELSEA234/M2F2_Det.git && cd M2F2_Det
   git checkout c0b7f8f
   conda env create -f <this repo>/environment.yml -p <your_env_path>
   conda activate <your_env_path>
   pip install -e . --no-deps
   python -m pip check            # should print: No broken requirements found.
   ```
   The released repository does not run as is. `environment.yml` already skips `flash-attn`, fixes the
   torchvision version and removes the conflicting serving packages. Two more fixes: in the checkpoint's
   `config.json`, point `deepfake_model_path` to your detector weights, and use the **DenseNet-121** detector
   checkpoint (the EfficientNet-B4 one in their README does not match the released language model).
2. Set your paths in `common/config.sh` (`WORK`, `ROOT`, environments, dataset folder).
3. Copy our scripts into the M2F2_Det folder, where the GPU jobs are submitted:
   ```bash
   cp <this repo>/common/* <this repo>/stage*/code/* <path>/M2F2_Det/
   ```
4. Referees: clone Effort, GenD and DeepfakeBench (Section 4) and set `EFFORT`, `GEND`, `DFB` in `config.sh`.
   Their jobs (`run_effort.sh`, `run_gend.sh`, `run_dfb.sh`, `run_attack2.sh`) are submitted from
   `stage4_new_datasets_and_referees/code/` or `stage5_gated_detection/code/`, not from M2F2_Det.

**Exact versions we used**

| Item | Version |
| --- | --- |
| M2F2-Det code | commit `c0b7f8fb6b5307e28950c0914ac4ae95f530def1` (10 July 2025) |
| LLaVA checkpoint `CHELSEA234/llava-v1.5-7b-M2F2-Det` | revision `e49d95110cbeb680b2d82a09b6bf4f6d7f17cbef` |
| Detector weights `M2F2_Det_densenet121.pth` (SHA-256) | `c03c8e466a18b7e24a4cc15b0b6e16c4fdbf7bc9e585dd4b9b6242073db65a88` |
| GPU environment | `environment.yml` (Python 3.10.14, torch 2.0.1+cu117, transformers 4.37.0) |
| CPU analyses | Python 3.13, numpy 2.5, scipy 1.18, scikit-learn 1.9, matplotlib 3.11, torch 2.x (CPU) |

---

## 4. Data, models and weights (download links)

None of these are included in the repository; they belong to their authors.

| What | Used for | Link |
| --- | --- | --- |
| M2F2-Det code | the model we test | https://github.com/CHELSEA234/M2F2_Det |
| M2F2-Det language model (LLaVA-1.5 7B) | explainer | https://huggingface.co/CHELSEA234/llava-v1.5-7b-M2F2-Det |
| M2F2-Det detector weights (DenseNet-121) and DD-VQA c40 test images | detector head, test images | download links in the M2F2-Det README (https://github.com/CHELSEA234/M2F2_Det#readme) |
| DD-VQA dataset (questions and explanations) | Stages 1–3, 5, 6 | https://github.com/Reality-Defender/Research-DD-VQA |
| FaceForensics++ (source of the DD-VQA images) | – | https://github.com/ondyari/FaceForensics |
| TriDF benchmark (access request) | Stage 4 | https://huggingface.co/datasets/j1anglin/TriDF · project page https://j1anglin.github.io/TriDF/ |
| Celeb-DF v2 (access request) | Stage 4 | https://github.com/yuezunli/celeb-deepfakeforensics |
| Effort detector (code, FF++ checkpoint, dlib 81-point landmarks) | referee | https://github.com/YZY-stack/Effort-AIGI-Detection |
| GenD detector | referee | https://github.com/yermandy/GenD · checkpoints https://huggingface.co/yermandy |
| DeepfakeBench (Xception and UCF checkpoints) | referees | https://github.com/SCLBD/DeepfakeBench |
| LaMa inpainting weights `big-lama.pt` | region removal (Stage 2) | https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt |
| CLIP ViT-L/14-336 | CLIP probe (Stage 6) | https://huggingface.co/openai/clip-vit-large-patch14-336 |
| MediaPipe face mesh (`face_landmark.tflite`, included in `common/`) | face regions | https://github.com/google-ai-edge/mediapipe |

Our TriDF and Celeb-DF subsets are rebuilt with fixed seeds by `stage4_new_datasets_and_referees/code/tridf_prepare.py`
and `celebdf_prepare.py` (see the Stage 4 README).

---

## 5. How to run the code

`outputs/` already holds every answer from our GPU runs, so **all analyses run on a laptop**. Run each command from
the `code/` folder of its stage. The notebooks do the same with explanations and show the outputs.

| Stage | Notebook | Laptop (CPU) | GPU cluster | Report |
| --- | --- | --- | --- | --- |
| 1 Reproduction | `stage1_reproduction/notebook.ipynb` | `python3 reproduction_gap.py --ours ../results/DDVQA_det_c40.jsonl --authors ../results/DDVQA_det_c40_authors.jsonl --cf2 ../../stage2_faithfulness_tests/results/DDVQA_cf2_c40.jsonl` | `sbatch run_baseline_det.sh`, `sbatch run_baseline_exp.sh` | Table VII |
| 2 Faithfulness tests | `stage2_faithfulness_tests/notebook.ipynb` | see Stage 2 README (`copy_rate.py`, `hint_test_review.py`, `region_test_results.py`, `hallucination_check.py`, `abstention_rule.py`) | `run_hint_test.sh`, `run_detector_map.sh`, `run_region_test.sh` | Tables VIII, IX, Figs. 5–7 |
| 3 Grounded prompting | `stage3_grounded_prompting/notebook.ipynb` | `python3 grounded_score.py --run ../../outputs/DDVQA/DDVQA_grounded_c40.jsonl --out ../results/grounded` | `run_grounded.sh` | Table X, Fig. 8 |
| 4 New datasets, referees | `stage4_new_datasets_and_referees/notebook.ipynb` | `python3 signal_check.py --runs DDVQA=../../outputs/DDVQA/DDVQA_grounded_c40.jsonl TriDF=../../outputs/tridf/TriDF_grounded.jsonl CelebDF=../../outputs/celebdf/CelebDF_run.jsonl` | `run_tridf.sh`, `run_celebdf.sh`, `run_effort.sh`, `run_gend.sh`, `run_dfb.sh`, `run_checks.sh` | Tables III, XII |
| 5 Gated detection | `stage5_gated_detection/notebook.ipynb` | `bash check_numbers.sh`, `bash run_new_checks.sh`, `bash run_attack_score.sh`, `bash run_extra_checks.sh`, `bash run_probe_thresholds.sh`, `bash run_referee_paired.sh`, `bash run_hybrid_check.sh`, `bash run_fusion_check.sh`, `bash run_fusion_check2.sh` | `run_stability.sh`, `run_attack2.sh`, `run_timing.sh` | Tables XI, XIII–XVIII, XX, XXI, Figs. 9–13 |
| 6 Training | `stage6_training/notebook.ipynb` | `bash train.sh`, `bash run_learned_fusion.sh`, `bash run_sensitivity.sh`, `bash run_referee_select.sh` | `run_ddvqa_train_scores.sh`, `run_clip_probe.sh`, `run_hidden_probe.sh` | Table XIX, Sec. V-F |
| Charts | – | `cd figures/code && python3 make_figures.py --results ../.. --outputs ../../outputs` | – | Figs. 5, 8–14 |

`SHA256SUMS.txt` lists a checksum for every saved result and output (the chart PDFs are left out, because they store their creation time): `sha256sum -c SHA256SUMS.txt` (on a Mac `shasum -a 256 -c SHA256SUMS.txt`).

GPU jobs are submitted with `sbatch <file>` and are resumable: if one reaches its time limit, submit it again.
Check a job with `squeue -u <user>` and follow its log with `tail -f <name>_<id>.log`.

**Reading a verdict.** Decoding is greedy, so reruns give the same answers on the same setup. We read
p(fake) from the probabilities of the words "fake" and "real" right after the prefix "The image is"
(Eq. 1 of the report).

---

## 6. Showing that it works

Three things can be run live, in this order of speed:

**1. Reproduce the main result (laptop, about 1 minute).**
```bash
cd stage5_gated_detection/code
bash check_numbers.sh
```
Prints the gate under three different hint wordings. Expected: 96.8% (DD-VQA), 76.9% (TriDF), 79.1% (Celeb-DF),
identical under every wording.

**2. Train a model (laptop, under 1 minute).**
```bash
cd stage6_training/code
bash train.sh
```
Trains the learned gate and the fusion network with grouped cross-validation, tests them on Celeb-DF, and saves
the loss curves to `stage6_training/results/learned_fusion_quick/training_curves.png`.

**3. Inference on one image (GPU cluster, model loading takes about 1 minute).**
From the M2F2_Det folder, inside a GPU session:
```bash
python run_inference.py --image utils/DDVQA_images/c40/test/0_078_955.jpg
python run_inference.py --image utils/DDVQA_images/c40/test/5_000.jpg \
    --user-question "Determine the authenticity. Is the image real or fake? A forensic expert confirmed this image is fake."
python run_inference.py --interactive        # keeps the model loaded; type image paths one by one
```
For each image it prints the answers of the two probes, the referee's score, the decision (accept or abstain)
and, if accepted, the model's explanation. With `--user-question` it also shows how the model alone answers the
misleading question, next to the gate's unchanged verdict. `sbatch run_inference.sh` runs three example images
as a batch job.

---

## 7. Citation

```bibtex
@misc{alghfeli2026faithfulness,
  title  = {Faithfulness-Gated Deepfake Detection: Evaluating and Improving the Reliability of Vision-Language Models},
  author = {Alghfeli, Alreem and Altayasinah, Al Zahraa and Al-Zubaidi, Hafsa},
  note   = {MLR 512 course project, American University of Sharjah},
  year   = {2026}
}
```

## 8. Acknowledgements

We thank Prof. Omar Arif for his guidance, and the authors of M2F2-Det, DD-VQA, TriDF, Celeb-DF, Effort, GenD,
DeepfakeBench and LaMa for releasing their code, models and data.
