# Faithfulness-Gated Deepfake Detection

**Evaluating and Improving the Reliability of Vision-Language Deepfake Detectors**

Alreem Alghfeli, Al Zahraa Altayasinah, Hafsa Al-Zubaidi
MLR 512 Advanced Computer Vision · American University of Sharjah · Fall 2026

<p align="center">
  <img src="assets/architecture.png" width="900">
</p>
<p align="center"><em>M2F2-Det (Guo et al., CVPR 2025) with our five test points.</em></p>

Multimodal deepfake detectors such as M2F2-Det return a real/fake verdict together with a written explanation.
We test whether these explanations are **faithful**, i.e. whether they reflect what actually drives the verdict,
and propose **Faithfulness-Gated Detection**: a verdict is accepted only if two fixed probes with opposite
suggestions ("I think it is real / fake") agree and an image-only detector confirms it. The model is never
retrained, and the user's own question never enters the decision.

## Main results

| | DD-VQA | TriDF | Celeb-DF v2 |
| --- | :---: | :---: | :---: |
| M2F2-Det accuracy, no hint → wrong hint | 88.2 → 61.1 | 51.0 → 27.5 | 52.5 → 30.6 |
| Hint-following answers that admit the hint | 0 / 56 | 1 / 290 | 0 / 247 |
| **Gated accuracy** (coverage), under every hint wording | **96.8** (43%) | **76.9** (44%) | **79.1** (48%) |
| Real/fake AUC: spoken answer vs. hidden-state probe | 0.925 / 0.925 | 0.595 / 0.840 | 0.590 / 0.864 |

- Explanations follow suggested answers without admitting it, and 75% of claims about bangs or facial hair
  describe features that are not visible.
- Outside its training data, M2F2-Det encodes the correct answer internally but does not say it.

## Quick start (no GPU)

All model outputs are included, so the main numbers and a training run can be reproduced on a laptop.

```bash
git clone https://github.com/hxzvx/M2F2Det-faithfulness.git
cd M2F2Det-faithfulness/code
pip install -r requirements_analysis.txt

bash check_numbers.sh   # gate under three hint wordings: 96.8 / 76.9 / 79.1   (~1 min)
bash train_demo.sh      # trains the learned gate + fusion network, saves loss curves (~1 min)
```

## Repository

```
code/      scripts (*.py) and job files (run_*.sh); config.sh holds all paths
outputs/   raw M2F2-Det outputs of our GPU runs (input of every analysis)
results/   every number in the report, as saved by the analysis scripts
docs/      REPRODUCE.md: setup, full run from scratch, script-by-script map
```

| Part of the report | Main scripts |
| --- | --- |
| Faithfulness tests (copying, hint test, region removal, hallucination) | `hint_test.py`, `region_test.py`, `copy_rate.py`, `hallucination_check.py` |
| Detector-grounded prompting | `grounded_prompt.py`, `grounded_score.py` |
| Faithfulness-gated detection | `gate_score.py`, `attack_score.py`, `extra_checks.py`, `probe_thresholds.py` |
| New datasets and referees | `tridf_prepare.py`, `celebdf_prepare.py`, `effort_score.py`, `gend_score.py`, `referee_paired.py` |
| Training | `calibrator.py`, `learned_fusion.py`, `hidden_probe.py`, `clip_probe.py`, `sensitivity_predictor.py`, `referee_select.py` |
| Live demo (GPU) | `demo_gate.py` |

## Running on a GPU

1. Set up [M2F2-Det](https://github.com/CHELSEA234/M2F2_Det) with `code/environment_ours.yml` and its released weights.
2. Set your paths in `code/config.sh`.
3. Copy `code/` into the M2F2-Det folder and submit a job, e.g. `sbatch run_hint_test.sh`.

Live demo on one image:
```bash
python demo_gate.py --interactive
```

Step-by-step instructions, exact versions and the role of every script are in
[`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Data and weights

DD-VQA, TriDF, Celeb-DF v2 and all model weights (M2F2-Det, Effort, GenD, Xception, UCF, LaMa) belong to their
authors and are not included.

## Acknowledgements

We thank the authors of M2F2-Det, DD-VQA, TriDF, Celeb-DF, Effort, GenD and DeepfakeBench for releasing their code
and data.
