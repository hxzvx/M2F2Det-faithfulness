#!/bin/bash
# Live training demo (CPU, about 1 minute, no GPU): trains the learned faithfulness gate (MLP) and the adaptive
# detector-explainer fusion network on DD-VQA with grouped cross-validation, tests transfer to Celeb-DF, and
# saves loss curves and the trained models. From the code folder:   bash train_demo.sh
# Output: ../results/learned_fusion_demo/ (training_curves.png, risk_coverage.png, learned_fusion_models.pt, summary)
cd "$(dirname "$0")"
source ./config.sh
M=$OUTPUTS
R=../results
spec () { echo "$1|main=$2|stab=$3|refs=effort=$R/effort/effort_$4.json;gend=$R/gend/gend_$4.json$5"; }
$PY -u learned_fusion.py --quick \
  --source "$(spec DDVQA $M/DDVQA/DDVQA_grounded_c40.jsonl $M/DDVQA/DDVQA_stability_c40.jsonl DDVQA '|grouped')" \
  --target "$(spec CelebDF $M/celebdf/CelebDF_run.jsonl $M/celebdf/CelebDF_run.jsonl CelebDF)" \
  --out $R/learned_fusion_demo
