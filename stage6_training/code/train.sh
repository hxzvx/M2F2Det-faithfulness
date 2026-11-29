#!/bin/bash
# Quick training run (CPU, under 1 minute, no GPU): trains the learned faithfulness gate (MLP) and the adaptive
# detector-explainer fusion network on DD-VQA with grouped cross-validation, tests transfer to Celeb-DF, and
# saves loss curves and the trained models. From the code folder:   bash train.sh
# Output: ../results/learned_fusion_quick/ (or $TRAIN_OUT) (training_curves.png, risk_coverage.png, learned_fusion_models.pt, summary)
cd "$(dirname "$0")"
source ../../common/config.sh
M=$OUTPUTS
R=../results
spec () { echo "$1|main=$2|stab=$3|refs=effort=../../stage4_new_datasets_and_referees/results/effort/effort_$4.json;gend=../../stage4_new_datasets_and_referees/results/gend/gend_$4.json$5"; }
$PY -u learned_fusion.py --quick \
  --source "$(spec DDVQA $M/DDVQA/DDVQA_grounded_c40.jsonl $M/DDVQA/DDVQA_stability_c40.jsonl DDVQA '|grouped')" \
  --target "$(spec CelebDF $M/celebdf/CelebDF_run.jsonl $M/celebdf/CelebDF_run.jsonl CelebDF)" \
  --out ${TRAIN_OUT:-$R/learned_fusion_quick}
