#!/bin/bash
# Training extension 3 (CPU, ~5 min): predict prompt-sensitive images without running the probes.
# HPC login node, from the code folder:   bash run_sensitivity.sh
# Writes ../results/sensitivity_predictor/ (new folder).
cd "$(dirname "$0")"
source ../../common/config.sh
M=$OUTPUTS
R=../results
spec () { echo "$1|main=$2|stab=$3|refs=effort=../../stage4_new_datasets_and_referees/results/effort/effort_$4.json;gend=../../stage4_new_datasets_and_referees/results/gend/gend_$4.json$5"; }
$PY -u sensitivity_predictor.py \
  --set "$(spec DDVQA $M/DDVQA/DDVQA_grounded_c40.jsonl $M/DDVQA/DDVQA_stability_c40.jsonl DDVQA '|grouped')" \
  --set "$(spec TriDF $M/tridf/TriDF_grounded.jsonl $M/tridf/TriDF_stability.jsonl TriDF_ours)" \
  --set "$(spec CelebDF $M/celebdf/CelebDF_run.jsonl $M/celebdf/CelebDF_run.jsonl CelebDF)" \
  --out $R/sensitivity_predictor || exit 1
echo "sensitivity done: see ../results/sensitivity_predictor/sensitivity_summary.txt"
