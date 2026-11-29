#!/bin/bash
# Training extension 3 (CPU, ~5 min): predict prompt-sensitive images without running the probes.
# HPC login node, from the code folder:   nohup bash run_sensitivity.sh > sensitivity.log 2>&1 &
# Writes ../results/sensitivity_predictor/ (new folder).
cd "$(dirname "$0")"
module load ml/gpu 2>/dev/null
source /shared/g00111314/envs/mlr512/bin/activate
M=/shared/g00111314/projects/M2F2_Det/outputs
R=../results
spec () { echo "$1|main=$2|stab=$3|refs=effort=$R/effort/effort_$4.json;gend=$R/gend/gend_$4.json$5"; }
python -u sensitivity_predictor.py \
  --set "$(spec DDVQA $M/DDVQA/DDVQA_grounded_c40.jsonl $M/DDVQA/DDVQA_stability_c40.jsonl DDVQA '|grouped')" \
  --set "$(spec TriDF $M/tridf/TriDF_grounded.jsonl $M/tridf/TriDF_stability.jsonl TriDF_ours)" \
  --set "$(spec CelebDF $M/celebdf/CelebDF_run.jsonl $M/celebdf/CelebDF_run.jsonl CelebDF)" \
  --out $R/sensitivity_predictor || exit 1
echo "sensitivity done: send me ../results/sensitivity_predictor/sensitivity_summary.txt"
