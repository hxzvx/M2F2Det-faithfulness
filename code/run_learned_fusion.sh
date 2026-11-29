#!/bin/bash
# Training extension 1+2 (CPU, ~10-20 min): learned faithfulness gate (LFG) + adaptive fusion (ADF).
# HPC login node, from the code folder (runs in the background, log in learned_fusion.log):
#   nohup bash run_learned_fusion.sh > learned_fusion.log 2>&1 &
# Writes ../results/learned_fusion/ (new folder; nothing existing is overwritten).
cd "$(dirname "$0")"
module load ml/gpu 2>/dev/null
source /shared/g00111314/envs/mlr512/bin/activate
M=/shared/g00111314/projects/M2F2_Det/outputs
R=../results
spec () { echo "$1|main=$2|stab=$3|refs=effort=$R/effort/effort_$4.json;gend=$R/gend/gend_$4.json$5"; }
python -u learned_fusion.py \
  --source "$(spec DDVQA $M/DDVQA/DDVQA_grounded_c40.jsonl $M/DDVQA/DDVQA_stability_c40.jsonl DDVQA '|grouped')" \
  --target "$(spec TriDF $M/tridf/TriDF_grounded.jsonl $M/tridf/TriDF_stability.jsonl TriDF_ours)" \
  --target "$(spec CelebDF $M/celebdf/CelebDF_run.jsonl $M/celebdf/CelebDF_run.jsonl CelebDF)" \
  --out $R/learned_fusion || exit 1
echo "learned_fusion done: send me ../results/learned_fusion/learned_fusion_summary.txt and the two .png files"
