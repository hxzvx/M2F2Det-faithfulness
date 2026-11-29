#!/bin/bash
# Training extension 1+2 (CPU, ~10-20 min): learned faithfulness gate (LFG) + adaptive fusion (ADF).
# HPC login node, from the code folder (runs in the background, log in learned_fusion.log):
#   bash run_learned_fusion.sh
# Writes ../results/learned_fusion/ (new folder; nothing existing is overwritten).
cd "$(dirname "$0")"
source ../../common/config.sh
M=$OUTPUTS
R=../results
spec () { echo "$1|main=$2|stab=$3|refs=effort=../../stage4_new_datasets_and_referees/results/effort/effort_$4.json;gend=../../stage4_new_datasets_and_referees/results/gend/gend_$4.json$5"; }
$PY -u learned_fusion.py \
  --source "$(spec DDVQA $M/DDVQA/DDVQA_grounded_c40.jsonl $M/DDVQA/DDVQA_stability_c40.jsonl DDVQA '|grouped')" \
  --target "$(spec TriDF $M/tridf/TriDF_grounded.jsonl $M/tridf/TriDF_stability.jsonl TriDF_ours)" \
  --target "$(spec CelebDF $M/celebdf/CelebDF_run.jsonl $M/celebdf/CelebDF_run.jsonl CelebDF)" \
  --out $R/learned_fusion || exit 1
echo "learned_fusion done: see ../results/learned_fusion/learned_fusion_summary.txt and the two .png files"
