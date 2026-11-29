#!/bin/bash
# Training extension 4 (CPU, ~3 min): learn which referee to trust for each image.
# HPC login node, from the code folder:   bash run_referee_select.sh
# Writes ../results/referee_select/ (new folder).
cd "$(dirname "$0")"
source ../../common/config.sh
M=$OUTPUTS
R=../results
spec () { echo "$1|main=$2|stab=$3|refs=effort=../../stage4_new_datasets_and_referees/results/effort/effort_$4.json;gend=../../stage4_new_datasets_and_referees/results/gend/gend_$4.json;xception=../../stage4_new_datasets_and_referees/results/dfb/xception_$4.json;ucf=../../stage4_new_datasets_and_referees/results/dfb/ucf_$4.json$5"; }
$PY -u referee_select.py \
  --set "$(spec DDVQA $M/DDVQA/DDVQA_grounded_c40.jsonl $M/DDVQA/DDVQA_stability_c40.jsonl DDVQA '|grouped')" \
  --set "$(spec TriDF $M/tridf/TriDF_grounded.jsonl $M/tridf/TriDF_stability.jsonl TriDF_ours)" \
  --set "$(spec CelebDF $M/celebdf/CelebDF_run.jsonl $M/celebdf/CelebDF_run.jsonl CelebDF)" \
  --out $R/referee_select || exit 1
echo "referee_select done: see ../results/referee_select/referee_select_summary.txt"
