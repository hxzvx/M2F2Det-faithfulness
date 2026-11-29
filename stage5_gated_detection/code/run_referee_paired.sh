#!/bin/bash
# Paired referee comparison (CPU, ~3 min). Run on the HPC login node from the code folder:
#   module load ml/gpu; source $VENV/bin/activate; bash run_referee_paired.sh
source ../../common/config.sh
M=$OUTPUTS
R=../results
O=$R/referee_paired
refs () { echo "--ref effort=../../stage4_new_datasets_and_referees/results/effort/effort_$1.json --ref gend=../../stage4_new_datasets_and_referees/results/gend/gend_$1.json --ref xception=../../stage4_new_datasets_and_referees/results/dfb/xception_$1.json --ref ucf=../../stage4_new_datasets_and_referees/results/dfb/ucf_$1.json"; }
$PY referee_paired.py --name DDVQA --main $M/DDVQA/DDVQA_grounded_c40.jsonl --stab $M/DDVQA/DDVQA_stability_c40.jsonl \
    --cutoff default $(refs DDVQA) --out $O || exit 1
$PY referee_paired.py --name TriDF --main $M/tridf/TriDF_grounded.jsonl --stab $M/tridf/TriDF_stability.jsonl \
    --cutoff cal20 $(refs TriDF_ours) --out $O || exit 1
$PY referee_paired.py --name CelebDF --main $M/celebdf/CelebDF_run.jsonl --stab $M/celebdf/CelebDF_run.jsonl \
    --cutoff cal20 $(refs CelebDF) --out $O || exit 1
echo "done: results in results/referee_paired/paired_*.txt"
