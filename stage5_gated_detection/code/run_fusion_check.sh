#!/bin/bash
# Probe midpoint / gap, fusion with one or two referees (CPU, ~5 min). From the code folder on the HPC login node:
#   module load ml/gpu; source $VENV/bin/activate; bash run_fusion_check.sh
# Selection rule: pick the best variant on TriDF, then read Celeb-DF and DD-VQA only as an unchanged check.
source ../../common/config.sh
M=$OUTPUTS
R=../results
O=$R/fusion_check
$PY fusion_check.py --name TriDF --main $M/tridf/TriDF_grounded.jsonl --stab $M/tridf/TriDF_stability.jsonl \
    --ref-json ../../stage4_new_datasets_and_referees/results/effort/effort_TriDF_ours.json --ref2-json ../../stage4_new_datasets_and_referees/results/gend/gend_TriDF_ours.json --out $O || exit 1
$PY fusion_check.py --name CelebDF --main $M/celebdf/CelebDF_run.jsonl --stab $M/celebdf/CelebDF_run.jsonl \
    --ref-json ../../stage4_new_datasets_and_referees/results/effort/effort_CelebDF.json --ref2-json ../../stage4_new_datasets_and_referees/results/gend/gend_CelebDF.json --out $O || exit 1
$PY fusion_check.py --name DDVQA --main $M/DDVQA/DDVQA_grounded_c40.jsonl --stab $M/DDVQA/DDVQA_stability_c40.jsonl \
    --out $O || exit 1
echo "done: results in results/fusion_check/fusion_*.txt"
