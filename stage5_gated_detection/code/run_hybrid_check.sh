#!/bin/bash
# Stability check on top of referee confidence (CPU, ~3 min). From the code folder on the HPC login node:
#   module load ml/gpu; source $VENV/bin/activate; bash run_hybrid_check.sh
source ../../common/config.sh
M=$OUTPUTS
R=../results
O=$R/extra_checks
$PY hybrid_check.py --name DDVQA --main $M/DDVQA/DDVQA_grounded_c40.jsonl --stab $M/DDVQA/DDVQA_stability_c40.jsonl \
    --cutoff default --out $O || exit 1
$PY hybrid_check.py --name TriDF --main $M/tridf/TriDF_grounded.jsonl --stab $M/tridf/TriDF_stability.jsonl \
    --pdet-json ../../stage4_new_datasets_and_referees/results/effort/effort_TriDF_ours.json --cutoff cal20 --out $O || exit 1
$PY hybrid_check.py --name CelebDF --main $M/celebdf/CelebDF_run.jsonl --stab $M/celebdf/CelebDF_run.jsonl \
    --pdet-json ../../stage4_new_datasets_and_referees/results/effort/effort_CelebDF.json --cutoff cal20 --out $O || exit 1
echo "done: results in results/extra_checks/hybrid_*.txt"
