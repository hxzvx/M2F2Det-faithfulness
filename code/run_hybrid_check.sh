#!/bin/bash
# Stability check on top of referee confidence (CPU, ~3 min). From the code folder on the HPC login node:
#   module load ml/gpu; source /shared/g00111314/envs/mlr512/bin/activate; bash run_hybrid_check.sh
M=/shared/g00111314/projects/M2F2_Det/outputs
R=../results
O=$R/extra_checks
python hybrid_check.py --name DDVQA --main $M/DDVQA/DDVQA_grounded_c40.jsonl --stab $M/DDVQA/DDVQA_stability_c40.jsonl \
    --cutoff default --out $O || exit 1
python hybrid_check.py --name TriDF --main $M/tridf/TriDF_grounded.jsonl --stab $M/tridf/TriDF_stability.jsonl \
    --pdet-json $R/effort/effort_TriDF_ours.json --cutoff cal20 --out $O || exit 1
python hybrid_check.py --name CelebDF --main $M/celebdf/CelebDF_run.jsonl --stab $M/celebdf/CelebDF_run.jsonl \
    --pdet-json $R/effort/effort_CelebDF.json --cutoff cal20 --out $O || exit 1
echo "done: send me results/extra_checks/hybrid_*.txt"
