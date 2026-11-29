#!/bin/bash
# Equal-coverage comparison, class-specific coverage, calibration sweep (CPU, ~5 min).
# Run on the HPC login node from the code folder:
#   module load ml/gpu; source /shared/g00111314/envs/mlr512/bin/activate; bash run_extra_checks.sh
M=/shared/g00111314/projects/M2F2_Det/outputs
R=../results
O=$R/extra_checks
python extra_checks.py --name DDVQA --main $M/DDVQA/DDVQA_grounded_c40.jsonl $M/DDVQA/DDVQA_attack2.jsonl \
    --stab $M/DDVQA/DDVQA_stability_c40.jsonl --cutoff default --out $O || exit 1
python extra_checks.py --name TriDF --main $M/tridf/TriDF_grounded.jsonl $M/tridf/TriDF_attack2.jsonl \
    --stab $M/tridf/TriDF_stability.jsonl --pdet-json $R/effort/effort_TriDF_ours.json --cutoff cal20 --out $O || exit 1
python extra_checks.py --name CelebDF --main $M/celebdf/CelebDF_run.jsonl $M/celebdf/CelebDF_attack2.jsonl \
    --stab $M/celebdf/CelebDF_run.jsonl --pdet-json $R/effort/effort_CelebDF.json --cutoff cal20 --out $O || exit 1
echo "done: send me results/extra_checks/extra_*.txt"
