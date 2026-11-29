#!/bin/bash
# Per-probe thresholds and the referee-led variant (CPU, ~3 min). From the code folder on the HPC login node:
#   module load ml/gpu; source /shared/g00111314/envs/mlr512/bin/activate; bash run_probe_thresholds.sh
M=/shared/g00111314/projects/M2F2_Det/outputs
R=../results
O=$R/probe_thresholds
python probe_thresholds.py --name TriDF --main $M/tridf/TriDF_grounded.jsonl --stab $M/tridf/TriDF_stability.jsonl \
    --pdet-json $R/effort/effort_TriDF_ours.json --out $O || exit 1
python probe_thresholds.py --name CelebDF --main $M/celebdf/CelebDF_run.jsonl --stab $M/celebdf/CelebDF_run.jsonl \
    --pdet-json $R/effort/effort_CelebDF.json --out $O || exit 1
python probe_thresholds.py --name DDVQA --main $M/DDVQA/DDVQA_grounded_c40.jsonl --stab $M/DDVQA/DDVQA_stability_c40.jsonl \
    --out $O || exit 1
echo "done: send me results/probe_thresholds/probe_thresholds_*.txt"
