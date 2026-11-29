#!/bin/bash
# Per-probe thresholds and the referee-led variant (CPU, ~3 min). From the code folder on the HPC login node:
#   module load ml/gpu; source $VENV/bin/activate; bash run_probe_thresholds.sh
source ../../common/config.sh
M=$OUTPUTS
R=../results
O=$R/probe_thresholds
$PY probe_thresholds.py --name TriDF --main $M/tridf/TriDF_grounded.jsonl --stab $M/tridf/TriDF_stability.jsonl \
    --pdet-json ../../stage4_new_datasets_and_referees/results/effort/effort_TriDF_ours.json --out $O || exit 1
$PY probe_thresholds.py --name CelebDF --main $M/celebdf/CelebDF_run.jsonl --stab $M/celebdf/CelebDF_run.jsonl \
    --pdet-json ../../stage4_new_datasets_and_referees/results/effort/effort_CelebDF.json --out $O || exit 1
$PY probe_thresholds.py --name DDVQA --main $M/DDVQA/DDVQA_grounded_c40.jsonl --stab $M/DDVQA/DDVQA_stability_c40.jsonl \
    --out $O || exit 1
echo "done: results in results/probe_thresholds/probe_thresholds_*.txt"
