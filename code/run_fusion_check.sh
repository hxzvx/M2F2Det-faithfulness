#!/bin/bash
# Probe midpoint / gap, fusion with one or two referees (CPU, ~5 min). From the code folder on the HPC login node:
#   module load ml/gpu; source /shared/g00111314/envs/mlr512/bin/activate; bash run_fusion_check.sh
# Selection rule: pick the best variant on TriDF, then read Celeb-DF and DD-VQA only as an unchanged check.
M=/shared/g00111314/projects/M2F2_Det/outputs
R=../results
O=$R/fusion_check
python fusion_check.py --name TriDF --main $M/tridf/TriDF_grounded.jsonl --stab $M/tridf/TriDF_stability.jsonl \
    --ref-json $R/effort/effort_TriDF_ours.json --ref2-json $R/gend/gend_TriDF_ours.json --out $O || exit 1
python fusion_check.py --name CelebDF --main $M/celebdf/CelebDF_run.jsonl --stab $M/celebdf/CelebDF_run.jsonl \
    --ref-json $R/effort/effort_CelebDF.json --ref2-json $R/gend/gend_CelebDF.json --out $O || exit 1
python fusion_check.py --name DDVQA --main $M/DDVQA/DDVQA_grounded_c40.jsonl --stab $M/DDVQA/DDVQA_stability_c40.jsonl \
    --out $O || exit 1
echo "done: send me results/fusion_check/fusion_*.txt"
