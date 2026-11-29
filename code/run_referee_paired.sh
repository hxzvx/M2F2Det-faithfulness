#!/bin/bash
# Paired referee comparison (CPU, ~3 min). Run on the HPC login node from the code folder:
#   module load ml/gpu; source /shared/g00111314/envs/mlr512/bin/activate; bash run_referee_paired.sh
M=/shared/g00111314/projects/M2F2_Det/outputs
R=../results
O=$R/referee_paired
refs () { echo "--ref effort=$R/effort/effort_$1.json --ref gend=$R/gend/gend_$1.json --ref xception=$R/dfb/xception_$1.json --ref ucf=$R/dfb/ucf_$1.json"; }
python referee_paired.py --name DDVQA --main $M/DDVQA/DDVQA_grounded_c40.jsonl --stab $M/DDVQA/DDVQA_stability_c40.jsonl \
    --cutoff default $(refs DDVQA) --out $O || exit 1
python referee_paired.py --name TriDF --main $M/tridf/TriDF_grounded.jsonl --stab $M/tridf/TriDF_stability.jsonl \
    --cutoff cal20 $(refs TriDF_ours) --out $O || exit 1
python referee_paired.py --name CelebDF --main $M/celebdf/CelebDF_run.jsonl --stab $M/celebdf/CelebDF_run.jsonl \
    --cutoff cal20 $(refs CelebDF) --out $O || exit 1
echo "done: send me results/referee_paired/paired_*.txt"
