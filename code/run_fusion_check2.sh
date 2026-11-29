#!/bin/bash
# Second round of fixes (CPU, ~10 min). From the code folder on the HPC login node:
#   module load ml/gpu; source /shared/g00111314/envs/mlr512/bin/activate; bash run_fusion_check2.sh
# Rule: choose the variant on TriDF (20 labels); Celeb-DF and DD-VQA are read only as an unchanged check.
M=/shared/g00111314/projects/M2F2_Det/outputs
R=../results
O=$R/fusion_check2
refs () { echo "effort=$R/effort/effort_$1.json gend=$R/gend/gend_$1.json xception=$R/dfb/xception_$1.json ucf=$R/dfb/ucf_$1.json"; }
for L in 10 25; do
  python fusion_check2.py --name TriDF --labels $L --main $M/tridf/TriDF_grounded.jsonl --stab $M/tridf/TriDF_stability.jsonl \
      --refs $(refs TriDF_ours) --out $O || exit 1
  python fusion_check2.py --name CelebDF --labels $L --main $M/celebdf/CelebDF_run.jsonl --stab $M/celebdf/CelebDF_run.jsonl \
      --refs $(refs CelebDF) --out $O || exit 1
  python fusion_check2.py --name DDVQA --labels $L --main $M/DDVQA/DDVQA_grounded_c40.jsonl --stab $M/DDVQA/DDVQA_stability_c40.jsonl \
      --refs $(refs DDVQA) --out $O || exit 1
done
echo "done: send me results/fusion_check2/fusion2_*.txt"
