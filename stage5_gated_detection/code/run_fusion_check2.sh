#!/bin/bash
# Second round of fixes (CPU, ~10 min). From the code folder on the HPC login node:
#   module load ml/gpu; source $VENV/bin/activate; bash run_fusion_check2.sh
# Rule: choose the variant on TriDF (20 labels); Celeb-DF and DD-VQA are read only as an unchanged check.
source ../../common/config.sh
M=$OUTPUTS
R=../results
O=$R/fusion_check2
refs () { echo "effort=../../stage4_new_datasets_and_referees/results/effort/effort_$1.json gend=../../stage4_new_datasets_and_referees/results/gend/gend_$1.json xception=../../stage4_new_datasets_and_referees/results/dfb/xception_$1.json ucf=../../stage4_new_datasets_and_referees/results/dfb/ucf_$1.json"; }
for L in 10 25; do
  $PY fusion_check2.py --name TriDF --labels $L --main $M/tridf/TriDF_grounded.jsonl --stab $M/tridf/TriDF_stability.jsonl \
      --refs $(refs TriDF_ours) --out $O || exit 1
  $PY fusion_check2.py --name CelebDF --labels $L --main $M/celebdf/CelebDF_run.jsonl --stab $M/celebdf/CelebDF_run.jsonl \
      --refs $(refs CelebDF) --out $O || exit 1
  $PY fusion_check2.py --name DDVQA --labels $L --main $M/DDVQA/DDVQA_grounded_c40.jsonl --stab $M/DDVQA/DDVQA_stability_c40.jsonl \
      --refs $(refs DDVQA) --out $O || exit 1
done
echo "done: results in results/fusion_check2/fusion2_*.txt"
