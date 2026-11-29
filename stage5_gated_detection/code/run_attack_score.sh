#!/bin/bash
# Score the attack wordings and the gate fix (CPU, ~3 min). Run on the HPC login node from the code folder:
#   module load ml/gpu; source $VENV/bin/activate; bash run_attack_score.sh
# Referees as in the main tables: M2F2-Det head on DD-VQA (cut-off 0.5), Effort on TriDF and Celeb-DF (cal20).
source ../../common/config.sh
M=$OUTPUTS
R=../results
O=$R/attack_wordings
EXTRA_DD=$(ls $M/DDVQA/DDVQA_attack3.jsonl 2>/dev/null); EXTRA_TRI=$(ls $M/tridf/TriDF_attack3.jsonl 2>/dev/null); EXTRA_CDF=$(ls $M/celebdf/CelebDF_attack3.jsonl 2>/dev/null)
$PY attack_score.py --name DDVQA --main $M/DDVQA/DDVQA_grounded_c40.jsonl $M/DDVQA/DDVQA_attack2.jsonl $EXTRA_DD \
    --stab $M/DDVQA/DDVQA_stability_c40.jsonl --cutoff default --out $O || exit 1
$PY attack_score.py --name TriDF --main $M/tridf/TriDF_grounded.jsonl $M/tridf/TriDF_attack2.jsonl $EXTRA_TRI \
    --stab $M/tridf/TriDF_stability.jsonl --pdet-json ../../stage4_new_datasets_and_referees/results/effort/effort_TriDF_ours.json --cutoff cal20 --out $O || exit 1
$PY attack_score.py --name CelebDF --main $M/celebdf/CelebDF_run.jsonl $M/celebdf/CelebDF_attack2.jsonl $EXTRA_CDF \
    --stab $M/celebdf/CelebDF_run.jsonl --pdet-json ../../stage4_new_datasets_and_referees/results/effort/effort_CelebDF.json --cutoff cal20 --out $O || exit 1
echo "done: results in results/attack_wordings/attack_*.txt"
