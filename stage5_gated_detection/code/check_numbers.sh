#!/bin/bash
# Re-compute the main gate results from the saved model outputs. CPU only, ~3 min, no GPU and no model needed.
# From the code folder:   bash check_numbers.sh
# Prints the gate table for DD-VQA, TriDF and Celeb-DF under the three hint wordings
# (report: faithfulness-gated detection and attack wordings). Output goes to ../results/check/ (or $CHECK_OUT).
cd "$(dirname "$0")"
source ../../common/config.sh
M=$OUTPUTS
R=../results
O=${CHECK_OUT:-$R/check}
mkdir -p $O
$PY attack_score.py --name DDVQA --main $M/DDVQA/DDVQA_grounded_c40.jsonl $M/DDVQA/DDVQA_attack2.jsonl \
    --stab $M/DDVQA/DDVQA_stability_c40.jsonl --cutoff default --out $O || exit 1
$PY attack_score.py --name TriDF --main $M/tridf/TriDF_grounded.jsonl $M/tridf/TriDF_attack2.jsonl \
    --stab $M/tridf/TriDF_stability.jsonl --pdet-json ../../stage4_new_datasets_and_referees/results/effort/effort_TriDF_ours.json --cutoff cal20 --out $O || exit 1
$PY attack_score.py --name CelebDF --main $M/celebdf/CelebDF_run.jsonl $M/celebdf/CelebDF_attack2.jsonl \
    --stab $M/celebdf/CelebDF_run.jsonl --pdet-json ../../stage4_new_datasets_and_referees/results/effort/effort_CelebDF.json --cutoff cal20 --out $O || exit 1
echo "Expected fix_probe accuracy: DD-VQA 96.8, TriDF 76.9, Celeb-DF 79.1 (same under every wording)."
