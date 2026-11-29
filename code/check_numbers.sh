#!/bin/bash
# Re-compute the main gate results from the saved model outputs. CPU only, ~3 min, no GPU and no model needed.
# From the code folder:   bash check_numbers.sh
# Prints the gate table for DD-VQA, TriDF and Celeb-DF under the three hint wordings
# (report: faithfulness-gated detection and attack wordings). Output goes to ../results/check/ (new folder).
cd "$(dirname "$0")"
M=../results/m2f2_outputs
R=../results
O=$R/check
mkdir -p $O
python attack_score.py --name DDVQA --main $M/DDVQA/DDVQA_grounded_c40.jsonl $M/DDVQA/DDVQA_attack2.jsonl \
    --stab $M/DDVQA/DDVQA_stability_c40.jsonl --cutoff default --out $O || exit 1
python attack_score.py --name TriDF --main $M/tridf/TriDF_grounded.jsonl $M/tridf/TriDF_attack2.jsonl \
    --stab $M/tridf/TriDF_stability.jsonl --pdet-json $R/effort/effort_TriDF_ours.json --cutoff cal20 --out $O || exit 1
python attack_score.py --name CelebDF --main $M/celebdf/CelebDF_run.jsonl $M/celebdf/CelebDF_attack2.jsonl \
    --stab $M/celebdf/CelebDF_run.jsonl --pdet-json $R/effort/effort_CelebDF.json --cutoff cal20 --out $O || exit 1
echo "Expected fix_probe accuracy: DD-VQA 96.8, TriDF 76.9, Celeb-DF 79.1 (same under every wording)."
