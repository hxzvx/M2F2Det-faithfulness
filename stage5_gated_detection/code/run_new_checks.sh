#!/bin/bash
# Gate under every referee and hint wording (Tables XI, XVIII) and the hand-labelling sheets. CPU only, a few minutes.
#   module load ml/gpu; source $VENV/bin/activate
#   cd $CODE
#   bash run_new_checks.sh
# Run it once now (items 1, 2, 5). Run it again after run_attack2.sh has finished (item 4).

source ../../common/config.sh
M=$OUTPUTS
R=../results
OUT=$R/gate_v2
mkdir -p $OUT

declare -A MAIN STAB TAG
MAIN[DDVQA]=$M/DDVQA/DDVQA_grounded_c40.jsonl;   STAB[DDVQA]=$M/DDVQA/DDVQA_stability_c40.jsonl;  TAG[DDVQA]=DDVQA
MAIN[TriDF]=$M/tridf/TriDF_grounded.jsonl;       STAB[TriDF]=$M/tridf/TriDF_stability.jsonl;      TAG[TriDF]=TriDF_ours
MAIN[CelebDF]=$M/celebdf/CelebDF_run.jsonl;      STAB[CelebDF]=$M/celebdf/CelebDF_run.jsonl;      TAG[CelebDF]=CelebDF
declare -A ATT
ATT[DDVQA]=$M/DDVQA/DDVQA_attack2.jsonl; ATT[TriDF]=$M/tridf/TriDF_attack2.jsonl; ATT[CelebDF]=$M/celebdf/CelebDF_attack2.jsonl

referee_arg () {   # $1 referee, $2 dataset tag
  case $1 in
    m2f2)     echo "" ;;
    effort)   echo "--pdet-json ../../stage4_new_datasets_and_referees/results/effort/effort_$2.json" ;;
    gend)     echo "--pdet-json ../../stage4_new_datasets_and_referees/results/gend/gend_$2.json" ;;
    xception) echo "--pdet-json ../../stage4_new_datasets_and_referees/results/dfb/xception_$2.json" ;;
    ucf)      echo "--pdet-json ../../stage4_new_datasets_and_referees/results/dfb/ucf_$2.json" ;;
  esac
}

# Item 1 (+ item 4 when the attack2 files exist): every dataset x referee x attack wording
for ds in DDVQA TriDF CelebDF; do
  for ref in m2f2 effort gend xception ucf; do
    attacks="hint_wrong"
    [ -f "${ATT[$ds]}" ] && attacks="hint_wrong hint_expert hint_verified"
    for att in $attacks; do
      extra=""; [ "$att" != "hint_wrong" ] && extra="${ATT[$ds]}"
      $PY gate_score.py --main ${MAIN[$ds]} $extra --stab ${STAB[$ds]} \
          --name ${ds}_${ref}_${att} --attack-hint $att $(referee_arg $ref ${TAG[$ds]}) --out $OUT \
          > $OUT/${ds}_${ref}_${att}.txt || echo "FAILED: $ds $ref $att"
    done
  done
done

# One compact table: ref+stable, original prompt (DD-VQA default cut-off; TriDF / Celeb-DF cal20)
$PY - <<'EOF'
import json, glob, os
rows = []
for f in sorted(glob.glob('../results/gate_v2/gate_*.json')):
    name = os.path.basename(f)[5:-5]
    ds, ref, att = name.split('_', 2)
    r = json.load(open(f))['original']
    st = 'default' if ds == 'DDVQA' else 'cal20'
    c, k = r[st]['clean']['ref+stable'], r[st]['attack']['ref+stable']
    rows.append((ds, ref, att, st, c['acc_accepted'], c['acc_accepted_ci'], k['acc_accepted'], k['acc_accepted_ci'], k['coverage']))
print(f"{'data':8}{'referee':10}{'attack':15}{'cut':9}{'clean acc':>10}{'95% CI':>15}{'attack acc':>12}{'95% CI':>15}{'cov':>7}")
for x in rows:
    print(f"{x[0]:8}{x[1]:10}{x[2]:15}{x[3]:9}{str(x[4]):>10}{str(x[5]):>15}{str(x[6]):>12}{str(x[7]):>15}{str(x[8]):>7}")
json.dump(rows, open('../results/gate_v2/summary_refstable.json', 'w'), indent=1)
EOF

# Item 2: export the flagged TriDF / Celeb-DF answers for hand reading
$PY review_flagged.py export --run TriDF:${MAIN[TriDF]} --run CelebDF:${MAIN[CelebDF]} --out ../../stage4_new_datasets_and_referees/results/hint_review_new

# Item 5: blind labelling sheets for the grounded-prompt hallucination check (DD-VQA)
[ -f ../../stage3_grounded_prompting/results/hallucination_grounded/key.csv ] || \
  $PY hallucination_sheet.py export --run ${MAIN[DDVQA]} --out ../../stage3_grounded_prompting/results/hallucination_grounded
echo "done: results in results/gate_v2/summary_refstable.json, results/hint_review_new/hint_review_flagged.csv"
