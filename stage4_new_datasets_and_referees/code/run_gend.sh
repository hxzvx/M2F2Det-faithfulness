#!/bin/bash
#SBATCH -J gend
#SBATCH -p gpu
#SBATCH --account=acc-oarif
#SBATCH --qos=gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15G
#SBATCH --time=01:00:00
#SBATCH -o %x_%j.log
# GenD detector on DD-VQA, TriDF (our prepared images) and Celeb-DF. ~10-20 min.
# Submit from the project code folder:  sbatch run_gend.sh

cd "$SLURM_SUBMIT_DIR"
source ../../common/config.sh
module load ml/gpu
source $GEND_VENV/bin/activate
export HF_HOME="$HF_CACHE"
export PYTHONUNBUFFERED=1
G=$GEND
mkdir -p ../results/gend

python gend_score.py --gend-root $G --images $M2F2/utils/DDVQA_images/c40/test --out ../results/gend/gend_DDVQA.json || exit 1
python gend_score.py --gend-root $G --images $DATA/TriDF_m2f2/images --out ../results/gend/gend_TriDF_ours.json || exit 1
python gend_score.py --gend-root $G --images $DATA/CelebDF_m2f2/images --out ../results/gend/gend_CelebDF.json
echo "GenD done."
