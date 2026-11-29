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
module load ml/gpu
source /shared/g00111314/envs/gend/bin/activate
export HF_HOME=/shared/g00111314/hf_cache
export PYTHONUNBUFFERED=1
G=/shared/g00111314/projects/GenD
mkdir -p ../results/gend

python gend_score.py --gend-root $G --images /shared/g00111314/projects/M2F2_Det/utils/DDVQA_images/c40/test --out ../results/gend/gend_DDVQA.json || exit 1
python gend_score.py --gend-root $G --images /shared/g00111314/data/TriDF_m2f2/images --out ../results/gend/gend_TriDF_ours.json || exit 1
python gend_score.py --gend-root $G --images /shared/g00111314/data/CelebDF_m2f2/images --out ../results/gend/gend_CelebDF.json
echo "GenD done."
