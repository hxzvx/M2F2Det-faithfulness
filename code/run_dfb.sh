#!/bin/bash
#SBATCH -J dfb
#SBATCH -p gpu
#SBATCH --account=acc-oarif
#SBATCH --qos=gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15G
#SBATCH --time=01:00:00
#SBATCH -o %x_%j.log
# Xception and UCF (DeepfakeBench FF++ c23 checkpoints) on DD-VQA, TriDF (our images) and Celeb-DF. ~15-20 min.
# Submit from the project code folder:  sbatch run_dfb.sh

cd "$SLURM_SUBMIT_DIR"
module load ml/gpu
source /shared/g00111314/envs/mlr512/bin/activate
export PYTHONUNBUFFERED=1
R=/shared/g00111314/projects/DeepfakeBench
mkdir -p ../results/dfb

for det in xception ucf; do
  for pair in "DDVQA:/shared/g00111314/projects/M2F2_Det/utils/DDVQA_images/c40/test" \
              "TriDF_ours:/shared/g00111314/data/TriDF_m2f2/images" \
              "CelebDF:/shared/g00111314/data/CelebDF_m2f2/images"; do
    name=${pair%%:*}; dir=${pair#*:}
    if [ -f ../results/dfb/${det}_${name}.json ]; then echo "skip ${det} ${name} (done)"; continue; fi
    python dfb_score.py --dfb-root $R --detector $det --images $dir --out ../results/dfb/${det}_${name}.json || exit 1
  done
done
echo "DeepfakeBench detectors done."
