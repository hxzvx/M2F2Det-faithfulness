#!/bin/bash
#SBATCH -J checks
#SBATCH -p gpu
#SBATCH --account=acc-oarif
#SBATCH --qos=gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15G
#SBATCH --time=02:00:00
#SBATCH -o %x_%j.log
# Detector-only runs on the three check folders made by check_variants.py (~30-45 min, mostly model loading).
# Submit from the M2F2_Det folder:  sbatch run_checks.sh
# Needs in that folder: config.sh and detector_map_extract_v2.py

cd "$SLURM_SUBMIT_DIR"
source ./config.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export HF_HOME="$HF_CACHE"
export PYTHONPATH="$(pwd):$PYTHONPATH"
export PYTHONUNBUFFERED=1

C=/shared/g00111314/data/checks
for v in ddvqa_reenc tridf_orig tridf_crop; do
  if [ ! -f outputs/checks/$v/mb_c40_test.npz ]; then
    python detector_map_extract_v2.py --image-dir $C/$v --out-dir outputs/checks/$v || exit 1
  fi
done
echo "All checks done."
