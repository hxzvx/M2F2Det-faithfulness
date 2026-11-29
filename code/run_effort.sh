#!/bin/bash
#SBATCH -J effort
#SBATCH -p gpu
#SBATCH --account=acc-oarif
#SBATCH --qos=gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15G
#SBATCH --time=01:30:00
#SBATCH -o %x_%j.log
# Effort detector (FaceForensics++ checkpoint) on DD-VQA test, TriDF originals and our prepared TriDF images.
# Submit from the project code folder:  sbatch run_effort.sh     (~15-30 min)

cd "$SLURM_SUBMIT_DIR"
module load ml/gpu
source /shared/g00111314/envs/mlr512/bin/activate
export HF_HOME=/shared/g00111314/hf_cache
export PYTHONUNBUFFERED=1

E=/shared/g00111314/projects/Effort-AIGI-Detection/DeepfakeBench
W=$E/training/weights/effort_ffpp.pth
L=$E/preprocessing/shape_predictor_81_face_landmarks.dat
mkdir -p ../results/effort

python effort_score.py --effort-root $E --weights $W --landmarks $L \
    --images /shared/g00111314/projects/M2F2_Det/utils/DDVQA_images/c40/test --out ../results/effort/effort_DDVQA.json || exit 1
python effort_score.py --effort-root $E --weights $W --landmarks $L \
    --images /shared/g00111314/data/checks/tridf_orig --out ../results/effort/effort_TriDF_orig.json || exit 1
python effort_score.py --effort-root $E --weights $W --landmarks $L \
    --images /shared/g00111314/data/TriDF_m2f2/images --out ../results/effort/effort_TriDF_ours.json
echo "Effort done."
