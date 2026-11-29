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
source ../../common/config.sh
module load ml/gpu
source $VENV/bin/activate
export HF_HOME="$HF_CACHE"
export PYTHONUNBUFFERED=1

E=$EFFORT
W=$E/training/weights/effort_ffpp.pth
L=$E/preprocessing/shape_predictor_81_face_landmarks.dat
mkdir -p ../results/effort

python effort_score.py --effort-root $E --weights $W --landmarks $L \
    --images $M2F2/utils/DDVQA_images/c40/test --out ../results/effort/effort_DDVQA.json || exit 1
python effort_score.py --effort-root $E --weights $W --landmarks $L \
    --images $DATA/checks/tridf_orig --out ../results/effort/effort_TriDF_orig.json || exit 1
python effort_score.py --effort-root $E --weights $W --landmarks $L \
    --images $DATA/TriDF_m2f2/images --out ../results/effort/effort_TriDF_ours.json
echo "Effort done."
