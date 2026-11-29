#!/bin/bash
#SBATCH -J hidden_probe
#SBATCH -p gpu
#SBATCH --account=acc-oarif
#SBATCH --qos=gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH -o %x_%j.log
# Training extension 5 (GPU ~30-45 min, then CPU ~5 min): does M2F2-Det know more than it says?
# Saves the model's hidden state (no hint) for DD-VQA test, TriDF and Celeb-DF, then trains linear probes.
# Submit from the M2F2_Det folder (needs extract_hidden.py and grounded_prompt_v3.py there):
#   cp /shared/g00111314/projects/M2F2Det_faithfulness_project/code/{extract_hidden.py,run_hidden_probe.sh} .
#   sbatch run_hidden_probe.sh
# Writes outputs/hidden/hidden_*.npz and <project>/results/hidden_probe/ (new files only).
cd "$SLURM_SUBMIT_DIR"
source ./config.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export HF_HOME="$HF_CACHE"
export PYTHONPATH="$(pwd):$PYTHONPATH"
export PYTHONUNBUFFERED=1
CODE=/shared/g00111314/projects/M2F2Det_faithfulness_project/code
VENV_PY=/shared/g00111314/envs/mlr512/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv
python -u extract_hidden.py --out-dir outputs/hidden \
    --set DDVQA=utils/DDVQA_images/c40/test \
    --set TriDF=/shared/g00111314/data/TriDF_m2f2/images \
    --set CelebDF=/shared/g00111314/data/CelebDF_m2f2/images || exit 1
conda deactivate
module load ml/gpu 2>/dev/null
O=$(pwd)/outputs
cd $CODE
$VENV_PY -u hidden_probe.py \
    --data DDVQA=$O/hidden/hidden_DDVQA.npz=$O/DDVQA/DDVQA_grounded_c40.jsonl --grouped DDVQA \
    --data TriDF=$O/hidden/hidden_TriDF.npz=$O/tridf/TriDF_grounded.jsonl \
    --data CelebDF=$O/hidden/hidden_CelebDF.npz=$O/celebdf/CelebDF_run.jsonl \
    --out ../results/hidden_probe || exit 1
echo "hidden_probe done: send me results/hidden_probe/hidden_probe_summary.txt and hidden_probe_layers.png"
