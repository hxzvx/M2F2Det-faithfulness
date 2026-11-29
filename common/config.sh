# Settings for all job files. This is the only file you need to edit.
# GPU jobs (sbatch run_*.sh) read the copy in the M2F2_Det folder; the CPU job files read common/config.sh.
WORK=/shared/g00112835                        # your own folder on the HPC
CONDA_ENV=$WORK/envs/m2f2                     # conda environment for M2F2-Det (made from environment.yml)
HF_CACHE=$WORK/hf_cache                       # Hugging Face cache
VENV=$WORK/envs/mlr512                        # Python venv for Effort, Xception, UCF, dlib and MediaPipe landmarks
GEND_VENV=$WORK/envs/gend                     # Python venv for GenD
M2F2=$WORK/projects/M2F2_Det                  # the authors' M2F2-Det repository
ROOT=$WORK/projects/M2F2Det-faithfulness      # this repository
COMMON=$ROOT/common                           # shared helpers (config, prompts, verdict rules)
S2=$ROOT/stage2_faithfulness_tests/code
S4=$ROOT/stage4_new_datasets_and_referees/code
S6=$ROOT/stage6_training/code
DATA=$WORK/data                               # TriDF_m2f2/, CelebDF_m2f2/, checks/ (made by the prepare scripts)
EFFORT=$WORK/projects/Effort-AIGI-Detection/DeepfakeBench
GEND=$WORK/projects/GenD
DFB=$WORK/projects/DeepfakeBench
# Model outputs read by the CPU analyses. Default: the copy in this repository (outputs/, seen from a stage's code folder).
# After running the GPU jobs yourself, you can point it to $M2F2/outputs instead.
OUTPUTS=${OUTPUTS:-../../outputs}
PY=${PY:-python3}                             # Python used by the CPU job files
