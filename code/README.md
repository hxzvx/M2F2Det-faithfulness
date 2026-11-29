# code/

All scripts of the project, kept flat because several of them import each other (`verdicts.py`,
`train_common.py`, `fusion_check.py`, `grounded_prompt_v3.py`).

- `run_*.sh` are the job files used for every result: Slurm GPU jobs (`sbatch run_x.sh`) or CPU runs (`bash run_x.sh`).
- `check_numbers.sh` and `train_demo.sh` run on any computer from the saved outputs (no GPU).
- `archive/` holds earlier versions of three scripts; `extra/` the first hint-test version.

The table "Code by report section" in the main README lists every script, its job file and its results folder.
