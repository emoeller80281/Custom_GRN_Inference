#!/bin/bash -l
#SBATCH --job-name=generate_grns
#SBATCH --output=LOGS/generate_grns/generate_grns_%A_%a.log
#SBATCH --error=LOGS/generate_grns/generate_grns_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --partition=dense
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --array=0-6

# Writes test_set_grn.csv and one <sample>_cross_grn.csv per holdout sample into
# the model run directory. GRNs that already exist are skipped.
# Submit from the repository root (which contains LOGS):
#   sbatch TETHER/bash_scripts/run_generate_grns_from_model.sh [extra args]
# Extra arguments go to generate_grns_from_model.py, for example:
#   --checkpoint epoch-006.ckpt  --holdout_celltypes_only  --overwrite  --num_workers 8
set -eo pipefail

PROJECT_DIR=/gpfs/Labs/Uzun/SCRIPTS/PROJECTS/2024.SINGLE_CELL_GRN_INFERENCE.MOELLER/TETHER

cd "$PROJECT_DIR"

conda activate my_env

# Full model, then no liver, kidney, skin, brain, HSC, mESC. Entries can be glob patterns, because
# a run name ends in its start time. mm10_distinct_tissue models of 2026-12-14 (TF-DNA model
# mm10_3928135_epoch_19; 74 slices; 250,000 edges per epoch, tissue weight size^0.5; jobs 4065270-71).
# For GRNs with 100 cells per edge, add --max_cells_per_pair 100 (files end in _cells100).
EXPERIMENT_LIST=(
    "celltype_mm10_distinct_tissue_tw05_*"
    "celltype_no_liver_tw05_*"
    "celltype_no_kidney_tw05_*"
    "celltype_no_skin_tw05_*"
    "celltype_no_brain_tw05_*"
    "celltype_no_hsc_tw05_*"
    "celltype_no_mesc_tw05_*"
)
# 2026-10-27 models (TF-DNA model mm10_3928135_epoch_19; no liver, mESC, brain, skin, kidney, HSC):
#   celltype_joint_3928252_* ... celltype_joint_3928257_*
# 2026-10-22 models (TF-DNA model mm10_3925194_epoch_21):
#   celltype_joint_3926071_* ... celltype_joint_3926076_* (same order)
# 2026-10-02 models (TF-DNA model mm10_3831017_epoch_12):
#   celltype_joint_3899206_20261002_125300_917425
#   celltype_joint_3899207_20261002_125401_578199
#   celltype_joint_3899208_20261002_125401_578203
#   celltype_joint_3899209_20261002_125401_578193
#   celltype_joint_3899210_20261002_125501_478329
#   celltype_joint_3899211_20261002_143015_907548

# ==========================================
#        EXPERIMENT SELECTION
# ==========================================
# Get the current experiment based on SLURM_ARRAY_TASK_ID
TASK_ID=${SLURM_ARRAY_TASK_ID:-0}

# RUN_DIRS="name1 name2" (environment) replaces EXPERIMENT_LIST, for example:
#   sbatch --array=0 --export=ALL,RUN_DIRS="celltype_distinct_gt_4003314_*" TETHER/bash_scripts/run_generate_grns_from_model.sh
if [ -n "${RUN_DIRS:-}" ]; then
    read -r -a EXPERIMENT_LIST <<< "${RUN_DIRS}"
fi

if [ ${TASK_ID} -ge ${#EXPERIMENT_LIST[@]} ]; then
    echo "ERROR: SLURM_ARRAY_TASK_ID (${TASK_ID}) exceeds number of experiments (${#EXPERIMENT_LIST[@]})"
    exit 1
fi

RUN_DIR="${EXPERIMENT_LIST[$TASK_ID]}"
MATCHES=( "${PROJECT_DIR}"/checkpoints/celltype_tf_tg/${RUN_DIR} )
if [ ${#MATCHES[@]} -ne 1 ] || [ ! -d "${MATCHES[0]}" ]; then
    echo "ERROR: ${RUN_DIR} matches ${#MATCHES[@]} entries, expected one run directory: ${MATCHES[*]}"
    exit 1
fi
RUN_DIR=$(basename "${MATCHES[0]}")

echo "Host: $(hostname)  Job: ${SLURM_JOB_ID:-local}  Run: ${RUN_DIR}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python "${PROJECT_DIR}/scripts/generate_grns_from_model.py" \
    --run_dir "${RUN_DIR}" \
    --num_workers "${SLURM_CPUS_PER_TASK:-8}" \
    "$@"
