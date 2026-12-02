#!/bin/bash -l
#SBATCH --job-name=celltype_swap
#SBATCH --output=LOGS/celltype_swap/%x_%A_%a.log
#SBATCH --error=LOGS/celltype_swap/%x_%A_%a.err
#SBATCH --time=03:00:00
#SBATCH --partition=dense
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --array=0-11

# Cell-type swap test: each held-out slice's edges scored with the cells of every other
# cell type of its sample (celltype_swap_scores.py). Epidermis S2 has one cell type, so
# it is not in the list. Submit from the repository root (which contains LOGS):
#   sbatch TETHER/scripts/model_evaluation/run_celltype_swap_scores.sh [extra args]
set -eo pipefail
PROJECT_DIR=/gpfs/Labs/Uzun/SCRIPTS/PROJECTS/2024.SINGLE_CELL_GRN_INFERENCE.MOELLER/TETHER
conda activate my_env

TISSUE_LIST=("Liver" "PBMC" "Orofacial" "Femur" "Lung" "Bone Marrow HSPCs" "Bone Marrow Erythroid" \
             "Spleen" "Bile Duct" "Colon" "Heart" "Pancreas")
TISSUE="${TISSUE_LIST[${SLURM_ARRAY_TASK_ID:-0}]}"
echo "Host: $(hostname)  Job: ${SLURM_JOB_ID:-local}  Tissue: ${TISSUE}"

python "${PROJECT_DIR}/scripts/model_evaluation/celltype_swap_scores.py" \
    --tissue "${TISSUE}" --num_workers "${SLURM_CPUS_PER_TASK:-8}" "$@"
