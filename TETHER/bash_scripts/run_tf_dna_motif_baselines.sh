#!/bin/bash -l
#SBATCH --job-name=tf_dna_motif_baselines
#SBATCH --output=LOGS/tf_dna_motif_baselines/%x_%j.log
#SBATCH --error=LOGS/tf_dna_motif_baselines/%x_%j.err
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=08:00:00

# HOMER known-motif and CIS-BP sliding-window baselines for the TF-DNA model
# (scripts/model_evaluation/tf_dna_motif_baselines.py). Submit from the repository root:
#   mkdir -p LOGS/tf_dna_motif_baselines
#   sbatch TETHER/bash_scripts/run_tf_dna_motif_baselines.sh test_set --species hg38
#   sbatch --cpus-per-task=8 --mem=16G --time=1:00:00 TETHER/bash_scripts/run_tf_dna_motif_baselines.sh cutrun
set -eo pipefail
if [[ -z "${SLURM_JOB_ID:-}" || "$(hostname)" == *hgtw* ]]; then
    echo "Submit with sbatch; this script must run on a compute node." >&2
    exit 1
fi

PROJECT_DIR=/gpfs/Labs/Uzun/SCRIPTS/PROJECTS/2024.SINGLE_CELL_GRN_INFERENCE.MOELLER/TETHER
source activate my_env
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

echo "Host: $(hostname)  Job: ${SLURM_JOB_ID}"
python "${PROJECT_DIR}/scripts/model_evaluation/tf_dna_motif_baselines.py" \
    --n_jobs "${SLURM_CPUS_PER_TASK:-8}" \
    "$@"
