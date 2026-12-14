#!/bin/bash -l
#SBATCH --job-name=celltype_data
#SBATCH --output=LOGS/build_tf_tg_cache/celltype_data_%A_%a.log
#SBATCH --error=LOGS/build_tf_tg_cache/celltype_data_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --partition=dense
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --array=0-21%9

# Builds one sample cache (prepared edges + TF-DNA binding scores) per array task.
# Submit from the repository root (which contains LOGS):
#   sbatch TETHER/bash_scripts/03c_build_celltype_data.sh
# Rebuild only some samples by index, for example: sbatch --array=3,7 ...
# Keep --array in sync with the length of DATASETS.
# SPECIES selects the dataset list (default mm10). The --array=0-21%9 directive above is for the
# 22 hg38 samples:
#   sbatch --export=ALL,SPECIES=hg38 TETHER/bash_scripts/03c_build_celltype_data.sh
# HG38_SET=distinct_gt selects the 12 samples of the one-slice-per-GT set (complete caches are skipped):
#   sbatch --array=0-11 --export=ALL,SPECIES=hg38,HG38_SET=distinct_gt TETHER/bash_scripts/03c_build_celltype_data.sh
# For the 17 mm10 samples, override it:
#   sbatch --array=0-16%9 TETHER/bash_scripts/03c_build_celltype_data.sh
# Samples are read from data/processed/<species>/<tissue>/<sample>/multiome_processed.h5mu.
#
# The preprocessing settings below select the cache. They must match the ones in
# 03d_train_cached_celltype_tf_to_tg_model.sh, or training cannot find the caches.
set -eo pipefail
PROJECT_DIR="/gpfs/Labs/Uzun/SCRIPTS/PROJECTS/2024.SINGLE_CELL_GRN_INFERENCE.MOELLER/TETHER"
cd "$PROJECT_DIR"
source activate my_env
set -u
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

SPECIES="${SPECIES:-mm10}"
EXTRA_ARGS=()
if [ "$SPECIES" = "hg38" ]; then
DATASETS=(
    # Third hg38 test (2026-11-17): two samples per tissue; bile duct and vena cava have one.
    "ENCODE_adrenal:adrenal_adult_ENCDO221IPH"
    "ENCODE_adrenal:adrenal_adult_ENCDO856ZOJ"
    "ENCODE_bile_duct:bile_duct_adult_ENCDO575WHY"
    "ENCODE_colon:colon_adult_ENCDO856ZOJ"
    "ENCODE_colon:colon_adult_ENCDO186XRB"
    "ENCODE_fallopian_tube:fallopian_tube_adult_ENCDO411EVD"
    "ENCODE_fallopian_tube:fallopian_tube_adult_ENCDO856ZOJ"
    "ENCODE_heart:heart_lv_adult_ENCDO575WHY"
    "ENCODE_heart:heart_lv_adult_ENCDO411EVD"
    "ENCODE_lung:lung_adult_ENCDO528BHB"
    "ENCODE_lung:lung_child_ENCDO575EGL"
    "ENCODE_pancreas:pancreas_adult_ENCDO221IPH"
    "ENCODE_pancreas:pancreas_child_ENCDO575EGL"
    "ENCODE_vena_cava:vena_cava_adult_ENCDO221IPH"
    "GSE194122_bone_marrow:s1d1"
    "GSE194122_bone_marrow:s1d2"
    "GSE207335_epidermis:S1"
    "GSE207335_epidermis:S2"
    "GSE240061_muscle_pre_exercise:Ex-1_Pre_tr1"
    "GSE240061_muscle_pre_exercise:Ex-1_Pre_tr2"
    # GSE277326_retina_macula_rpe (Retina_donor1, Retina_donor2) is left out: no slice passes the cache
    # filters (rods: density 0.66 and 0.75 > --max_gt_density 0.60), and the cache build then stops.
    "GSE319044_lung_spleen_immune:Spleen-SMO-04"
    "GSE319044_lung_spleen_immune:Spleen-SMO-1"
)
# HG38_SET=distinct_gt (2026-11-23): one slice per ground truth, 13 cell types in 12 tissues. No two kept
# slices share a GT source set (macrophages = monocytes, keratinocytes = surface epithelium and the fibroblast
# versions count as one), so a held-out cell type has no copy of its labels in training. 03d keeps only
# these slices (--keep_slice); the caches still hold every slice of each sample.
if [ "${HG38_SET:-}" = "distinct_gt" ]; then
DATASETS=(
    "ENCODE_liver:liver_adult_ENCDO757VPQ"           # Hepatocytes
    "PBMC_10k_multiome:pbmc_10k"                     # Monocytes
    "GSE249497_embryonic_orofacial:CS13_01"          # Neural progenitors
    "GSE260926_fetal_femur:E72"                      # Perichondrium
    "ENCODE_lung:lung_child_ENCDO575EGL"             # Fibroblasts
    "GSE194122_bone_marrow:s1d1"                     # HSPCs, Erythroid cells
    "GSE207335_epidermis:S2"                         # Keratinocytes
    "GSE319044_lung_spleen_immune:Spleen-SMO-1"      # B cells
    "ENCODE_bile_duct:bile_duct_adult_ENCDO575WHY"   # T cells
    "ENCODE_colon:colon_adult_ENCDO186XRB"           # Plasma cells
    "ENCODE_heart:heart_lv_adult_ENCDO411EVD"        # Cardiomyocytes
    "ENCODE_pancreas:pancreas_adult_ENCDO221IPH"     # Pancreatic exocrine cells
)
fi
# TF-DNA model of the current hg38 TF cache (tf_dna_cache_site_merged_overlap_filtered)
EXTRA_ARGS=(--tf_dna_checkpoint "$PROJECT_DIR/checkpoints/tf_dna_hg38_3930720/epoch_18.ckpt")
else
DATASETS=(
    "mESC:E7.5_rep1"
    "mESC:E7.5_rep2"
    "mESC:E8.0_rep1"
    "mESC:E8.0_rep2"
    "mESC:E8.5_rep1"
    "mESC:E8.5_rep2"
    "kidney:Ctrl_4weeks_1"
    "kidney:Ctrl_4weeks_2"
    "kidney:Ctrl_6months_1"
    "GSE140203_shareseq:skin_late_anagen"
    "GSE140203_shareseq:shareseq_brain"
    "10x_E18_mouse_brain:E18_brain"
    "GSE246464_HSC:young_rep1"
    "GSE246464_HSC:young_rep2"
    "GSE246464_HSC:old_rep1"
    "GSE246464_HSC:old_rep2"
    "mouse_liver:liver_sample"
)
# TF-DNA model of the mm10 TF cache (tf_dna_cache_site_merged_overlap_filtered); without it the script
# default would be the old mm10_3831017_epoch_12.
EXTRA_ARGS=(--tf_dna_checkpoint "$PROJECT_DIR/checkpoints/tf_dna_mm10_3928135/epoch_19.ckpt")
fi

TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
if [ "$TASK_ID" -ge "${#DATASETS[@]}" ]; then
    echo "ERROR: array task ${TASK_ID} exceeds the ${#DATASETS[@]} configured datasets" >&2
    exit 1
fi
DATASET="${DATASETS[$TASK_ID]}"
echo "[INFO] Array task ${TASK_ID}: ${DATASET} on $(hostname)"

srun python -u scripts/build_tf_to_tg_celltype_data.py \
    --species "$SPECIES" \
    --dataset "$DATASET" \
    --max_cells_per_pair 50 \
    --max_peaks_per_tg 50 \
    --binding_chunk_size 512 \
    --num_workers "${SLURM_CPUS_PER_TASK:-4}" \
    "${EXTRA_ARGS[@]}" \
    "$@"
