#!/bin/bash -l
#SBATCH --job-name=celltype_tf_tg
#SBATCH --output=LOGS/celltype_tf_tg/celltype_tf_tg_%j.log
#SBATCH --error=LOGS/celltype_tf_tg/celltype_tf_tg_%j.err
#SBATCH --time=32:00:00
#SBATCH --partition=dense
#SBATCH --nodes=1
# DDP on the 4 A100s of one dense node: one task per GPU (Lightning reads the srun tasks).
# For one GPU: sbatch --gres=gpu:a100:1 --ntasks-per-node=1 --mem=128G ...
#SBATCH --gres=gpu:a100:4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=24
# Every rank loads all sample caches; the 1-GPU run needed < 128 GB.
#SBATCH --mem=768G
#SBATCH --signal=SIGUSR1@90
# A requeued job reuses the same log files; append so the earlier attempt is kept.
#SBATCH --open-mode=append

# Trains from the per-sample caches built by 03c_build_celltype_data.sh.
# Submit from the repository root (which contains LOGS):
#   sbatch TETHER/bash_scripts/03d_train_cached_celltype_tf_to_tg_model.sh
# To start as soon as every cache job succeeds:
#   sbatch --dependency=afterok:<03c array job ID> TETHER/bash_scripts/03d_train_cached_celltype_tf_to_tg_model.sh
# Extra CLI arguments override the defaults below.
# SPECIES selects the datasets (default mm10), and must match the 03c run that built the caches:
#   sbatch --export=ALL,SPECIES=hg38 TETHER/bash_scripts/03d_train_cached_celltype_tf_to_tg_model.sh
# SLICE_SET=<name> trains on the slices of bash_scripts/slice_sets/<name>.tsv (for example the mm10 set):
#   sbatch --gres=gpu:a100:1 --ntasks-per-node=1 --mem=128G --export=ALL,SPECIES=mm10,SLICE_SET=mm10_distinct_tissue \
#       TETHER/bash_scripts/03d_train_cached_celltype_tf_to_tg_model.sh --run_name mm10_distinct_tissue_slow_decay
# HG38_SET=distinct_gt trains on one slice per ground truth (13 slices, 12 samples; see the list below):
#   sbatch --export=ALL,SPECIES=hg38,HG38_SET=distinct_gt TETHER/bash_scripts/03d_train_cached_celltype_tf_to_tg_model.sh --run_name distinct_gt
#
# --species, --max_cells_per_pair, --max_peaks_per_tg and the other preprocessing
# settings must match 03c. The job stops early and lists the expected cache paths
# if any sample has no complete cache.
#
# Cell types of a --holdout_sample that also appear in another sample's training
# split are held out of training automatically. Add --holdout_celltype for more,
# or --no-auto_holdout_celltypes to turn this off.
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
KEEP_ARGS=()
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
KEEP_ARGS=(
    --keep_slice "ENCODE_liver:liver_adult_ENCDO757VPQ:Hepatocytes"
    --keep_slice "PBMC_10k_multiome:pbmc_10k:Monocytes"
    --keep_slice "GSE249497_embryonic_orofacial:CS13_01:Neural_progenitors"
    --keep_slice "GSE260926_fetal_femur:E72:Perichondrium"
    --keep_slice "ENCODE_lung:lung_child_ENCDO575EGL:Fibroblasts"
    --keep_slice "GSE194122_bone_marrow:s1d1:HSPCs"
    --keep_slice "GSE194122_bone_marrow:s1d1:Erythroid_cells"
    --keep_slice "GSE207335_epidermis:S2:Keratinocytes"
    --keep_slice "GSE319044_lung_spleen_immune:Spleen-SMO-1:B_cells"
    --keep_slice "ENCODE_bile_duct:bile_duct_adult_ENCDO575WHY:T_cells"
    --keep_slice "ENCODE_colon:colon_adult_ENCDO186XRB:Plasma_cells"
    --keep_slice "ENCODE_heart:heart_lv_adult_ENCDO411EVD:Cardiomyocytes"
    --keep_slice "ENCODE_pancreas:pancreas_adult_ENCDO221IPH:Pancreatic_exocrine_cells"
)
fi
# Must match 03c: the TF-DNA checkpoint is part of the sample cache key.
EXTRA_ARGS=(--tf_dna_checkpoint "$PROJECT_DIR/checkpoints/tf_dna_hg38_3930720/epoch_18.ckpt")
elif [ "$SPECIES" = "mm10" ]; then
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
# Must match 03c: the TF-DNA checkpoint is part of the sample cache key.
EXTRA_ARGS=(--tf_dna_checkpoint "$PROJECT_DIR/checkpoints/tf_dna_mm10_3928135/epoch_19.ckpt")
else
    echo "ERROR: SPECIES must be mm10 or hg38, not ${SPECIES}" >&2
    exit 1
fi
# SLICE_SET=<name> trains on the slices in bash_scripts/slice_sets/<name>.tsv only (one TISSUE:SAMPLE:CELLTYPE
# per line, "#" starts a comment). The samples of the file replace DATASETS, and each line becomes a --keep_slice.
if [ -n "${SLICE_SET:-}" ]; then
    SLICE_FILE="$PROJECT_DIR/bash_scripts/slice_sets/${SLICE_SET}.tsv"
    if [ ! -f "$SLICE_FILE" ]; then
        echo "ERROR: no slice set file $SLICE_FILE" >&2
        exit 1
    fi
    KEEP_ARGS=()
    DATASETS=()
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line%%#*}"
        line="$(echo "$line" | sed 's/[[:space:]]*$//')"
        [ -z "$line" ] && continue
        KEEP_ARGS+=(--keep_slice "$line")
        sample="${line%:*}"
        [[ " ${DATASETS[*]} " == *" $sample "* ]] || DATASETS+=("$sample")
    done < "$SLICE_FILE"
    echo "SLICE_SET ${SLICE_SET}: $((${#KEEP_ARGS[@]} / 2)) slices in ${#DATASETS[@]} samples"
    # slice_sets/<name>.groups.tsv (TISSUE:SAMPLE<TAB>GROUP), if present, gives each sample a --sample_group
    # (the training script applies --sample_weight_power to the group sizes).
    GROUP_FILE="$PROJECT_DIR/bash_scripts/slice_sets/${SLICE_SET}.groups.tsv"
    if [ -f "$GROUP_FILE" ]; then
        while IFS=$'\t' read -r source group || [ -n "$source" ]; do
            source="${source%%#*}"
            [ -z "$source" ] && continue
            KEEP_ARGS+=(--sample_group "${source}=${group}")
        done < "$GROUP_FILE"
        echo "Sample groups from ${GROUP_FILE}"
    fi
fi
# DATASETS_OVERRIDE (space-separated "dataset:sample" entries) replaces the list above, e.g. for a
# control run on a subset. Set it in the submitting shell and keep ALL in --export:
#   DATASETS_OVERRIDE="ENCODE_adrenal:adrenal_adult_ENCDO221IPH ENCODE_colon:colon_adult_ENCDO856ZOJ" \
#       sbatch --export=ALL,SPECIES=hg38 TETHER/bash_scripts/03d_train_cached_celltype_tf_to_tg_model.sh
if [ -n "${DATASETS_OVERRIDE:-}" ]; then
    read -r -a DATASETS <<< "$DATASETS_OVERRIDE"
    echo "DATASETS_OVERRIDE: ${DATASETS[*]}"
fi
DATASET_ARGS=()
for dataset in "${DATASETS[@]}"; do
    DATASET_ARGS+=(--dataset "$dataset")
done

# One GPU per srun task. All ranks must share one run directory: give them one time stamp.
NGPU="${SLURM_NTASKS:-1}"
export TETHER_RUN_STAMP="${TETHER_RUN_STAMP:-$(date +%Y%m%d_%H%M%S_%6N)}"
# --batch_size is per GPU; keep the global batch at GLOBAL_BATCH edges per optimizer step.
GLOBAL_BATCH=256
if (( GLOBAL_BATCH % NGPU )); then
    echo "ERROR: GLOBAL_BATCH ${GLOBAL_BATCH} is not divisible by ${NGPU} GPUs" >&2
    exit 1
fi
# LR schedule (default --lr_schedule plateau_cosine): constant --lr until val/loss has not improved for
# --decay_patience epochs, then cosine decay to 1% of --lr over --decay_epochs epochs, then training stops.
# Before 2026-11-24 these scripts passed --plateau_patience 15, which only acts with --lr_schedule plateau,
# so the decay used the defaults (patience 5, 20 epochs). --epochs is only an upper limit.
srun python -u scripts/train_cached_tf_to_tg_celltype_model.py \
    --devices "$NGPU" \
    --species "$SPECIES" \
    "${DATASET_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" \
    "${KEEP_ARGS[@]}" \
    --max_cells_per_pair 50 \
    --max_peaks_per_tg 50 \
    --epochs 200 \
    --early_stopping_patience 200 \
    --decay_patience 15 \
    --decay_epochs 40 \
    --lr 6.67e-5 \
    --dropout 0.01 \
    --num_heads 8 \
    --d_model 64 \
    --num_cross_attn_layers 2 \
    --accelerator gpu \
    --batch_size $((GLOBAL_BATCH / NGPU)) \
    --num_workers "${SLURM_CPUS_PER_TASK:-4}" \
    --run_name "long_training" \
    --precision 32-true \
    --wandb_project celltype-TF-TG \
    "$@"
