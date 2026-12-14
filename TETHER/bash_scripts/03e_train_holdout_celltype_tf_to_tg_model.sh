#!/bin/bash -l
#SBATCH --job-name=celltype_tf_tg
#SBATCH --output=LOGS/celltype_tf_tg/celltype_tf_tg_%j.log
#SBATCH --error=LOGS/celltype_tf_tg/celltype_tf_tg_%j.err
#SBATCH --time=48:00:00
#SBATCH --partition=dense
#SBATCH --nodes=1
# One A100. Each rank of the 4-GPU run 3992446 used about 103 GB.
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --signal=SIGUSR1@90
#SBATCH --open-mode=append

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

# Trains leave-one-out holdout models. 03d trains the full model without a holdout.
# Submit from the repository root (which contains LOGS):
#   sbatch --export=ALL,SPECIES=hg38 TETHER/bash_scripts/03e_train_holdout_celltype_tf_to_tg_model.sh \
#       --holdout_sample ENCODE_heart:heart_lv_adult_ENCDO575WHY
#
# HG38_SET=distinct_gt with HOLDOUT_BY_TASK=1: array task N holds out tissue N of the 12 distinct_gt tissues
# (list below) and names the run no_<tissue>. At most 6 jobs run at one time (%6):
#   sbatch --array=0-11%6 --export=ALL,SPECIES=hg38,HG38_SET=distinct_gt,HOLDOUT_BY_TASK=1 \
#       TETHER/bash_scripts/03e_train_holdout_celltype_tf_to_tg_model.sh
# SPECIES=mm10 with SLICE_SET=<name> and HOLDOUT_BY_TASK=1: array task N holds out tissue N of the six mm10 tissues
# (liver, kidney, skin, brain, hsc, mesc; all samples of a tissue together), with the hg38 distinct_gt model settings:
#   sbatch --array=0-5%5 --export=ALL,SPECIES=mm10,SLICE_SET=mm10_distinct_tissue,HOLDOUT_BY_TASK=1 \
#       TETHER/bash_scripts/03e_train_holdout_celltype_tf_to_tg_model.sh
# These runs use the model settings of the distinct_gt full model from 03d (job 4003314), so the holdout
# models compare directly with it. First submission: array job 4003957 (2026-11-24).

# Name the run after the held-out samples, e.g. holdout_heart_lv_adult_ENCDO575WHY.
HOLDOUT_NAMES=()
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    case "${args[i]}" in
        --holdout_sample) HOLDOUT_NAMES+=("${args[i + 1]#*:}") ;;
        --holdout_sample=*) value="${args[i]#*=}"; HOLDOUT_NAMES+=("${value#*:}") ;;
    esac
done
if [ "${#HOLDOUT_NAMES[@]}" -eq 0 ] && [ "${HOLDOUT_BY_TASK:-0}" != "1" ]; then
    echo "ERROR: give at least one --holdout_sample TISSUE:SAMPLE (use 03d for a run without a holdout)" >&2
    exit 1
fi
RUN_NAME="holdout_$(IFS=_; echo "${HOLDOUT_NAMES[*]}")"

SPECIES="${SPECIES:-mm10}"
EXTRA_ARGS=()
KEEP_ARGS=()
HOLDOUT_ARGS=()
HOLDOUTS=()
# Model settings of the earlier holdout runs; HG38_SET=distinct_gt replaces them.
MODEL_ARGS=(--lr 3.335e-5 --num_heads 4 --d_model 128)
if [ "$SPECIES" = "hg38" ]; then
DATASETS=(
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
    "GSE319044_lung_spleen_immune:Spleen-SMO-04"
    "GSE319044_lung_spleen_immune:Spleen-SMO-1"
)
# HG38_SET=distinct_gt (2026-11-23): one slice per ground truth, 13 cell types in 12 tissues; the same
# samples and --keep_slice list as 03d. See 03d for why these slices were chosen.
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
# Model settings of the distinct_gt full model (03d, job 4003314).
MODEL_ARGS=(--lr 6.67e-5 --num_heads 8 --d_model 64)
HOLDOUTS=(
        "liver|ENCODE_liver:liver_adult_ENCDO757VPQ"
        "pbmc|PBMC_10k_multiome:pbmc_10k"
        "orofacial|GSE249497_embryonic_orofacial:CS13_01"
        "femur|GSE260926_fetal_femur:E72"
        "lung|ENCODE_lung:lung_child_ENCDO575EGL"
        "bone_marrow|GSE194122_bone_marrow:s1d1"
        "epidermis|GSE207335_epidermis:S2"
        "spleen|GSE319044_lung_spleen_immune:Spleen-SMO-1"
        "bile_duct|ENCODE_bile_duct:bile_duct_adult_ENCDO575WHY"
        "colon|ENCODE_colon:colon_adult_ENCDO186XRB"
        "heart|ENCODE_heart:heart_lv_adult_ENCDO411EVD"
        "pancreas|ENCODE_pancreas:pancreas_adult_ENCDO221IPH"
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
if [ -n "${SLICE_SET:-}" ]; then
    # Tissue holdouts of the mm10 slice sets (all samples of a tissue together), with the model settings of the
    # hg38 distinct_gt runs (03d defaults).
    MODEL_ARGS=(--lr 6.67e-5 --num_heads 8 --d_model 64)
    HOLDOUTS=(
        "liver|mouse_liver:liver_sample"
        "kidney|kidney:Ctrl_4weeks_1 kidney:Ctrl_4weeks_2 kidney:Ctrl_6months_1"
        "skin|GSE140203_shareseq:skin_late_anagen"
        "brain|GSE140203_shareseq:shareseq_brain 10x_E18_mouse_brain:E18_brain"
        "hsc|GSE246464_HSC:young_rep1 GSE246464_HSC:young_rep2 GSE246464_HSC:old_rep1 GSE246464_HSC:old_rep2"
        "mesc|mESC:E7.5_rep1 mESC:E7.5_rep2 mESC:E8.0_rep1 mESC:E8.0_rep2 mESC:E8.5_rep1 mESC:E8.5_rep2"
    )
fi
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

# HOLDOUT_BY_TASK=1: array task N holds out entry N of HOLDOUTS ("name|TISSUE:SAMPLE [TISSUE:SAMPLE ...]")
# and names the run no_<name><RUN_SUFFIX> (RUN_SUFFIX is empty by default, e.g. RUN_SUFFIX=_sw05).
if [ "${HOLDOUT_BY_TASK:-0}" = "1" ]; then
    if [ "${#HOLDOUTS[@]}" -eq 0 ]; then
        echo "ERROR: HOLDOUT_BY_TASK=1 needs HG38_SET=distinct_gt (hg38) or SLICE_SET (mm10)" >&2
        exit 1
    fi
    TASK_ID="${SLURM_ARRAY_TASK_ID:?HOLDOUT_BY_TASK=1 needs an array job, e.g. --array=0-$((${#HOLDOUTS[@]} - 1))}"
    if [ "$TASK_ID" -ge "${#HOLDOUTS[@]}" ]; then
        echo "ERROR: array task ${TASK_ID} >= ${#HOLDOUTS[@]} holdouts" >&2
        exit 1
    fi
    entry="${HOLDOUTS[$TASK_ID]}"
    HOLDOUT_ARGS=()
    for spec in ${entry#*|}; do
        HOLDOUT_ARGS+=(--holdout_sample "$spec")
    done
    RUN_NAME="no_${entry%%|*}${RUN_SUFFIX:-}"
    echo "Holdout task ${TASK_ID}: ${HOLDOUT_ARGS[*]} --run_name ${RUN_NAME}"
fi
DATASET_ARGS=()
for dataset in "${DATASETS[@]}"; do
    DATASET_ARGS+=(--dataset "$dataset")
done

export TETHER_RUN_STAMP="${TETHER_RUN_STAMP:-$(date +%Y%m%d_%H%M%S_%6N)}"
# LR schedule (default --lr_schedule plateau_cosine): constant --lr until val/loss has not improved for
# --decay_patience epochs, then cosine decay to 1% of --lr over --decay_epochs epochs, then training stops.
# Before 2026-11-24 these scripts passed --plateau_patience 15, which only acts with --lr_schedule plateau,
# so the decay used the defaults (patience 5, 20 epochs). --epochs is only an upper limit.
srun python -u scripts/train_cached_tf_to_tg_celltype_model.py \
    --devices 1 \
    --species "$SPECIES" \
    "${DATASET_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" \
    "${KEEP_ARGS[@]}" \
    "${HOLDOUT_ARGS[@]}" \
    --max_cells_per_pair 50 \
    --max_peaks_per_tg 50 \
    --epochs 200 \
    --early_stopping_patience 200 \
    --decay_patience 15 \
    --decay_epochs 40 \
    "${MODEL_ARGS[@]}" \
    --dropout 0.01 \
    --num_cross_attn_layers 2 \
    --accelerator gpu \
    --batch_size 256 \
    --num_workers "${SLURM_CPUS_PER_TASK:-4}" \
    --run_name "$RUN_NAME" \
    --precision 32-true \
    --wandb_project celltype-TF-TG \
    "$@"
