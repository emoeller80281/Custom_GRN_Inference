import os
import sys
import argparse
from pathlib import Path

PROJECT_DIR = Path("/gpfs/Labs/Uzun/SCRIPTS/PROJECTS/2024.SINGLE_CELL_GRN_INFERENCE.MOELLER/TETHER")
sys.path.append(str(PROJECT_DIR))

DATA_DIR = Path("/gpfs/Labs/Uzun/SCRIPTS/PROJECTS/2024.SINGLE_CELL_GRN_INFERENCE.MOELLER/data")
CHKPT_DIR = PROJECT_DIR / "checkpoints"

# Default
species = "mm10"
cell_type="mESC"
sample_name="E7.5_rep1"

# Species is a property of the cell type, not an independent choice. The CLI entry points
# take --cell_type without --species, so the cache layout below has to be derivable from
# the cell type alone.
cell_type_to_species = {
    "mESC": "mm10",
    "mouse_liver": "mm10",
    "mouse_hepatocytes": "mm10",
    "iPSC": "hg38",
    "Macrophage": "hg38",
    "K562": "hg38",
}

# Dataset used when a job sets only the species. TF-DNA jobs need the species and no sample.
default_dataset_for_species = {
    "mm10": ("mESC", "E7.5_rep1"),
    "hg38": ("K562", "sample_1"),
}

# --- Environment overrides ---------------------------------------------------------
# Batch jobs set the dataset here instead of editing the block above
#
# Species follows a known cell type unless it is pinned explicitly, so overriding the cell
# type alone can never leave the pair inconsistent. A cell type that is not in
# cell_type_to_species needs an explicit species, because a default could be the wrong genome.
_env_cell_type = os.environ.get("cell_type")
_env_sample_name = os.environ.get("sample_name")
_env_species = os.environ.get("species")

if _env_species:
    species = _env_species
    assert species in default_dataset_for_species, \
        f"Invalid species: {species}. Select from: {sorted(default_dataset_for_species)}"
    if not _env_cell_type:
        cell_type, sample_name = default_dataset_for_species[species]
if _env_cell_type:
    cell_type = _env_cell_type
    if not _env_species:
        assert cell_type in cell_type_to_species, \
            f"Unknown cell type {cell_type!r}: set species as well, or add it to cell_type_to_species."
        species = cell_type_to_species[cell_type]
if _env_sample_name:
    sample_name = _env_sample_name

dataset_source = "environment" if (_env_cell_type or _env_sample_name or _env_species) else "config.py"

assert cell_type_to_species.get(cell_type, species) == species, \
    f"cell_type {cell_type!r} belongs to {cell_type_to_species[cell_type]}, but species is set to {species!r}."


def check_cache_dir_species(cache_dir: Path) -> None:
    """Stop if a TF-DNA cache directory is not under this job's species.

    The TF-DNA scripts take the species from the environment, and it defaults to mm10. Without
    this check, a job for another species that forgets to set it reads the mm10 ChIP-Atlas data,
    and writes it over the given cache.
    """
    if species not in Path(cache_dir).parts:
        raise ValueError(
            f"--cache_dir {cache_dir} is not under a {species!r} folder, but this job's species is "
            f"{species!r}. Set the species with sbatch --export=ALL,species=<species>, or correct the path."
        )


def describe_dataset() -> str:
    """One line naming the active dataset and where it came from, for job logs."""
    return f"{species}/{cell_type}/{sample_name} (from {dataset_source})"


def species_for_cell_type(cell_type_name: str) -> str:
    try:
        return cell_type_to_species[cell_type_name]
    except KeyError:
        raise ValueError(
            f"Unknown cell type {cell_type_name!r}. Add it to config.cell_type_to_species. "
            f"Known: {sorted(cell_type_to_species)}"
        ) from None


def species_cache_dir(species_name: str) -> Path:
    """cached_data/<species>/ -- the root everything cached now hangs off."""
    return PROJECT_DIR / "cached_data" / species_name


TF_DNA_CACHE_DIRNAME = "tf_dna_cache"
# TF-DNA cache of each species' current TF-DNA model: its TF table (tf_name_to_idx.csv), TF embeddings and
# masks are what TF-TG training and inference index with tf_idx, so they must be the model's own.
# hg38: hg38_3930720_epoch_18 was trained on the site-merged, overlap-filtered cache (1,047 TFs, 2026-10-30);
# the older hg38 tf_dna_cache/ (983 TFs) belongs to the previous model.
# mm10: both species now point at the site-merged, overlap-filtered cache. mm10_3928135 was trained on it
# (its W&B config records --cache_dir .../mm10/tf_dna_cache_site_merged_overlap_filtered), while this map
# said tf_dna_cache/ until 2026-12-16. For mm10 the two caches hold the same 443 TFs and byte-identical
# tf_name_to_idx.csv, tf_embeddings.pt, tf_masks.pt and tf_lengths.pt, so no TF-TG model or cache built off
# the old name is mis-indexed; they differ only in the peak universe (9,928,560 vs 8,739,106 peaks) and the
# edge set, which is what peak-side code -- ground truth building and TF-DNA evaluation -- must match.
TF_DNA_CACHE_DIRNAMES = {
    "mm10": "tf_dna_cache_site_merged_overlap_filtered",
    "hg38": "tf_dna_cache_site_merged_overlap_filtered",
}


def tf_dna_cache_dir(species_name: str) -> Path:
    """TF-DNA training cache, one per species.

    Its contents -- the ChIP-Atlas edge set, the peak universe, the one-hot peak tensor --
    depend only on the genome, never on the cell type. Keeping it per cell type meant
    byte-identical 30 GB copies under iPSC_cache and K562_cache.
    """
    return species_cache_dir(species_name) / TF_DNA_CACHE_DIRNAMES.get(species_name, TF_DNA_CACHE_DIRNAME)


def tf_dna_cache_dir_for_cell_type(cell_type_name: str) -> Path:
    """The species TF-DNA cache a given cell type draws its TF tables from."""
    return tf_dna_cache_dir(species_for_cell_type(cell_type_name))


def cell_type_cache_dir(cell_type_name: str, species_name: str | None = None) -> Path:
    """cached_data/<species>/<cell_type>_cache/ -- TF-TG caches and the TF embedding table."""
    species_name = species_name or species_for_cell_type(cell_type_name)
    return species_cache_dir(species_name) / f"{cell_type_name}_cache"


# TF-DNA model checkpoints for the different cell types
# mm10: run 3928135 epoch 19 since 2026-12-14 (was new_tf_dna_models/mm10_3831017_epoch_12.ckpt). The
# original path, not the new_tf_dna_models copy: the TF-TG cache key holds the resolved checkpoint path,
# and the 03c/03d/03e launchers pass this one.
mm10_tf_dna_path = CHKPT_DIR / "tf_dna_mm10_3928135" / "epoch_19.ckpt"
hg38_tf_dna_path = CHKPT_DIR / "new_tf_dna_models" / "hg38_3930720_epoch_18.ckpt"

tf_dna_model_checkpoints = {
    "mESC": mm10_tf_dna_path,
    "mouse_liver": mm10_tf_dna_path,
    "mouse_hepatocytes": mm10_tf_dna_path,
    "iPSC": hg38_tf_dna_path,
    "Macrophage": hg38_tf_dna_path,
    "K562": hg38_tf_dna_path
}

# Species-specific paths
genome_fasta_path = DATA_DIR / "genome_data" / "reference_genome" / species / f"{species}.fa"
chrom_sizes_path = DATA_DIR / "genome_data" / "reference_genome" / species / f"{species}.chrom.sizes"
embedding_dir = DATA_DIR / "tf_data" / species / "tf_embeddings"
chip_atlas_cache_dir = DATA_DIR / "ground_truth_files" / f"chip_atlas_{species}_all.csv"

if species == "mm10":
    gene_ref_file = DATA_DIR / "genome_data" / "genome_annotation" / "mm10" / "Mus_musculus.GRCm39.115.gtf.gz"
elif species == "hg38":
    gene_ref_file = DATA_DIR / "genome_data" / "genome_annotation" / "hg38" / "Homo_sapiens.GRCh38.113.gtf.gz"

# Cell type and sample-specific paths
sample_input_data_dir = DATA_DIR / "sample_input_data" / cell_type / sample_name

training_cache_dir = PROJECT_DIR / "cached_data" / species / f"{cell_type}_tf_tg_cache"
tf_dna_input_cache_dir = tf_dna_cache_dir(species)
tf_tg_input_cache_dir = training_cache_dir / sample_name

# Shared by TF-to-DNA and TF-to-TG training. These are species-level: the TF set comes from
# the species' ChIP-Atlas edges, so every cell type of a species had a byte-identical copy.
# They live with the TF-DNA cache, and tf_idx everywhere indexes rows of this one table.
tf_name_to_idx_cache_path = tf_dna_input_cache_dir / "tf_name_to_idx.csv"
tf_embedding_cache_path = tf_dna_input_cache_dir / "tf_embeddings.pt"
tf_mask_cache_path = tf_dna_input_cache_dir / "tf_masks.pt"

# Cache file for the merged ground truth dataset for the TF-TG true edges
merged_ground_truth_cache_path = training_cache_dir / f"{cell_type}_merged_ground_truth.parquet"

# TF-DNA training specific cache files
tf_dna_peak_id_to_idx_cache_path = tf_dna_input_cache_dir / "peak_id_to_idx.csv"
tf_dna_edge_tf_idx_cache_path = tf_dna_input_cache_dir / "edge_tf_idx.pt"
tf_dna_edge_peak_idx_cache_path = tf_dna_input_cache_dir / "edge_peak_idx.pt"
tf_dna_edge_labels_cache_path = tf_dna_input_cache_dir / "edge_labels.pt"
tf_dna_tf_lengths_cache_path = tf_dna_input_cache_dir / "tf_lengths.pt"
tf_dna_peak_onehot_cache_path = tf_dna_input_cache_dir / "peak_onehot_array.pt"
tf_dna_train_idx_cache_path = tf_dna_input_cache_dir / "train_idx.pt"
tf_dna_val_idx_cache_path = tf_dna_input_cache_dir / "val_idx.pt"
tf_dna_test_idx_cache_path = tf_dna_input_cache_dir / "test_idx.pt"

# TF-TG training specific cache files
tf_tg_atac_peak_cache_path = tf_tg_input_cache_dir / "atac_peak_tensor.pt"
# Full peak x cell / gene x cell pseudobulk matrices -- not needed for the default (frozen
# per-edge cell bag) training path, only for --resample_cells_per_epoch in
# train_tf_to_tg_model.py. Built by build_tf_to_tg_train_data.py, optionally on their own via
# --build_resample_matrices_only for a cache that already has everything else.
tf_tg_atac_mat_cache_path = tf_tg_input_cache_dir / "atac_mat.pt"
tf_tg_rna_mat_cache_path = tf_tg_input_cache_dir / "rna_mat.pt"
tf_tg_metadata_cache_path = tf_tg_input_cache_dir / "metadata.json"
tf_tg_manifest_cache_path = tf_tg_input_cache_dir / "manifest.json"
tf_tg_train_cache_path = tf_tg_input_cache_dir / "tftg_inputs_train.pt"
tf_tg_val_cache_path = tf_tg_input_cache_dir / "tftg_inputs_val.pt"
tf_tg_test_cache_path = tf_tg_input_cache_dir / "tftg_inputs_test.pt"

# Ground truth files by cell type
gt_by_dataset_dict = {
    "Macrophage": [
        DATA_DIR / "ground_truth_files" / "chipatlas_macrophage.csv",
    ],
    "mESC": [
        DATA_DIR / "ground_truth_files" / "chip_atlas_tf_peak_tg_dist.csv",
        DATA_DIR / "ground_truth_files" / "RN111.tsv",
        DATA_DIR / "ground_truth_files" / "RN112.tsv",
        DATA_DIR / "ground_truth_files" / "RN114.tsv",
        DATA_DIR / "ground_truth_files" / "RN116.tsv",        
    ],
    "K562": [
        DATA_DIR / "ground_truth_files" / "chipatlas_K562.csv",
        DATA_DIR / "ground_truth_files" / "RN117.tsv",        
    ],
    "iPSC": [
        DATA_DIR / "ground_truth_files" / "chipatlas_iPSC_1mb.csv",
    ],
    "mouse_liver": [
        DATA_DIR / "ground_truth_files" / "chipatlas_mouse_liver.csv",
        DATA_DIR / "ground_truth_files" / "KnockTF_mouse_liver.csv",
    ],
    "mouse_hepatocytes": [
        DATA_DIR / "ground_truth_files" / "chipatlas_mouse_hepatocytes.csv",
    ]
}

