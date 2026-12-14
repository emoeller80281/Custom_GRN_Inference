# Preprocessing

This document describes how the cell-type-specific TF-TG pipeline turns raw single-cell multiome
data into the inputs of the TF-TG model. It explains what each step does and why. It does not give
the run commands.

- Run commands, resources and the order of the jobs: [pipeline_guide.md](pipeline_guide.md).
- How to decide if a new dataset can enter the pipeline: [dataset_criteria.md](dataset_criteria.md).

The last section, [Earlier pipeline (pooled model)](#earlier-pipeline-pooled-model), keeps the QC
table and the pseudobulk method of the earlier pooled model. The cell-type pipeline does not use
them.

## Terms

| Term | Meaning |
|---|---|
| Sample | One multiome library, named `TISSUE:SAMPLE` (for example `kidney:Ctrl_4weeks_1`). `TISSUE` is the dataset folder name. |
| Annotated cell type | The value of `rna.obs["celltype"]` for a cell in the processed file. |
| Slice | One cell type in one sample. A slice has one ground truth (GT) file. A label map can pool several annotated cell types into one slice. |
| Cell pool | All cells of a slice. |
| Bag | The cells that the model reads for one edge: a random subset of the cell pool. |
| Peak bag | The peaks that the model reads for one target gene (TG): the peaks nearest to its TSS. |
| Tier | The `proxy_tier` of a ChIP source in a cell type map: 1 = same cell type, 2 = same lineage, 3 = loose (other organ, cell line or tumor). |
| TF table | `tf_name_to_idx.csv` of the species' current TF-DNA cache. Only TFs in this table have a protein embedding. |

## Overview

| Stage | What it makes | Code | Output |
|---|---|---|---|
| 1. Processing | QC-filtered, normalized RNA + ATAC with cell type labels and peak-gene links | one notebook per dataset in `dev/notebooks/muon_preprocessing/` | `data/processed/<species>/<tissue>/<sample>/multiome_processed.h5mu` |
| 2. Cell type labels | `rna.obs["celltype"]` and, if needed, a label map | the same notebooks; label maps in the GT map folder | inside the h5mu; `<species>_cell_type_maps/<tissue>_label_map.tsv` |
| 3. Cell type ground truth | TF-TG edges per cell type from ChIP-seq | `TETHER/bash_scripts/run_build_gt.sh` | `data/ground_truth_files/cell_type_specific/<species>/<tissue>/<slice>_ground_truth.parquet` |
| 4. Sample caches | labeled edges, cell pools, peak sequences and TF-DNA binding scores per sample | `TETHER/bash_scripts/03c_build_celltype_data.sh` → `TETHER/scripts/build_tf_to_tg_celltype_data.py` | `TETHER/cached_data/<species>/celltype_tf_tg/samples/<tissue>__<sample>/<key>/` |
| 5. Slice selection | the slices that one training run uses | `TETHER/bash_scripts/slice_sets/` read by 03d and 03e | `--keep_slice` and `--sample_group` arguments |

Stages 1 and 2 are manual notebook work. Stages 3 to 5 are SLURM jobs (see
[pipeline_guide.md](pipeline_guide.md), steps 0, 5 and 6).

### Folders

Every output is in a species-level folder. The `<tissue>` name must be the same in all of them,
because the cache build finds the GT and the label map by this name.

| Content | Folder |
|---|---|
| Processed samples | `data/processed/mm10/<tissue>/<sample>/`, `data/processed/hg38/<tissue>/<sample>/` |
| Cell type maps, label maps, exclusion lists | `data/ground_truth_files/cell_type_specific/mm10_cell_type_maps/`, `.../hg38_cell_type_maps/` |
| Downloaded ChIP peak sets | `data/ground_truth_files/cell_type_specific/chipatlas/<species>/`, `.../remap/<species>/` |
| Built GT | `data/ground_truth_files/cell_type_specific/<species>/<tissue>/` |
| GT reports | `data/ground_truth_files/cell_type_specific/reports/` |
| Sample caches | `TETHER/cached_data/<species>/celltype_tf_tg/samples/` |
| Run-level caches (input scaler, links to the sample caches) | `TETHER/cached_data/<species>/celltype_tf_tg/runs/<key>/` |

The mm10 tissue folders are `mESC`, `kidney`, `mouse_liver`, `GSE140203_shareseq`,
`10x_E18_mouse_brain` and `GSE246464_HSC`. The `mESC` samples are gastrulation embryos (E7.5 to
E8.5), not cultured stem cells.

## 1. From raw data to `multiome_processed.h5mu`

### Notebooks

One Jupyter notebook processes the libraries of one dataset. You run it once per library: set
`SAMPLE_NAME`, then run all cells.

| Species | Notebooks | Raw input |
|---|---|---|
| mm10 | `dev/notebooks/muon_preprocessing/mm10/{mESC, kidney, mouse_HSC, mouse_liver_updated, share_seq}_muon_multiomic_preprocessing.ipynb`, `dev/notebooks/muon_preprocessing/10x_brain_muon_multiomic_preprocessing.ipynb` | The count matrices of the deposit in `$DATA/RAW_DATA/<dataset>_raw/`: a Cell Ranger ARC `.h5` or `matrix/features/barcodes` files, or count files (SHARE-seq). The peaks are the peaks of the deposit. |
| hg38 | `dev/notebooks/muon_preprocessing/hg38/hg38_<dataset>_muon_multiomic_preprocessing.ipynb` | A raw `.h5mu` per library, built in `$DATA/RAW_DATA/HUMAN/scripts/` (see [mm10 and hg38 differences](#mm10-and-hg38-differences)). |

`$DATA` is `/gpfs/Labs/Uzun/DATA/PROJECTS/2024.SINGLE_CELL_GRN_INFERENCE.MOELLER`. The old
notebook `mm10/mouse_liver_muon_multiomic_preprocessing.ipynb` belongs to the earlier pipeline. It
scales the matrices, so do not use it.

Each notebook saves an HTML copy of itself in `preprocessing_html/` next to the notebook. The HTML
files show the QC plots and the annotation of each library.

**Output folder.** The hg38 notebooks write to `data/processed/hg38/<tissue>/<sample>/`. The mm10
notebooks still write to `data/processed/<CELL_TYPE or TISSUE>/<SAMPLE_NAME>/`, without the species
level, and some use other sample names (for example `brain/e18_mouse_brain_fresh_5k`). The mm10
files were moved by hand to `data/processed/mm10/<tissue>/<sample>/`. After you run an mm10
notebook again, move its output to the species folder and name it as the 03c launcher does.

### RNA QC

1. The notebook marks mitochondrial (`MT-`) and ribosomal (`RPL`, `RPS`) genes and calculates
   the QC metrics (`sc.pp.calculate_qc_metrics`).
2. It removes outlier cells. A cell is an outlier if it is more than 5 median absolute deviations
   (MAD) from the median of `log1p_total_counts`, `log1p_n_genes_by_counts` or
   `pct_counts_in_top_20_genes`.
3. It removes cells with a mitochondrial outlier: more than 5 MAD, or above a fixed percent
   (20% in most mm10 notebooks, 25% for liver).
4. It removes genes found in fewer than 10 cells (20 for liver).
5. Some notebooks add fixed limits on genes per cell, total counts or percent mitochondrial
   counts. The hg38 notebooks also limit the percent ribosomal counts. The values are in the
   notebook of each dataset.
6. Scrublet (`sc.pp.scrublet`) finds doublets, and the notebook removes them.

### RNA normalization

The notebook keeps the raw counts in `layers["counts"]`. Then it normalizes each cell to 1e4 total
counts (`sc.pp.normalize_total`) and applies `log1p`. `X` keeps these values. The notebooks do not
scale `X`.

### ATAC QC and normalization

1. The notebook calculates the QC metrics.
2. It removes cells that are more than 5 MAD from the median of peaks per cell or total counts
   (3 MAD in the hg38 notebooks).
3. It removes peaks found in fewer than 10 cells (5 in the hg38 notebooks).
4. It applies a fixed minimum of peaks per cell. The value is set in each notebook (500 to 5,000
   for mm10).
5. It keeps the raw counts in `layers["counts"]`. Then it normalizes each cell to 1e4 counts
   (`sc.pp.normalize_per_cell`) and applies `log1p`. `X` keeps these values. TF-IDF is not used.

The hg38 notebooks also calculate the nucleosome signal and the TSS enrichment from the fragment
file.

### Pairing

`mu.pp.intersect_obs` keeps only the cells that pass the RNA and the ATAC QC. The cache build
aligns the two modalities again by cell name.

### Peak-gene links

The notebook links each peak to the genes near it (`add_peak_gene_distances`):

- The TSS file is `data/genome_data/genome_annotation/<species>/<species>_gene_tss.bed`. This is
  the same file that the GT build uses.
- Every gene with a TSS within 100 kb of the peak gets a link. The distance is the gap between the
  peak and the TSS (0 if they overlap). If a gene has several TSSs, the nearest one counts.
- A peak with no gene within 100 kb is removed.
- `atac.var` gets the nearest gene of each peak (`nearest_gene`, `TSS_dist`, `TSS_dist_score`).
- `atac.uns["peak_gene_links"]` holds all links, grouped by gene and sorted by distance. The
  cache build reads the peak bag of each TG from this table.

### Contents of the processed file

| Field | Content | Used by |
|---|---|---|
| `mod/rna/X` | normalized + `log1p` expression, sparse | cache build and training (TF and TG expression) |
| `mod/atac/X` | normalized + `log1p` accessibility, sparse | training (peak accessibility) |
| `layers["counts"]` | raw counts, both modalities | other GRN methods (multiGRNtools) |
| `mod/rna/obs["celltype"]` | annotated cell type, NaN for unlabeled cells | cache build (cell pools, slices) |
| `mod/atac/var["nearest_gene"]` | nearest gene of each peak | cache build |
| `mod/atac/uns["peak_gene_links"]` | all peak-gene links within 100 kb | cache build (peak bags) |

The peak names must have the form `chrom:start-end`.

### Normalization that the model sees

The model reads the `log1p` values of `X` directly. The cache does not change them. At the start
of each training run, `train_cached_tf_to_tg_celltype_model.py` fits one mean and one standard
deviation for each input type (TF expression, TG expression, peak accessibility). It uses up to
100,000 training edges from each sample (`--scaler_edges_per_sample`). The run saves the result in
`input_scaler.json` of its run-level cache. So all samples share one scale per input type.

For this reason, every sample must have the same `X` convention. A sample with a scaled (z-scored)
`X` gets other values for the same biology, and the model cannot compare it with the other
samples.

## 2. Cell type labels

### How each dataset gets its labels

| Dataset | Method |
|---|---|
| mESC (mm10) | Barcode transfer from Argelaguet et al. 2022 (`data/dropbox_data/extracted/data/sample_metadata.txt`; the label with the highest `celltype.score` per barcode). Cells without a label are removed. |
| kidney (mm10) | Marker genes and a cluster map on `leiden_res0_5` |
| mouse_liver (mm10) | Harmony integration, marker genes and a cluster map on `leiden_res1` |
| GSE140203_shareseq (mm10) | Marker genes and a cluster map on `leiden_res1`, with two cell types from `leiden_res1_25`. The authors' labels are kept in `published_celltype`. |
| 10x_E18_mouse_brain (mm10) | Marker genes and a cluster map |
| GSE246464_HSC (mm10) | All cells are sorted HSCs, so every cell is `HSC`. |
| hg38 datasets | Marker genes (`marker_dict` per tissue) and a cluster map, filled in for each library. The marker tables are in `dev/notebooks/muon_preprocessing/hg38/marker_gene_by_cluster/`. |

A cluster map is a dictionary in the notebook, `celltype_map = {cell type: [cluster numbers]}`.
A cluster that is in no list stays unlabeled (NaN). An unlabeled cell is in no cell pool.

### Label maps

A label map pools several annotated cell types into one slice. Its name is
`<tissue>_label_map.tsv`, in `<species>_cell_type_maps/`.

- Columns: `celltype` (the annotated name), `celltype_group` (the slice name), `resolution`,
  `note`. The hg38 label maps also have `max_pct_of_library` and `libraries_at_3pct`.
- A row with an empty `celltype_group` gives no slice.
- If a tissue has no label map, each annotated cell type is its own slice.
- mm10: only `mESC_label_map.tsv` exists. It pools the many Argelaguet cell types into lineage
  slices (for example `Epiblast`, `Caudal_epiblast` and `Primitive_Streak` into
  `Epiblast_lineage`).
- hg38: each dataset has a label map. `$DATA/RAW_DATA/HUMAN/scripts/12_write_hg38_maps.py` writes
  the hg38 label maps and cell type maps. It reads `obs["celltype"]` of each processed file.

The slice name must be the cell type name of the GT. The GT file name is the slice name with spaces
changed to `_`: the slice `B cells` reads `B_cells_ground_truth.parquet`.

### Known label limitations

Nothing downstream checks the labels. The cache build only reports cell counts per slice.

- **Cluster numbers are not stable.** A new run of a notebook can renumber the Leiden clusters.
  The fixed cluster map then gives cells the wrong label. This happened to the liver file on
  2026-09-24. The notebook map was corrected on 2026-09-25, but it is still a cluster-number map.
  After you run a notebook again, compare the `celltype` counts with the previous file before you
  build caches.
- **A cluster in two lists gets the last label.** The map becomes `{cluster: cell type}`, so a
  cluster number in two lists keeps the label of the later list. Examples in the current
  notebooks: kidney cluster 16 (`Proximal_tubule` and `Thick_ascending_limb`), liver cluster 16
  (`Hepatocytes` and `T cells`), E18 brain cluster 19 (`Excitatory_neurons` and
  `Cerebellar_granule`).
- **Skin has many unlabeled cells.** In `GSE140203_shareseq/skin_late_anagen`, 9,417 of 32,416
  cells have `celltype` = NaN. The file was saved with an older cluster map: clusters 15 and 17
  are mapped in the notebook but have no label in the file. Cluster 17 is mostly the published
  outer root sheath. `Basal_keratinocytes` also holds cells that the authors call outer root
  sheath, infundibulum and spinous. Use `published_celltype` to check skin labels.
- **Small immune slices.** Liver T cells (112 cells) and kidney B cells (101 and 124 cells) are
  just above the 100-cell minimum of a slice.

## 3. Cell type ground truth

The GT gives the True TF-TG edges of each slice. It comes from ChIP-seq peaks of the same or a
similar cell type. `TETHER/bash_scripts/run_build_gt.sh` builds the GT of one dataset (`ORGANISM`,
`CELL_TYPE`). See [pipeline_guide.md](pipeline_guide.md), step 0, for the commands.

### Cell type maps

`<species>_cell_type_maps/<tissue>_cell_type_map.tsv` has one row per (cell type, source,
source term). The header of each map explains the columns.

| Column | Meaning |
|---|---|
| `dataset_cell_type` | The slice name (the GT file name). |
| `organism` | `mm10` or `hg38`. |
| `source`, `source_class`, `source_term` | `chipatlas` with its cell type class and cell type, or `remap` with its biotype. ChIP-Atlas terms are stored in ChIP-Atlas's own encoding (space → `_`, `+` → `PULUS`, `.` → `PERIOD`, `/` → `SLASH`). |
| `resolution` | `cell_type`: the label has its own GT. `lineage`: the GT comes from its lineage. |
| `proxy_tier` | 1, 2 or 3 (see [Terms](#terms)). |
| `default_enabled` | 1 = used. 0 = recorded but not used, with the reason in `note` (whole tissue, a source that would dominate the slice, forced expression, tumor). |
| `note` | A note that starts with `EXCLUDED` means the row is never used. The row is there so that the verify step can name the decision. |

Some maps in the folder are not used by any processed sample (for example
`GSE180900_kidney_cell_type_map.tsv`, `GSE239480_liver_controls_cell_type_map.tsv` and
`GSE126074_snareseq_cell_type_map.tsv`). The map of a processed tissue must have the tissue name.

### Sources

| Source | File | Access |
|---|---|---|
| ChIP-Atlas | one assembled BED per (class, cell type): `Oth.<class>.05.AllAg.<term>.bed` | downloaded per row |
| ReMap 2022 | `data/ground_truth_files/remap/remap2022_all_macs2_<species>_v1_0*.bed.gz` | one whole-genome file, cut into one BED per biotype in one pass |

The downloads go to `cell_type_specific/chipatlas/<species>/` and `cell_type_specific/remap/<species>/`.
Files that already exist are used again. All datasets of one species share these folders.

### Build steps

`run_build_gt.sh` runs three scripts in `TETHER/scripts/generate_celltype_ground_truth/`:

1. `download_ground_truth.py` downloads the peak sets of the rows to use.
2. `build_celltype_ground_truth.py` makes the edges. For each source of a cell type:
   1. It reduces the BED to chromosome, start, end and TF name.
   2. It removes the peaks of the excluded experiments (see below).
   3. It changes the TF names to upper case and keeps only TFs in the TF table.
   4. It gives each peak its one nearest TSS (`bedtools closest -d -t first`, with
      `<species>_gene_tss.bed`). It keeps the peak if this TSS is within 100 kb
      (`--max_tss_dist 100000`). This is the same radius as the peak-gene links of the samples.
   5. Each (TF, nearest gene) pair is one edge.
3. `verify_ground_truth.py` checks the result (see below).

When several sources give the same edge, the edge keeps the lowest tier.

### Output

The build writes `<species>/<tissue>/<slice>_ground_truth.parquet`, one file per
`dataset_cell_type`. The `--dataset` folder keeps slices with the same name in different tissues
apart (for example `Fibroblasts` in kidney, liver and E18 brain).

| Column | Content |
|---|---|
| `Source`, `Target` | TF and TG, upper case |
| `cell_type` | slice name |
| `source`, `source_term`, `proxy_tier` | the source with the lowest tier for this edge |
| `distances` | sorted TSS distance of each binding site of the edge, from all sources. Overlapping peaks of the same TF and target are one site. |

A rebuild writes over the files of the tissue. To keep the old GT, move the folder first. Older
copies are in `mm10_gt_before_2026-12-11/` and `mm10_gt_liver_with_hepa_2026-12-11/`.

### Per-experiment exclusion filter

`<species>_cell_type_maps/<species>_excluded_experiments.tsv` lists single bad ChIP experiments:
forced expression (B2), wrong antigen or an input control (B3), and wrong cell type, cell line or
tumor (B4). mm10 has 513 entries (since 2026-12-11) and hg38 has 228.

- `run_build_gt.sh` turns the filter on when the file exists.
- The build removes the peaks of each listed experiment from every source. A ChIP-Atlas
  experiment is an SRX ID. A ReMap dataset is its `GSE.TF.biotype` name.
- A row that is disabled only because of listed experiments (its note starts with
  `forced expression` or `B3 - `) is used again. If none of its listed experiments is in its BED,
  the row stays off.
- Change single experiments in this file, not in the maps.

### Verify step

`verify_ground_truth.py` stops the job with an error if:

- an edge comes from a source that has no row in the map;
- an edge comes from an `EXCLUDED` row;
- the tier in the file is not the tier in the map;
- a file name does not match its `cell_type` column;
- a forbidden source is in a slice. Kupffer cells (`KCs`) may not take bone-marrow, peritoneal or
  alveolar macrophages or whole liver.

### Breadth reports

`reports/gt_breadth_<species>_<tissue>.tsv` has one row per source. It gives the peaks, the TFs
before and after the TF table filter, the edges, and the experiments and peaks that the filter
removed. Use it to find slices with few TFs. GT breadth is very different between slices, and this
affects the comparison between cell types.

### Copy groups

Two slices can have the same or almost the same GT edges, for example when two cell types use the
same ChIP source. A model trained on one of them then sees the labels of the other.
`gt_copy_groups.py` finds these pairs:

- `gt_files.tsv`: one row per GT file, with an edge hash and an exact-copy group.
- `gt_near_copies.tsv`: pairs with edge Jaccard ≥ 0.3 (`--min_jaccard`), or pairs where at least
  half of the shared TFs have the same target set (`--min_same_tf_fraction`).

The last mm10 result is in `reports/gt_copy_groups_mm10_2026-12-11/`. The slice sets use it (see
[Slice sets](#5-slice-sets)).

### How training and evaluation find a GT file

The cache build and the evaluation look up a GT file by tissue folder and file name. A lookup by
file name only gives the wrong file when two tissues have a slice with the same name (this was a
bug in the comparison code before 2026-10-27).

## 4. Per-sample TF-TG caches

`TETHER/scripts/build_tf_to_tg_celltype_data.py` builds one cache per sample. The launcher
`03c_build_celltype_data.sh` runs it as one GPU array task per sample. Holdouts, slice sets and
the training sample list do not change a cache. One cache serves every training run that uses the
sample.

### Steps

1. **Load and align.** The script reads `multiome_processed.h5mu`. It keeps the cells that are in
   RNA and ATAC, in the same order. It keeps only peaks on autosomes. It changes gene names to
   upper case. If two genes get the same name (skin has `PISD` and `Pisd`), it keeps the one with
   more counts.
2. **TF universe.** A TF is usable if it is in the TF table and in the RNA genes of the sample.
3. **Slice inventory.** The script reads the label map (or uses one slice per annotated cell
   type). For each slice it reads the GT and keeps edges whose TF is usable and whose TG is an RNA
   gene. Then it applies the slice filters (see the next table).
4. **Peak sequences.** It makes a one-hot DNA window of 256 bp (`--peak_flank_size 128` on each
   side of the peak centre) for every peak, from `<species>.fa`.
5. **Labels.** For each usable slice and each chromosome split, it makes the True and False edges
   (see [Labels](#labels)).
6. **Cell pools.** The cell pool of a slice is every cell whose annotated cell type maps to the
   slice. The cache stores the row positions of these cells.
7. **Peak bags.** For each TG, it takes up to 50 peaks (`--max_peaks_per_tg 50`) from
   `peak_gene_links`, nearest TSS first. All edges with this TG use the same peak bag. A TG can
   have an empty peak bag if the sample has no peak within 100 kb of it.
8. **Binding scores.** The frozen TF-DNA model scores each (TF, peak) pair of each edge (see
   [TF-DNA binding scores](#tf-dna-binding-scores)).
9. **Manifest.** The script writes `binding_manifest.json` last. Its presence marks a complete
   cache. 03c skips a sample whose cache is complete. An interrupted job continues from the files
   that it already wrote.

### Slice filters

A slice that fails one filter is not in the cache. The log prints one table row per slice with the
reason.

| Filter | Option | Value in 03c | Reason |
|---|---|---|---|
| Minimum cells | `--min_cells_per_slice` | 2 × `--max_cells_per_pair` = 100 | A bag must be a real subsample of the pool. |
| Minimum TFs in the GT | `--min_tfs_per_slice` | 5 | Fewer TFs cannot support a comparison of TFs for the same TG. |
| Maximum GT density | `--max_gt_density` | 0.60 | Density = GT edges / (TFs × TGs). At a high density there are almost no False edges. |

If no slice of a sample passes, the build stops with an error. For example, the hg38 retina samples
are not in 03c for this reason.

### Labels

The labels are made inside each chromosome split, after the split:

- **True edges:** all GT edges of the slice whose TG is in the split.
- **False edges:** a uniform random draw of (TF, TG) pairs that are not GT edges. The draw uses the
  box of all TFs × all TGs of the slice GT in that split. The target is 2 False edges per True
  edge (`--true_false_ratio 2`).
- If the box has fewer free pairs than the target, all free pairs are used. So a slice with a GT
  density above 1/3 has fewer than 2 False edges per True edge. The positive fraction of the
  mm10 caches is about 0.38 to 0.40, not 0.33.

The script has other options that 03c does not use: degree-matched False edges
(`--balance_tf --balance_tg`), `--min_true_per_tf` and `--min_sites_per_true_edge`.

### Chromosome splits

The split is by the chromosome of the TG. So the same TG is never in two splits.

| Species | Train | Validation | Test | Gene annotation for the split |
|---|---|---|---|---|
| mm10 | chr1–15 | chr16–17 | chr18–19 | `Mus_musculus.GRCm39.115.gtf.gz` |
| hg38 | chr1–17 | chr18–19 | chr20–22 | `Homo_sapiens.GRCh38.113.gtf.gz` |

Sex chromosomes are not used. The TF-DNA model uses the same test chromosomes.

### Cells per edge

The cache stores whole cell pools, not bags. The training dataset draws the bag:

- **Train split:** a new random bag of 50 cells (`--max_cells_per_pair 50`) from the slice's pool
  each time the edge is drawn (`--resample_cells`, on by default). Each epoch sees other cells.
- **Validation and test splits:** one fixed bag per edge. The random seed is made from `--seed`
  and the edge index, so every epoch and every run with the same seed use the same cells.

For each cell in the bag, the model reads the TF expression, the TG expression and the
accessibility of the peaks in the peak bag. GRN generation uses one fixed bag of 100 cells per
edge (`--max_cells_per_pair 100`, see [pipeline_guide.md](pipeline_guide.md), step 7).

### TF-DNA binding scores

- The model is the frozen TF-DNA checkpoint given by `--tf_dna_checkpoint`. 03c passes
  `checkpoints/tf_dna_mm10_3928135/epoch_19.ckpt` (mm10) or
  `checkpoints/tf_dna_hg38_3930720/epoch_18.ckpt` (hg38). hg38 has no default.
- It reads the TF embeddings and masks from the species' TF-DNA cache (`config.tf_dna_cache_dir`).
- Each distinct (TF, peak) pair is scored once. The score is the sigmoid of the model output, for
  one DNA strand.
- The result is a `[edges, 50]` tensor per split. Empty peak slots have the score 0.
- This step needs a GPU.

### Cache files

`TETHER/cached_data/<species>/celltype_tf_tg/samples/<tissue>__<sample>/<key>/` holds:

| File | Content |
|---|---|
| `edges_{train,val,test}.parquet` | one row per edge: sample, cell type, TF, TG, label, peak IDs, peak distances, TF embedding index, ATAC columns, RNA columns |
| `cell_pools.npz` | cell rows of each slice |
| `prepared/<sample>/atac_peak_tensor.pt` | one-hot peak sequences, `[peaks, 256, 4]`, uint8 |
| `prepared/binding_scores_<split>_<hash>.pt` | binding scores. The hash covers the checkpoint and the TF and peaks of every row. Training also writes a copy for a holdout-filtered train frame. |
| `prepared_manifest.json` | the inputs and the list of outputs |
| `binding_manifest.json` | key, cell and peak counts, and per split: edges, positive fraction, cell types, score file |

### Cache key

The `<key>` is a hash of a manifest of every input that can change the edges or the scores:

| Part | Content |
|---|---|
| Settings | `--seed`, minimum cells per slice, `--max_peaks_per_tg`, `--peak_flank_size`, `--true_false_ratio`, `--balance_tf`, `--balance_tg`, `--min_tfs_per_slice`, `--max_gt_density` (and the extra label options, only when they are set) |
| References | gene annotation, genome FASTA, chromosome sizes, TF table, TF embeddings, TF masks, TF-DNA checkpoint |
| Sources | `multiome_processed.h5mu`, the label map (if it exists), every GT file in `<species>/<tissue>/` |

Each file is recorded by its resolved path, size and modification time. The consequences are:

- A change to any of these files gives a new key, and 03c builds a new cache. The old caches stay
  on disk.
- A GT rebuild of one tissue changes the key of every sample of that tissue. The
  `GSE140203_shareseq` folder holds the GT of the skin and the brain sample, so both rebuild.
- A copy of the same checkpoint at another path gives another key. 03c, 03d and 03e must name the
  same checkpoint path.
- `--max_cells_per_pair` is not in the key, but it sets the default minimum cells per slice. So
  03c and the training launchers must use the same value (50).
- The training script calculates the key from its own arguments. If no complete cache has this
  key, it stops before it loads any data and prints the path it expected.

### Holdouts are applied at training time

The cache holds every slice. The training script removes the held-out samples and cell types from
the train split only. See [pipeline_guide.md](pipeline_guide.md), step 6.

## 5. Slice sets

A slice set chooses the slices of one training run. The cache does not change.

`TETHER/bash_scripts/slice_sets/<name>.tsv` has one `TISSUE:SAMPLE:CELLTYPE` per line. `#` starts
a comment. With `SLICE_SET=<name>`, the 03d and 03e launchers:

1. Read the file and make one `--keep_slice` argument per line.
2. Use the samples of the file as the sample list.
3. Read `slice_sets/<name>.groups.tsv`, if it exists. Each line (`TISSUE:SAMPLE<TAB>GROUP`) becomes
   one `--sample_group TISSUE:SAMPLE=GROUP`.

The training script then:

- keeps only the listed slices, in the train, validation and test splits;
- stops if a sample of the run has no `--keep_slice`, or if a listed slice is not in the cache
  (`no cached slice [...]`);
- compares slice names after it changes spaces to `_`, so `B cells` and `B_cells` are the same
  slice.

The sample groups set how often the sampler draws each sample (`--sample_weight_power`, see
[pipeline_guide.md](pipeline_guide.md), step 6).

### `mm10_distinct_tissue`

`mm10_distinct_tissue.tsv` (2026-12-11) has 74 slices in 17 samples. Its rules:

- No GT copy group (exact copy or near-copy with edge Jaccard ≥ 0.47) is in two holdout tissues.
  The header lists the slices that were removed for this reason.
- Each slice has at least 100 cells.
- Skin `Melanocytes` is out, because only tumor or cell-line ChIP is left after the exclusion
  filter.
- Kidney `Endothelial`, E18 `Inhibitory_neurons` and E7.5_rep1 `Surface_ectoderm` are out, because
  they have fewer than 5 TFs in the cache after the 2026-12-11 GT rebuild.

`mm10_distinct_tissue.groups.tsv` puts each sample in its holdout tissue: `embryo`, `kidney`,
`skin`, `brain`, `hsc` or `liver`.

After a GT rebuild or a cache rebuild, check that every listed slice is still in the cache. Remove
lines for slices that are gone.

### hg38

hg38 has no slice-set file. `HG38_SET=distinct_gt` selects 12 samples in 03c and gives a fixed
list of 13 `--keep_slice` arguments in 03d and 03e (one slice per distinct GT).

## mm10 and hg38 differences

| Item | mm10 | hg38 |
|---|---|---|
| Raw input | count matrices and peaks of the deposit | raw `.h5mu` per library from `$DATA/RAW_DATA/HUMAN/scripts/`: MACS3 peaks per library (`23_call_peaks_macs3.sh`; chr1–22, X, Y; ENCODE blacklist v2 removed), fragment counts per peak (`24_build_library_h5mu.py`) |
| Notebooks | one per dataset, written by hand | made from the mm10 kidney notebook by `25_make_preprocessing_notebook.py` |
| Processed output | notebooks write without the species level; files moved by hand | notebooks write to `data/processed/hg38/` |
| Label maps | only `mESC_label_map.tsv` | one per dataset, written by `12_write_hg38_maps.py` |
| Exclusion list | `mm10_excluded_experiments.tsv`, 513 entries (since 2026-12-11) | `hg38_excluded_experiments.tsv`, 228 entries |
| TF table (GT build and cache) | `cached_data/mm10/tf_dna_cache/` | `cached_data/hg38/tf_dna_cache_site_merged_overlap_filtered/` |
| TF-DNA checkpoint in 03c | `checkpoints/tf_dna_mm10_3928135/epoch_19.ckpt` (also the script default) | `checkpoints/tf_dna_hg38_3930720/epoch_18.ckpt` (required) |
| Chromosome split | train 1–15, val 16–17, test 18–19 | train 1–17, val 18–19, test 20–22 |
| 03c array | 17 samples, `--array=0-16%9` | 22 samples, `0-21%9`; distinct-GT set `--array=0-11` |
| Training slice choice | `SLICE_SET=mm10_distinct_tissue` | `HG38_SET=distinct_gt` |

The two species are never mixed in one model.
