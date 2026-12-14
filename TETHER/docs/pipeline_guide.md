# Pipeline guide: TF-DNA cache to method-comparison figures (mm10, with hg38 notes)

This guide lists every step from building the TF-DNA training cache to the metrics and figures
that compare the TF-TG models with other GRN inference methods. Most steps are one SLURM launcher
in `TETHER/bash_scripts/`. The mm10 TF-TG recipe is now the same as the hg38 distinct-GT recipe.
The section "hg38 differences" at the end lists what changes for hg38.

## Rules for every step

- Never run Python on the gateway node (hostname contains `hgtw`). Submit every step with `sbatch`.
  A step without a launcher uses `sbatch --wrap "source activate my_env && python ..."`.
- Submit from the repository root, because the launchers write logs to `LOGS/<step>/`:
  ```bash
  REPO=/gpfs/Labs/Uzun/SCRIPTS/PROJECTS/2024.SINGLE_CELL_GRN_INFERENCE.MOELLER
  DATA=/gpfs/Labs/Uzun/DATA/PROJECTS/2024.SINGLE_CELL_GRN_INFERENCE.MOELLER
  cd $REPO
  ```
- Extra arguments after the launcher name go to its Python script. If an argument is also set
  inside the launcher, the last value wins, so you can override a launcher setting without
  editing it.
- Launcher settings that are environment variables (`SPECIES`, `SLICE_SET`, `HOLDOUT_BY_TASK`,
  `RUN_SUFFIX`, `RUN_DIRS`, `SUBSAMPLE_FILE`, `OUTPUT_DIR`) go in `--export=ALL,NAME=value,...`.
- To start a step when the previous one succeeds, use `sbatch --dependency=afterok:<job id> ...`.

## Overview

| Step | Launcher | Resources | Output | Time |
|---|---|---|---|---|
| 0. Ground truth (when the maps or the filter change) | `run_build_gt.sh` | compute, 8 CPUs, 64 GB | `data/ground_truth_files/cell_type_specific/mm10/<dataset>/` | limit 6 h |
| 1. TF-DNA cache | `02a_build_tf_to_dna_cache.sh` | compute, 64 CPUs, 370 GB | `TETHER/cached_data/mm10/<cache>/` | 20 min (last run) |
| 2. Train TF-DNA model | `02b_train_tf_to_dna_model.sh` | dense, 4 × A100 | `TETHER/checkpoints/tf_dna_mm10_<job>/` | 4 h for 25 epochs (last run) |
| 3. Choose a TF-DNA checkpoint | manual | none | launcher paths | none |
| 4. Evaluate TF-DNA model (optional) | `run_tf_dna_motif_baselines.sh`, `run_tf_dna_cutrun_evaluation.sh`, `run_tf_dna_landscape.sh` | 1 GPU or compute | `TETHER/new_testing_results/...`, `TETHER/new_plots/...` | limit 2–8 h |
| 5. TF-TG sample caches | `03c_build_celltype_data.sh` | array of 17 tasks, 1 V100 each | binding scores per sample | limit 24 h |
| 6. TF-TG models | `03d_...` (full model), `03e_...` (six tissue holdouts) | 1 A100 per model | `TETHER/checkpoints/celltype_tf_tg/celltype_<run name>_<job>_<stamp>/` | limit 48 h |
| 7. GRNs | `run_generate_grns_from_model.sh` | array, 1 V100 per run | `test_set_grn_cells100.csv`, `<sample>_cross_grn_cells100.csv` in each run folder | limit 24 h |
| 8. Compare with other methods | `run_compare_grn_methods.sh` | compute, 16 CPUs, 192 GB | tables in `TETHER/new_testing_results/`, plots in `--plot_dir` | 25 min with relabeling, 54 GB (last run) |
| 9. Stability (optional) | `scripts/stability_analysis/run_generate_stability_subsample_grns.sh`, then two scripts | array of 6 tasks, 1 GPU each; then compute | `TETHER/testing_results/stability_results/<folder>/`, Jaccard tables, plots | limit 12 h |

### Inputs that must already exist

- Processed samples: `data/processed/<species>/<tissue>/<sample>/multiome_processed.h5mu`.
- TF protein embeddings: `data/tf_data/mm10/...`. Rerun `01_generate_tf_embeddings.sh` only when
  the TF proteins change. After that, every later step must run again.
- ChIP-Atlas peaks: `data/ground_truth_files/chip_atlas_mm10_all.parquet`.
- Cell-type ground truth (GT): `data/ground_truth_files/cell_type_specific/mm10/<dataset>/` (step 0).
- Other-method GRNs: `$DATA/mm10_formatted_GRNs_celltype/<method>/` (`hg38_formatted_GRNs_celltype`
  for hg38). Step 8 reads `$DATA/<species>_formatted_GRNs_celltype` by default.

## Names to update when a model changes

The run folder name is `celltype_<run name>_<job>_<stamp>`. `<job>` is the SLURM job ID of the
task (for an array, the ID of the task, not of the array). `<stamp>` is the start time. These
places must name the new runs or checkpoint:

| What | Where | How |
|---|---|---|
| TF-DNA checkpoint for the TF-TG caches and models | steps 5 and 6 | edit `EXTRA_ARGS` in the mm10 branch of 03c, 03d **and** 03e, or pass `--tf_dna_checkpoint` to all three. The current value is `checkpoints/tf_dna_mm10_3928135/epoch_19.ckpt` |
| GRN runs | step 7 | set `RUN_DIRS` (environment), or edit `EXPERIMENT_LIST` in `run_generate_grns_from_model.sh` |
| Comparison runs | step 8 | pass `--runs name=celltype_<run name>_<job>_*`, or edit `DEFAULT_MODEL_RUNS` |
| Stability runs | step 9 | set `model_run` of each entry in the subsample file. `MODEL_RUNS` in `generate_stability_subsample_grns.py` applies only to entries without `model_run` |
| TF-DNA test-set evaluation | step 4 | `TF_DNA_MODEL_PATHS` in `plot_tf_dna_binding_evaluation.py` |
| CUT&RUN notebook | step 4 | `tf_dna_model_path` and `run_label` in the settings cell of `mm10_tf_dna_vs_cut&run.ipynb` |
| Notebook views | `celltype_model_evaluation.ipynb` | edit `model_run_dict` and `mm10_tf_dna_model_path` in cell 0 |
| Default TF-DNA checkpoint of scripts | `TETHER/config.py` | `mm10_tf_dna_path` (used when a script gets no `--checkpoint`). Since 2026-12-14 it is `checkpoints/tf_dna_mm10_3928135/epoch_19.ckpt` (was `mm10_3831017_epoch_12`) |

The sample-cache key holds the resolved checkpoint path. A copy of the same checkpoint at another
path (for example in `checkpoints/new_tf_dna_models/`) gives a different key. So 03c, 03d and 03e
must name the same path, or training cannot find the caches.

## Step 0: Build the cell-type ground truth

Rebuild the GT when a cell-type map or the exclusion filter changes. Run one job per dataset:

```bash
for d in mESC kidney mouse_liver GSE140203_shareseq 10x_E18_mouse_brain GSE246464_HSC; do
    sbatch --export=ALL,ORGANISM=mm10,CELL_TYPE=$d TETHER/bash_scripts/run_build_gt.sh
done
```

- The maps are `data/ground_truth_files/cell_type_specific/mm10_cell_type_maps/<dataset>_cell_type_map.tsv`.
- The launcher downloads the peaks, builds the GT and runs `verify_ground_truth.py`. Check the
  verify output in `LOGS/build_celltype_gt_<job>.log` and the breadth table
  `cell_type_specific/reports/gt_breadth_mm10_<dataset>.tsv`.
- The build writes into `cell_type_specific/mm10/<dataset>/`. To keep the old GT for a comparison,
  move that folder first.
- The cache key of step 5 includes the GT files. After a GT rebuild, run step 5 again.

### Per-experiment exclusion filter

`mm10_cell_type_maps/mm10_excluded_experiments.tsv` lists single bad ChIP experiments: forced
expression (B2), wrong antigen or input control (B3), and wrong cell type (B4). The columns are
`srx`, `gsm`, `source_class`, `source_term`, `antigen` and `reason`.

- The filter turns on by itself when the file exists. The log then shows `Per-experiment filter: <file>`.
- The build drops the listed experiments from every source.
- A map row that is disabled only because of listed experiments (its note starts with
  `forced expression` or `B3 - `) is used again (`experiment_filter.py`).
- hg38 uses `hg38_cell_type_maps/hg38_excluded_experiments.tsv` in the same way.

### Copy groups

Two slices with the same GT edges give the same labels. A model trained on one slice is then
scored on its own training labels when the other slice is held out. `gt_copy_groups.py` finds
exact copies and near-copies:

```bash
sbatch -p compute -c 4 --mem=48G --time=1:00:00 -o LOGS/gt_copy_groups_%j.log --wrap \
    "source activate my_env && python -u TETHER/scripts/generate_celltype_ground_truth/gt_copy_groups.py \
     --gt_dir data/ground_truth_files/cell_type_specific/mm10 \
     --out_dir data/ground_truth_files/cell_type_specific/reports/gt_copy_groups_mm10_<tag>"
```

- `gt_files.tsv`: one row per GT file, with its edge hash and exact-copy group.
- `gt_near_copies.tsv`: pairs with edge Jaccard ≥ `--min_jaccard` (default 0.3), or pairs where
  most shared TFs have the same target set (≥ `--min_same_tf_fraction`, default 0.5).
- Use the result to choose a slice set (step 6): no copy group may span two holdout tissues.

## Step 1: Build the TF-DNA cache

```bash
sbatch --mem=370G TETHER/bash_scripts/02a_build_tf_to_dna_cache.sh \
    --site_merge_distance 64 --false_overlap_flank 128 \
    --cache_dir $REPO/TETHER/cached_data/mm10/tf_dna_cache_<name>
```

- `--site_merge_distance 64` merges each TF's replicate ChIP-Atlas peaks (centres chained within
  64 bp) into one site. Each site gives one positive.
- `--false_overlap_flank 128` rejects a negative when its 256 bp window overlaps any ChIP-Atlas
  peak of the same TF. Without it, about one third of the negatives are bound sites.
- Both options default to 0 (off), which rebuilds the 2026-10-22 cache.
- `--cache_dir` is required, and its path must contain the job's species. The species is `mm10`
  unless the job sets it (`sbatch --export=ALL,species=hg38 ...`). The TF-TG cache build (step 5)
  reads its TF table and TF embeddings from `cached_data/<species>/tf_dna_cache`, so do not overwrite
  that folder unless the TF table stays the same.
- The launcher always passes `--force_reload`. The last build peaked at 214 GB, so request 370 GB.

Check the log, `LOGS/build_tf_dna_cache/build_tf_dna_cache_<job>.err`:
- `Merged ... TF-peak pairs into ... sites` and `none within 128 bp of the TF's own peaks`.
- `Train/Val/Test edges` at the end. Train is chr1–15, val is chr16–17, test is chr18–19.

The TF table of the new cache must be the same as the one in `tf_dna_cache`:
```bash
cmp TETHER/cached_data/mm10/tf_dna_cache/tf_name_to_idx.csv TETHER/cached_data/mm10/tf_dna_cache_<name>/tf_name_to_idx.csv
```

## Step 2: Train the TF-DNA model

```bash
# Same training as run 3925194, on the new cache
sbatch --dependency=afterok:<step 1 job> --job-name=tf_dna_<tag> \
    TETHER/bash_scripts/02b_train_tf_to_dna_model.sh --cache_dir <cache>

# With regularization: reverse-complement augmentation, weight decay 1e-2, warmup + cosine LR
# (the recipe of the current mm10 model, run 3928135)
sbatch --dependency=afterok:<step 1 job> --job-name=tf_dna_<tag> \
    TETHER/bash_scripts/02b_train_tf_to_dna_model.sh --cache_dir <cache> \
    --rc_augment --weight_decay 1e-2 --lr_schedule cosine --warmup_epochs 1 \
    --epochs 20 --early_stopping_patience 20
```

- Launcher defaults: 50 epochs, batch 512 per GPU, LR 3e-4, ReduceLROnPlateau (×0.1),
  weight decay 1e-4, early stopping on val loss with patience 10.
- Outputs in `TETHER/checkpoints/tf_dna_mm10_<job>/`: `epoch_<N>.ckpt` for every epoch, the top 3
  epochs by `val/per_tf_auroc`, and `last.ckpt`.
- W&B: project `tf_peak_binding`, run `tf_dna_mm10_<job>`. The log is
  `LOGS/tf_dna_model/<job name>_<job>.log`.
- Val metrics use all val edges, gathered from the 4 GPUs. Runs before 2026-10-26 logged AUROC on
  GPU rank 0's quarter only.

## Step 3: Choose a checkpoint

Pick the epoch with the highest `val/per_tf_auroc` in W&B. Val loss also measures calibration, so
it can rise while the ranking still improves.

- Put the path `checkpoints/tf_dna_mm10_<job>/epoch_<N>.ckpt` in the places of the table
  "Names to update when a model changes". 03c, 03d and 03e must use the same path.
- Notebooks and `config.py` read copies in `checkpoints/new_tf_dna_models/`. To make one, copy the
  checkpoint under a name that records the run and the epoch:
  ```bash
  cp TETHER/checkpoints/tf_dna_mm10_<job>/epoch_<N>.ckpt \
     TETHER/checkpoints/new_tf_dna_models/mm10_<job>_epoch_<N>.ckpt
  ```
- `utils.load_tf_dna_model` rebuilds the model with fixed sizes (128-d, 4 layers, 4 heads). A
  model trained with other `--model_dim` or `--num_layers` values does not load.
- A model trained with `--rc_augment` averages both strands during validation only. The TF-TG
  binding scores (step 5) and the landscape script score one strand.

## Step 4: Evaluate the TF-DNA model (optional)

### Test set and motif baselines

```bash
mkdir -p LOGS/tf_dna_eval LOGS/tf_dna_motif_baselines

# 4a. Model scores on the test set (chr18-19), ROC/PRC/per-TF plots. Needs a GPU.
J4A=$(sbatch --parsable -p dense --gres=gpu:v100:1 -c 8 --mem=64G --time=4:00:00 \
    -o LOGS/tf_dna_eval/%x_%j.log -e LOGS/tf_dna_eval/%x_%j.err --wrap \
    "source activate my_env && python TETHER/scripts/model_evaluation/plot_tf_dna_binding_evaluation.py --species mm10 --force_predict")

# 4b. HOMER known-motif and CIS-BP sliding-window baselines on the same windows
sbatch --dependency=afterok:$J4A TETHER/bash_scripts/run_tf_dna_motif_baselines.sh test_set --species mm10
```

- 4a uses the checkpoint in `TF_DNA_MODEL_PATHS` of the script. It writes
  `new_testing_results/tf_dna_prediction_eval_data/mm10_tf_dna_{predictions.csv,labels.npy,scores.npy}`.
  Without `--force_predict`, it reuses these files.
- 4b reads `mm10_tf_dna_predictions.csv` and writes `mm10_tf_dna_motif_baselines*` in the same folder.
- `--species` of the baseline script defaults to `hg38`, so always give `--species mm10`.

### CUT&RUN peaks

The notebook is `TETHER/scripts/tf_dna_CUT&RUN_evaluation/mm10_tf_dna_vs_cut&run.ipynb`. It reads
the datasets from `mm10_cutrun_datasets.json` in the same folder (Nanog, Neurog2, Sox6, Junb,
Nr3c1, Esr1, Sox2) and the peaks from `data/CUT&RUN_data/mm10/`. The results go to
`TETHER/new_testing_results/tf_dna_cutrun_mm10_mm10_3928135_epoch_19/`.

The notebook and the baseline script need each other's output, so run them in this order:

```bash
NB="TETHER/scripts/tf_dna_CUT&RUN_evaluation/mm10_tf_dna_vs_cut&run.ipynb"
CR=TETHER/new_testing_results/tf_dna_cutrun_mm10_mm10_3928135_epoch_19
B="--cpus-per-task=8 --mem=16G --time=1:00:00"

sbatch TETHER/bash_scripts/run_tf_dna_cutrun_evaluation.sh "$NB"           # 1
sbatch $B TETHER/bash_scripts/run_tf_dna_motif_baselines.sh cutrun --species mm10 --cutrun_dir $CR  # 2
sbatch TETHER/bash_scripts/run_tf_dna_cutrun_evaluation.sh "$NB"           # 3
sbatch $B TETHER/bash_scripts/run_tf_dna_motif_baselines.sh cutrun --species mm10 --cutrun_dir $CR  # 4
```

1. The notebook writes `binding_predictions.parquet`. On a new checkpoint it then stops at the
   HOMER cell, because `homer_scores.parquet` does not exist yet.
2. The baseline writes `homer_scores.parquet` and `homer_motif_map.tsv`. Without
   `metric_summary.tsv`, it writes nothing more.
3. The notebook runs to the end and writes `metric_summary.tsv`.
4. The baseline writes `metric_summary_with_homer.tsv`.

- `run_tf_dna_cutrun_evaluation.sh` needs the notebook path as its only argument. It saves the
  executed notebook in place, also when a cell fails. The log is `LOGS/tf_dna_cutrun_<job>.log`.
- `--cutrun_dir` defaults to the hg38 folder, so always give it for mm10.

### Motif-insertion landscape

```bash
# Output: new_plots/prediction_landscapes/
# --cache-dir: the cache the checkpoint was trained on (reference peaks); default config.py cache
sbatch TETHER/bash_scripts/run_tf_dna_landscape.sh --species mm10 --tfs all \
    --checkpoint <checkpoint> --cache-dir <cache dir> --output <name>_all_tfs.html
```

## Step 5: Build the TF-TG sample caches

```bash
sbatch --array=0-16%9 --export=ALL,SPECIES=mm10 TETHER/bash_scripts/03c_build_celltype_data.sh
```

- One array task per sample (17 mm10 samples). The `#SBATCH --array=0-21%9` line in the launcher
  is for the 22 hg38 samples, so always give `--array=0-16%9` for mm10. Rebuild some samples only
  with `--array=3,7`.
- The launcher sets `--max_cells_per_pair 50` and `--max_peaks_per_tg 50`. Training (step 6) uses
  the same values. If they differ, training cannot find the caches.
- The mm10 branch passes `--tf_dna_checkpoint checkpoints/tf_dna_mm10_3928135/epoch_19.ckpt`.
  Since 2026-12-14 the script default is the same path (it was `mm10_3831017_epoch_12`), so the
  cache key is the same with or without this option.
- The cache key is made from the settings, the GT files and the checkpoint path. Caches for other
  settings stay in place. A finished sample has a `binding_manifest.json`.
- A slice with fewer than 5 TFs in its GT (`--min_tfs_per_slice`) is not in the cache.

## Step 6: Train the TF-TG models

The mm10 set has one full model (03d) and six tissue-holdout models (03e). All seven use the same
recipe and the slice set `mm10_distinct_tissue`.

### Model settings

03d and 03e (with `SLICE_SET` for mm10) pass these settings:

| Setting | Value |
|---|---|
| `--max_cells_per_pair`, `--max_peaks_per_tg` | 50, 50 (must match step 5) |
| `--d_model`, `--num_heads`, `--num_cross_attn_layers` | 64, 8, 2 |
| `--lr`, `--dropout` | 6.67e-5, 0.01 |
| `--lr_schedule` | `plateau_cosine` (script default) |
| `--decay_patience`, `--decay_epochs` | 15, 40 |
| `--epochs`, `--early_stopping_patience` | 200, 200 (upper limits only) |
| Batch | 256 edges per optimizer step |
| `--tf_dna_checkpoint` | `checkpoints/tf_dna_mm10_3928135/epoch_19.ckpt` |
| W&B project | `celltype-TF-TG` |

The `plateau_cosine` schedule works like this:
1. The LR rises linearly for 1 epoch (`--warmup_epochs`).
2. The LR stays at `--lr` until `val/loss` has not improved for 15 epochs.
3. The LR then falls along a cosine curve to 1% of `--lr` over 40 epochs.
4. Training then stops.

03e without `SLICE_SET` (and without `HG38_SET=distinct_gt`) uses the older settings
`--lr 3.335e-5 --num_heads 4 --d_model 128`. Do not use that path for new mm10 models.

### Slice sets (`SLICE_SET`)

`SLICE_SET=<name>` makes 03d and 03e read `TETHER/bash_scripts/slice_sets/<name>.tsv`.

- Each line is one `TISSUE:SAMPLE:CELLTYPE`. `#` starts a comment.
- Each line becomes one `--keep_slice`. The samples of the file replace the launcher's sample list.
- Training uses only these slices, in train, val and test. The caches still hold every slice.
- A cell-type name can have spaces or underscores: `kidney:Ctrl_4weeks_1:B cells` and
  `kidney:Ctrl_4weeks_1:B_cells` match the same slice. The training script and the GRN script
  compare both names after they change spaces to `_`.
- If a listed slice is not in the cache, training stops with `no cached slice [...]`. After a GT or
  cache rebuild, remove such lines from the file.
- `mm10_distinct_tissue.tsv` holds 74 slices in 17 samples. No GT copy group spans two holdout
  tissues, and every slice has at least 100 cells. Its header comments list the dropped slices.

If `slice_sets/<name>.groups.tsv` exists, each line (`TISSUE:SAMPLE<TAB>GROUP`) becomes one
`--sample_group TISSUE:SAMPLE=GROUP`. `mm10_distinct_tissue.groups.tsv` puts each sample in its
holdout tissue: `embryo`, `kidney`, `skin`, `brain`, `hsc` or `liver`.

### Sample weights and epoch length

The training script draws each training edge in two steps: first a sample, then an edge of that
sample at random (`--balance_samples`, on by default). Three options control the draw:

| Option | Effect | Default |
|---|---|---|
| `--train_edges_per_epoch N` | A fixed number of training edges per epoch | smallest training sample × number of training samples |
| `--sample_weight_power α` | Share of a sample (or group) ~ size^α. 0 = equal share per sample, 1 = equal share per edge (no balancing) | 0 |
| `--sample_group TISSUE:SAMPLE=GROUP` | α applies to group sizes. Inside a group, the share of a sample ~ its size | each sample is its own group |

With groups, the draw probabilities are:

```
P(g) = N_g^α / Σ_h N_h^α        N_g = training edges of group g
P(s) = P(g) × n_s / N_g          n_s = training edges of sample s in group g
```

So all edges in one group are drawn equally often. Without `--sample_group`, every sample is its
own group, and P(s) ~ n_s^α.

Why the defaults are not good for the mm10 set:
- The default epoch length depends on the smallest training sample. When a holdout removes the
  smallest sample, the epochs become much longer (about 12 times for the kidney holdout). Patience
  and decay are counted in epochs, so they then cover many more steps.
- With α = 0, every sample gets the same share. Each edge of a small sample is then drawn up to
  about 125 times more often than an edge of a large embryo sample.
- α = 0.5 per sample gave the six embryo samples together 58% of the draws. Groups by tissue
  solve this.

The current mm10 runs use `--train_edges_per_epoch 250000 --sample_weight_power 0.5` with the
tissue groups file. The log shows the result: `Sample-balanced epoch: ... edges per epoch from
<n> samples in <g> groups ...` and one `Sample group <g>: [...]` line per group. A held-out sample
in the groups file is ignored (log line `--sample_group samples not in training`).

### Submit the full model and the six holdouts

```bash
D="--dependency=afterok:<step 5 array job>"

# Full model: 1 A100 (03d defaults to 4 A100s with DDP; the global batch stays 256)
sbatch $D --gres=gpu:a100:1 --ntasks-per-node=1 --mem=128G --time=48:00:00 \
    --export=ALL,SPECIES=mm10,SLICE_SET=mm10_distinct_tissue \
    TETHER/bash_scripts/03d_train_cached_celltype_tf_to_tg_model.sh \
    --run_name mm10_distinct_tissue_<tag> \
    --train_edges_per_epoch 250000 --sample_weight_power 0.5

# Six tissue holdouts: array task N holds out tissue N
sbatch $D --array=0-5%5 \
    --export=ALL,SPECIES=mm10,SLICE_SET=mm10_distinct_tissue,HOLDOUT_BY_TASK=1,RUN_SUFFIX=_<tag> \
    TETHER/bash_scripts/03e_train_holdout_celltype_tf_to_tg_model.sh \
    --train_edges_per_epoch 250000 --sample_weight_power 0.5
```

`HOLDOUT_BY_TASK=1` with `SLICE_SET` (mm10) holds out all samples of one tissue per array task:

| Task | Run name | Held-out samples |
|---|---|---|
| 0 | `no_liver<RUN_SUFFIX>` | `mouse_liver:liver_sample` |
| 1 | `no_kidney<RUN_SUFFIX>` | `kidney:Ctrl_4weeks_1`, `Ctrl_4weeks_2`, `Ctrl_6months_1` |
| 2 | `no_skin<RUN_SUFFIX>` | `GSE140203_shareseq:skin_late_anagen` |
| 3 | `no_brain<RUN_SUFFIX>` | `GSE140203_shareseq:shareseq_brain`, `10x_E18_mouse_brain:E18_brain` |
| 4 | `no_hsc<RUN_SUFFIX>` | `GSE246464_HSC:young_rep1`, `young_rep2`, `old_rep1`, `old_rep2` |
| 5 | `no_mesc<RUN_SUFFIX>` | `mESC:E7.5_rep1` … `mESC:E8.5_rep2` (6 samples) |

- `RUN_SUFFIX` is empty by default. Give each model set its own suffix, so that the run-name
  patterns of steps 7–9 match one folder only.
- Run folders: `TETHER/checkpoints/celltype_tf_tg/celltype_<run name>_<job>_<stamp>/`, with
  `run_config.json` and `checkpoints/last.ckpt`. 03d without `--run_name` uses `long_training`.
  03e without `HOLDOUT_BY_TASK` uses `holdout_<sample names>`.
- Cell types of a held-out sample that also occur in training samples are held out of training
  automatically. The mm10 distinct-tissue set shares no cell type between tissues, so each holdout
  log shows `Holding out 0 cell types shared by the holdout and training samples: []`.
- Check `run_config.json`: 74 `keep_slice` entries and the 3928135 checkpoint.
- Training stops after the LR decay. The log shows `plateau_cosine: decay complete at step ...; training stops.`

### Requeue and manual resume

03d and 03e ask SLURM for a signal 90 s before the time limit. Lightning then saves
`hpc_ckpt_<N>.ckpt` in the run folder and requeues the job. But both launchers always pass
`--run_name`, and with `--run_name` the script does not reuse the old run folder. **A requeued job
starts a new run folder from epoch 0.**

When this happens, cancel the restarted job. Then resume by hand in the old folder. Give the same
`--export` values and options as the first submission. For example, for the kidney holdout
(array task 1):

```bash
OLD=$REPO/TETHER/checkpoints/celltype_tf_tg/celltype_no_kidney_<tag>_<job>_<stamp>
sbatch --array=1 --time=12:00:00 \
    --export=ALL,SPECIES=mm10,SLICE_SET=mm10_distinct_tissue,HOLDOUT_BY_TASK=1,RUN_SUFFIX=_<tag> \
    TETHER/bash_scripts/03e_train_holdout_celltype_tf_to_tg_model.sh \
    --train_edges_per_epoch 250000 --sample_weight_power 0.5 \
    --output_dir $OLD --resume_from_checkpoint $OLD/hpc_ckpt_<N>.ckpt --wandb_run_id <W&B run id>
```

- Use the newest `hpc_ckpt_<N>.ckpt`.
- The W&B run ID is the last part of the folder name that `$OLD/wandb/latest-run` points to.
  Without `--wandb_run_id`, the script reads it from there.

### W&B logging

`models/tf_to_tg_celltype.py` logs W&B tables less often than before. W&B keeps each logged table
as a new file. The per-cell-type history tables held every earlier epoch, so their storage grew
with the square of the epoch count.

- The per-slice scalar metrics are still logged every epoch.
- The per-cell-type history charts (`val/celltype_{auroc,auprc,acc}_history`) are logged once, at
  the end of training (`on_train_end`). They are thinned to at most 10,000 rows (evenly spaced
  epochs, first and last kept).
- The ROC and PR curve tables are logged every 10 epochs (`CURVE_LOG_EVERY = 10`) and for the
  final epoch.
- A run that stops before the end of training (time limit, cancel, `--fast_dev_run`) has no
  history charts. The checkpoints keep the history, so a resumed run logs the full history.

To compact the tables of older runs, use `LOGS/wandb_compaction/compact_wandb_tables.py` on a
compute node:
- It keeps the last history table of each chart, every 10th curve table and the last curve table.
- It is a dry run by default. It writes the list of files it would delete to `--out <tsv>`
  (required).
- With `--delete`, it deletes those files from the W&B server only. Local files do not change.
- It skips runs that are still running. `--project` defaults to `celltype-TF-TG`; `--run_ids`
  limits it to some runs.

## Step 7: Generate the GRNs

Give the seven run folders in `RUN_DIRS`. Array task N uses entry N. Each entry is a pattern that
must match one folder:

```bash
sbatch --dependency=afterok:<03d job>:<03e array job> --array=0-6 \
    --export=ALL,RUN_DIRS="celltype_mm10_distinct_tissue_<tag>_<job>_* celltype_no_liver_<tag>_<job>_* celltype_no_kidney_<tag>_<job>_* celltype_no_skin_<tag>_<job>_* celltype_no_brain_<tag>_<job>_* celltype_no_hsc_<tag>_<job>_* celltype_no_mesc_<tag>_<job>_*" \
    TETHER/bash_scripts/run_generate_grns_from_model.sh --max_cells_per_pair 100
```

- Without `RUN_DIRS`, the launcher uses `EXPERIMENT_LIST` in the script.
- `--max_cells_per_pair 100` scores each edge with 100 cells instead of the 50 of training. The
  file names then end in `_cells100`: `test_set_grn_cells100.csv` (training samples,
  test-chromosome targets) and one `<sample>_cross_grn_cells100.csv` per held-out sample. The full
  model has no held-out sample, so it writes only the test-set GRN.
- Without `--batch_size`, the script scales the batch size down, so that batch size × cells stays
  the same as in training.
- Existing GRNs are skipped; pass `--overwrite` to replace them.
- The GRNs keep only the run's `keep_slice` slices.

## Step 8: Compare with the other methods

```bash
mkdir -p LOGS/compare_grn_methods
sbatch --dependency=afterok:<step 7 array job> TETHER/bash_scripts/run_compare_grn_methods.sh \
    --species mm10 --grn_suffix _cells100 \
    --runs no_liver=celltype_no_liver_<tag>_<job>_* no_kidney=celltype_no_kidney_<tag>_<job>_* \
           no_skin=celltype_no_skin_<tag>_<job>_* no_brain=celltype_no_brain_<tag>_<job>_* \
           no_hsc=celltype_no_hsc_<tag>_<job>_* no_mesc=celltype_no_mesc_<tag>_<job>_* \
    --plot_dir TETHER/new_plots/method_comparison_mm10_<tag>_cells100
```

- `--species mm10` selects the test chromosomes (18, 19) and the other-method GRNs in
  `$DATA/mm10_formatted_GRNs_celltype/`.
- `--grn_suffix _cells100` reads the GRNs of step 7.
- For the full model, submit again with `--runs full=celltype_mm10_distinct_tissue_<tag>_<job>_*`
  and another `--plot_dir`. It has only the self-trained (test-chromosome) GRN.

The script (`scripts/model_evaluation/compare_grn_methods.py`) is the "Cross-trained model vs
other inference methods" section of `celltype_model_evaluation.ipynb` (cells 17–30):

1. It labels every method's GRN against the cell-type ground truth for each (sample, cell type).
2. It calculates AUROC, AUPRC and the early metrics on the top 10% of each method's edges.
3. It calculates random baselines with shuffled scores (10 shuffles).
4. It saves the boxplots, the heatmaps and the average-rank plots.

The TF-TG model in the combined comparison is the mean score over the given models. Each model is
also plotted alone.

Outputs (`<hash>` is made from the samples, cell types, methods, run names and `--grn_suffix`):

| File | Content |
|---|---|
| `new_testing_results/all_method_grn_dict_<hash>.pkl` | labeled GRNs (cache, about 4.6 GB) |
| `new_testing_results/celltype_metrics_<hash>.tsv` | mean-score model and other methods |
| `new_testing_results/celltype_metrics_per_model_<hash>.tsv` | each model separately |
| `new_testing_results/celltype_random_baselines_<hash>.tsv` | shuffled-score baselines |
| `new_testing_results/celltype_average_method_rank_<hash>.tsv` | average rank per method |
| `new_testing_results/method_comparison_<hash>.json` | runs and settings of this comparison |
| `<plot_dir>/model_vs_other_method_boxplots/` | boxplots, all models and one per model |
| `<plot_dir>/rank_plots/rank_heatmaps/`, `rank_lollipop_plots/` | per-cell-type AUROC/AUPRC, ranks |

- The default `--plot_dir` is `TETHER/new_plots`, which replaces the current figures. Use a new
  folder for each model set.
- The cache is reused when the hash matches. The hash does not cover the GRN file contents. After
  regenerating GRNs for runs with the same names, pass `--force_relabel`.
- `--replot_boxplots <hash>` redraws only the boxplots of an earlier comparison.
- Without `--runs`, the script uses the 2026-10-22 holdout models.

## Step 9: Stability (optional)

Stability is the top-10% Jaccard index between the GRNs of 10 cell subsamples (70% of the cells)
of one slice. Each method uses the same subsamples.

### 9a. TETHER GRNs of the subsamples

The mm10 subsample file is `$DATA/mm10_distinct_tissue_subsample_cell_dict.json`. Its top-level
keys are the tissues (HSC, Liver, Brain, Embryo, Kidney, Skin). Each entry has `model_run` and
`subsamples`. Before a run, set each `model_run` to the holdout run of that tissue.

```bash
sbatch --array=0-5 \
    --export=ALL,SUBSAMPLE_FILE=$DATA/mm10_distinct_tissue_subsample_cell_dict.json,OUTPUT_DIR=$REPO/TETHER/testing_results/stability_results/mm10_distinct_tissue_<tag>_cells100 \
    TETHER/scripts/stability_analysis/run_generate_stability_subsample_grns.sh \
    --max_cells_per_pair 100 --batch_size 128
```

- With `SUBSAMPLE_FILE`, array task N uses key N of the file, in file order.
- `OUTPUT_DIR` sets the output folder: `<OUTPUT_DIR>/<Tissue>/subsample_<i>_grn.csv`.
- Existing GRNs are skipped. Use a new `OUTPUT_DIR` for new models, or pass `--overwrite`.
- This script does not scale the batch size. `--batch_size 128` keeps batch size × cells the same
  as in training (256 × 50).

### 9b. Jaccard of all methods

The other methods' subsample GRNs come from multiGRNtools. For mm10 they are in
`/gpfs/Labs/Uzun/SCRIPTS/PROJECTS/2024.GRN_BENCHMARKING.MOELLER/multiGRNtools/formatted_stability_GRNs_celltype/`.

```bash
sbatch -p compute -c 8 --mem=160G --time=4:00:00 -o LOGS/stability_mm10_%j.log --wrap \
    "source activate my_env && N_JOBS=4 python -u TETHER/scripts/stability_analysis/other_methods_stability.py \
     --tag mm10_distinct_tissue \
     --subsample_file $DATA/mm10_distinct_tissue_subsample_cell_dict.json \
     --other_dir /gpfs/Labs/Uzun/SCRIPTS/PROJECTS/2024.GRN_BENCHMARKING.MOELLER/multiGRNtools/formatted_stability_GRNs_celltype \
     --cells100_dir $REPO/TETHER/testing_results/stability_results/mm10_distinct_tissue_<tag>_cells100 \
     --draws8_pairs none"
```

| Option | Meaning | Default (hg38 distinct-GT set) |
|---|---|---|
| `--tag` | name of the outputs | `hg38_distinct_gt` |
| `--subsample_file` | subsample JSON | `$DATA/hg38_distinct_gt_subsample_cell_dict.json` |
| `--other_dir` | other-method GRNs, one folder per method | multiGRNtools `hg38_formatted_stability_GRNs_celltype` |
| `--cells100_dir` | TETHER GRNs of 9a (`MONICA_cells100`) | `stability_results/hg38_distinct_gt_holdouts_cells100` |
| `--cache_dir` | per-pair cache | `new_testing_results/stability_jaccard_cache_<tag>` |
| `--draws8_pairs` | 8-draw TETHER result, or `none` | an hg38 parquet |

- Outputs: `TETHER/new_testing_results/jaccard_<tag>_all_methods.parquet` and
  `jaccard_<tag>_all_methods_summary.tsv`.
- A (method, slice) pair is scored only when all 10 GRNs exist. Run the script again when more
  GRNs are finished; finished pairs load from the cache.
- `--cells100_dir` must hold all 10 GRNs of every key, or the script stops.
- `N_JOBS` sets the number of parallel pairs (default 4).

### 9c. Plots

```bash
sbatch -p compute -c 2 --mem=16G --time=0:30:00 --wrap \
    "source activate my_env && python TETHER/scripts/stability_analysis/plot_stability_figures.py --tag mm10_distinct_tissue --monica cells100"
```

- `--tag` selects `jaccard_<tag>_all_methods.parquet` (default `hg38_distinct_gt`).
- `--monica` selects the TETHER result that the plots show as MONICA: `cells100` (default),
  `8draws` or `1draw`.
- Outputs: `TETHER/new_plots/<tag>_stability_cells100/stability_method_{boxplot,heatmap}.png` and PDF
  copies in `TETHER/plots_pdf/`. Only slices that every method finished are plotted.

## Full chain example (mm10)

```bash
cd $REPO
C=$REPO/TETHER/cached_data/mm10/tf_dna_cache_<name>
J1=$(sbatch --parsable --mem=370G TETHER/bash_scripts/02a_build_tf_to_dna_cache.sh \
        --site_merge_distance 64 --false_overlap_flank 128 --cache_dir $C)
J2=$(sbatch --parsable --dependency=afterok:$J1 TETHER/bash_scripts/02b_train_tf_to_dna_model.sh --cache_dir $C)
# Wait for J2, choose the epoch in W&B, put its path in 03c/03d/03e (step 3), then:
J5=$(sbatch --parsable --array=0-16%9 --export=ALL,SPECIES=mm10 TETHER/bash_scripts/03c_build_celltype_data.sh)
# Check that every slice of slice_sets/mm10_distinct_tissue.tsv is in the caches, then:
S="--train_edges_per_epoch 250000 --sample_weight_power 0.5"
JF=$(sbatch --parsable --dependency=afterok:$J5 --gres=gpu:a100:1 --ntasks-per-node=1 --mem=128G \
        --time=48:00:00 --export=ALL,SPECIES=mm10,SLICE_SET=mm10_distinct_tissue \
        TETHER/bash_scripts/03d_train_cached_celltype_tf_to_tg_model.sh --run_name mm10_distinct_tissue_<tag> $S)
JH=$(sbatch --parsable --dependency=afterok:$J5 --array=0-5%5 \
        --export=ALL,SPECIES=mm10,SLICE_SET=mm10_distinct_tissue,HOLDOUT_BY_TASK=1,RUN_SUFFIX=_<tag> \
        TETHER/bash_scripts/03e_train_holdout_celltype_tf_to_tg_model.sh $S)
# Step 7: sbatch --dependency=afterok:$JF:$JH --array=0-6 --export=ALL,RUN_DIRS="..." ... --max_cells_per_pair 100
# Step 8: sbatch --dependency=afterok:<step 7 job> TETHER/bash_scripts/run_compare_grn_methods.sh --species mm10 --grn_suffix _cells100 --runs ...
# Step 9: set model_run in the subsample file, then 9a, 9b, 9c.
```

The chain stops for decisions after step 2 (choose the epoch) and after step 5 (check the slice
set). Watch the training jobs for a requeue (step 6).

## hg38 differences

The hg38 TF-TG recipe is the source of the mm10 recipe. The steps are the same, with these changes:

| Step | hg38 |
|---|---|
| 0 | `sbatch --export=ALL,ORGANISM=hg38,CELL_TYPE=<dataset> TETHER/bash_scripts/run_build_gt.sh`; filter file `hg38_cell_type_maps/hg38_excluded_experiments.tsv` |
| 1–2 | `sbatch --export=ALL,species=hg38 ...`; test chromosomes chr20–22 |
| 4 | `run_tf_dna_motif_baselines.sh test_set --species hg38`; notebook `hg38_tf_dna_vs_cut&run.ipynb` with `hg38_cutrun_datasets.json`; the `cutrun` mode default `--cutrun_dir` is the hg38 folder |
| 5 | `sbatch --export=ALL,SPECIES=hg38 03c_...` (22 samples, launcher array `0-21%9`). Distinct-GT set: `sbatch --array=0-11 --export=ALL,SPECIES=hg38,HG38_SET=distinct_gt 03c_...`. TF-DNA checkpoint `checkpoints/tf_dna_hg38_3930720/epoch_18.ckpt` |
| 6 | Full model: `sbatch --gres=gpu:a100:1 --ntasks-per-node=1 --mem=128G --time=48:00:00 --export=ALL,SPECIES=hg38,HG38_SET=distinct_gt 03d_... --run_name distinct_gt`. Holdouts: `sbatch --array=0-11%6 --export=ALL,SPECIES=hg38,HG38_SET=distinct_gt,HOLDOUT_BY_TASK=1 03e_...` (12 tissues, run names `no_<tissue>`). `HG38_SET=distinct_gt` sets the `--keep_slice` list in the launchers, not a slice-set file. The hg38 distinct-GT models were trained before the sampler options existed, so they used the defaults (`--sample_weight_power 0`, epoch length from the smallest sample) |
| 8 | `--species hg38`; other-method GRNs in `$DATA/hg38_formatted_GRNs_celltype/` |
| 9 | `SUBSAMPLE_FILE=$DATA/hg38_distinct_gt_subsample_cell_dict.json`, `--array=0-12`; the defaults of `other_methods_stability.py` and `plot_stability_figures.py` are the hg38 distinct-GT set |
