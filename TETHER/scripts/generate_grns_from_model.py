#!/usr/bin/env python3
"""Generate GRNs from a trained cell-type TF->TG model.

Writes the same files as celltype_model_evaluation.ipynb into the model run directory:
  test_set_grn.csv          test-chromosome edges of every training sample
  <sample>_cross_grn.csv    every edge (train, val and test chromosomes) of each
                            --holdout_sample of the run

Each GRN has the columns SampleID, CellType, Source, Target, Score, Label.

With --max_cells_per_pair N (a bag size other than the run's), the file names end in
_cells<N> (test_set_grn_cells100.csv, <sample>_cross_grn_cells100.csv), so the GRNs of
the run's own bag size stay. compare_grn_methods.py --grn_suffix _cells<N> reads them.

The edges and binding scores come from the run's prepared caches. This script only
reads those caches. It does not call prepare_data, because a manifest mismatch makes
prepare_data rebuild the cache, and the per-sample caches are shared between runs.
Binding scores that are not cached are computed into
<run_dir>/holdout_evaluation/<tissue>__<sample>/prepared.

Usage (on a GPU node):
  python generate_grns_from_model.py --run_dir celltype_joint_3899207_20261002_125401_578199
"""

import argparse
import gc
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import muon as mu
import mudata
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_cached_tf_to_tg_celltype_model import (
    PROJECT_DIR,
    TFTGEdgeBagDataset,
    normalize_slice_name,
)

from scripts.build_tf_to_tg_celltype_data import (
    BINDING_MANIFEST,
    load_binding_model,
    load_or_precompute_binding_scores,
    binding_score_cache_path
)

from models.tf_to_tg_celltype import LitTFTGRegulationModel

mudata.set_options(pull_on_update=False)

GRN_COLUMNS = ["Tissue", "SampleID", "CellType", "Source", "Target", "Score", "Label"]
CHROMOSOME_SPLITS = ("train", "val", "test")


def parse_args():
    """Parse the command line and resolve the model run directory.

    ``--run_dir`` can be a path, or a run name under
    ``PROJECT_DIR/checkpoints/celltype_tf_tg``. The parser stops with an error if
    the resolved directory has no ``run_config.json``.

    Returns:
        argparse.Namespace: The parsed arguments. ``run_dir`` is a resolved ``Path``.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--run_dir", required=True,
        help="Model run directory, or its name under checkpoints/celltype_tf_tg",
    )
    parser.add_argument(
        "--checkpoint", default="last.ckpt",
        help="Checkpoint file name in <run_dir>/checkpoints (default: last.ckpt)",
    )
    parser.add_argument(
        "--holdout_celltypes_only", action="store_true",
        help="Keep only the run's holdout cell types in the holdout sample GRNs",
    )
    parser.add_argument("--batch_size", type=int, help="Default: the run's batch size")
    parser.add_argument("--num_workers", type=int, help="Default: the run's num_workers")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing GRNs")
    parser.add_argument(
        "--max_cells_per_pair", type=int,
        help="Cells in each edge's bag. Default: the run's max_cells_per_pair. Another value "
             "adds _cells<N> to the GRN file names. Without --batch_size, the batch size is "
             "scaled to keep batch_size x cells the same as in the run (GPU memory).",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        run_dir = PROJECT_DIR / "checkpoints" / "celltype_tf_tg" / args.run_dir
    if not (run_dir / "run_config.json").is_file():
        parser.error(f"No run_config.json in {run_dir}")
    args.run_dir = run_dir
    return args


def source_specs(run_config):
    """Return the samples of a run as (tissue, sample name) tuples.

    Reads ``run_config["dataset"]`` (a ``"tissue:sample"`` string or a list of
    them). Older run configs have no ``dataset`` key; for them, the function uses
    ``run_config["tissue"]`` and ``run_config["sample_name"]``.

    Args:
        run_config (dict): The run's ``run_config.json``.

    Returns:
        list[tuple[str, str]]: One (tissue, sample name) tuple per sample.
    """
    configured = run_config.get("dataset")
    if not configured:
        configured = [f"{run_config['tissue']}:{run_config['sample_name']}"]
    if isinstance(configured, str):
        configured = [configured]
    return [tuple(value.split(":", 1)) for value in configured]


def load_multiome_data(run_config, tissue, sample_name):
    """Load a sample's RNA and ATAC data in the same order as the training script.

    The cell rows, gene columns and peak columns must match the training script,
    because the cached edges and cell pools hold row and column positions. The
    function:

    * keeps only cells that are in both modalities, in RNA order;
    * keeps only peaks on autosomes (chr1-19 for mm10, chr1-22 for other species);
    * makes gene names upper case and, if two genes then have the same name,
      keeps the gene with the most counts.

    Args:
        run_config (dict): The run's ``run_config.json``. Uses ``data_dir`` and
            ``species``.
        tissue (str): Tissue (dataset) folder name.
        sample_name (str): Sample folder name.

    Returns:
        tuple[AnnData, AnnData]: The RNA and ATAC AnnData objects, with the same
        cell rows.

    Raises:
        ValueError: If no peak name is on an autosome. Peak names must have the
            form ``chrom:start-end``.
    """
    data_dir = Path(run_config["data_dir"])
    mdata = mu.read(
        data_dir / "processed" / run_config["species"] / tissue
        / sample_name / "multiome_processed.h5mu"
    )
    rna = mdata.mod["rna"]
    atac = mdata.mod["atac"]
    shared_cells = rna.obs_names[rna.obs_names.isin(atac.obs_names)]
    rna = rna[shared_cells].copy()
    atac = atac[shared_cells].copy()

    max_autosome = 19 if run_config["species"] == "mm10" else 22
    valid_chroms = {f"chr{i}" for i in range(1, max_autosome + 1)}
    keep_peaks = np.array([
        peak.split(":", 1)[0] in valid_chroms for peak in atac.var_names
    ])
    if not keep_peaks.any():
        raise ValueError(
            f"{tissue}:{sample_name}: no peak is on a {run_config['species']} autosome. Peak names "
            f"must be chrom:start-end, and the first is {atac.var_names[0]!r}."
        )
    atac = atac[:, keep_peaks].copy()
    rna.var_names = rna.var_names.str.upper()

    # Same as the training script: if two genes differ only by case
    # (skin_late_anagen has "PISD" and "Pisd"), keep the one with the most counts.
    if not rna.var_names.is_unique:
        gene_totals = np.asarray(rna.X.sum(axis=0)).ravel()
        order = np.argsort(-gene_totals, kind="stable")
        keep_genes = np.zeros(rna.n_vars, dtype=bool)
        keep_genes[order[~rna.var_names[order].duplicated()]] = True
        rna = rna[:, keep_genes].copy()
    assert rna.var_names.is_unique

    return rna, atac


def load_cell_pools(source_dir):
    """Load the cell pool of each (sample, cell type) slice from a prepared source.

    Args:
        source_dir (Path): The sample's ``prepared_sources/<tissue>__<sample>``
            directory. It must hold ``prepared_manifest.json`` and
            ``cell_pools.npz``.

    Returns:
        dict[tuple[str, str], np.ndarray]: Maps (sample_id, cell_type) to the
        int64 row positions of that slice's cells in the RNA and ATAC matrices.
    """
    with open(source_dir / "prepared_manifest.json") as handle:
        manifest = json.load(handle)

    cell_pools = {}
    with np.load(source_dir / "cell_pools.npz", allow_pickle=False) as archive:
        for pool in manifest["outputs"]["cell_pools"]:
            cell_pools[(pool["sample_id"], pool["cell_type"])] = (
                archive[pool["array_key"]].astype(np.int64, copy=False)
            )
    return cell_pools


def load_source(run_config, tissue, sample_name):
    """Load the matrices, peak sequences and cell pools of one sample.

    Args:
        run_config (dict): The run's ``run_config.json``. Uses ``cache_dir``,
            ``data_dir`` and ``species``.
        tissue (str): Tissue (dataset) folder name.
        sample_name (str): Sample folder name.

    Returns:
        dict: The sample source, with these keys:

        * ``tissue``, ``sample_name``: The arguments.
        * ``source_dir``: The prepared source cache directory.
        * ``rna_names``: Upper-case gene names, in RNA column order.
        * ``rna_mat``, ``atac_mat``: The cells x genes and cells x peaks matrices.
        * ``atac_peak_tensor``: The encoded DNA sequence of each peak.
        * ``cell_pools``: The output of :func:`load_cell_pools`.

    Raises:
        FileNotFoundError: If the prepared source cache does not exist.
        ValueError: If the number of peaks is not the same as the number of
            cached peak sequences.
    """
    source_dir = (
        Path(run_config["cache_dir"]) / "prepared_sources" / f"{tissue}__{sample_name}"
    )
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Prepared source cache not found: {source_dir}")

    logging.info(f"Loading {tissue}:{sample_name} from {source_dir.resolve()}")
    rna, atac = load_multiome_data(run_config, tissue, sample_name)
    atac_peak_tensor = torch.load(
        source_dir / "prepared" / sample_name / "atac_peak_tensor.pt",
        map_location="cpu", weights_only=True,
    )
    if atac.n_vars != atac_peak_tensor.shape[0]:
        raise ValueError(
            f"{tissue}:{sample_name}: {atac.n_vars:,} ATAC peaks but "
            f"{atac_peak_tensor.shape[0]:,} cached peak sequences"
        )
    return {
        "tissue": tissue,
        "sample_name": sample_name,
        "source_dir": source_dir,
        "rna_names": rna.var_names.to_numpy(),
        "rna_mat": rna.X,
        "atac_mat": atac.X,
        "atac_peak_tensor": atac_peak_tensor,
        "cell_pools": load_cell_pools(source_dir),
    }


def check_gene_indices(split_df, rna_names, source=""):
    """Make sure that the cached RNA column of each TF and TG points to that gene.

    A mismatch shows that the edge cache and the current ``multiome_processed.h5mu``
    have a different gene order, for example after the h5mu was rebuilt.

    Args:
        split_df (pd.DataFrame): Edges with ``tf_rna_col``, ``tf_name``,
            ``tg_rna_col`` and ``tg_id`` columns.
        rna_names (np.ndarray): Gene names in RNA column order.
        source (str): Label for the error message.

    Raises:
        AssertionError: If one or more rows point to a different gene.
    """
    for col, name_col in (("tf_rna_col", "tf_name"), ("tg_rna_col", "tg_id")):
        found = rna_names[split_df[col].to_numpy()]
        expected = split_df[name_col].to_numpy()
        bad = found != expected
        assert not bad.any(), (
            f"{source}: {bad.sum():,} rows of {col} point to the wrong gene, "
            f"e.g. expected {expected[bad][0]}, found {found[bad][0]}"
        )


def find_cached_binding_scores(source, split_name, split_df, run_config):
    """Return the cached binding scores of a split, or None if no cache matches.

    Looks in two locations, in this order:

    1. The path that ``binding_score_cache_path`` makes from the split's edges,
       the TF-DNA checkpoint and ``max_peaks_per_tg``.
    2. The file that the source's binding manifest names for this split.

    A file is used only if its shape is (number of edges, ``max_peaks_per_tg``).

    Args:
        source (dict): A sample source from :func:`load_source`.
        split_name (str): ``"train"``, ``"val"`` or ``"test"``.
        split_df (pd.DataFrame): All edges of the split, before any cell type filter.
        run_config (dict): The run's ``run_config.json``.

    Returns:
        torch.Tensor | None: Binding scores of shape (n_edges, max_peaks_per_tg),
        or None.
    """
    source_dir = source["source_dir"]
    candidates = [binding_score_cache_path(
        source_dir / "prepared",
        split_name,
        split_df,
        tf_dna_checkpoint=Path(run_config["tf_dna_checkpoint"]),
        max_peaks_per_tg=run_config["max_peaks_per_tg"],
    )]
    binding_manifest_path = source_dir / BINDING_MANIFEST
    if binding_manifest_path.is_file():
        splits = json.loads(binding_manifest_path.read_text())["splits"]
        if split_name in splits:
            candidates.append(source_dir / splits[split_name]["file"])

    expected_shape = (len(split_df), run_config["max_peaks_per_tg"])
    for path in candidates:
        if not path.is_file():
            continue
        scores = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(scores.shape) == expected_shape:
            logging.info(f"  {split_name}: binding scores from {path}")
            return scores
        logging.warning(
            f"  {path} has shape {tuple(scores.shape)}; expected {expected_shape}"
        )
    return None


class BindingScorer:
    """Compute binding scores that are not cached. Loads the TF-DNA model on first use.

    The TF-DNA model loads only when the first uncached split needs it. If all
    scores are cached, the model does not load.

    Args:
        run_config (dict): The run's ``run_config.json``. Uses ``species``,
            ``tf_dna_checkpoint``, ``max_peaks_per_tg`` and ``binding_chunk_size``.
        device (torch.device): Device for the TF-DNA model.
    """

    def __init__(self, run_config, device):
        self.run_config = run_config
        self.device = device
        self.binding = None

    def __call__(self, name, frame, source, prepared_dir):
        """Compute the binding scores of a set of edges and save them to a cache.

        Args:
            name (str): Name of the split, for the cache file and the log.
            frame (pd.DataFrame): The edges to score.
            source (dict): A sample source from :func:`load_source`.
            prepared_dir (Path): Directory for the binding score cache.

        Returns:
            torch.Tensor: Binding scores of shape (len(frame), max_peaks_per_tg).
        """
        if self.binding is None:
            self.binding = load_binding_model(SimpleNamespace(
                species=self.run_config["species"],
                tf_dna_checkpoint=Path(self.run_config["tf_dna_checkpoint"]),
            ), self.device)
        binding_model, embeddings, masks = self.binding
        peak_tensor = source["atac_peak_tensor"].to(device=self.device, dtype=torch.uint8)
        try:
            scores, path, _ = load_or_precompute_binding_scores(
                name,
                frame,
                binding_model,
                prepared_dir=prepared_dir,
                tf_dna_checkpoint=Path(self.run_config["tf_dna_checkpoint"]),
                tf_embeddings_tensor=embeddings,
                tf_mask_tensor=masks,
                atac_peak_tensor=peak_tensor,
                max_peaks_per_tg=self.run_config["max_peaks_per_tg"],
                device=self.device,
                chunk_size=self.run_config.get("binding_chunk_size", 2048),
            )
        finally:
            del peak_tensor
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        logging.info(f"  {name}: computed binding scores into {path}")
        return scores


def load_split_edges(source, split_name, run_config, binding_scorer, run_dir,
                     celltypes=None):
    """Load the edges of one chromosome split of a sample, with their binding scores.

    Uses cached binding scores if they exist. If not, ``binding_scorer`` computes
    them into ``<run_dir>/holdout_evaluation/<tissue>__<sample>/prepared``.

    Args:
        source (dict): A sample source from :func:`load_source`.
        split_name (str): ``"train"``, ``"val"`` or ``"test"``.
        run_config (dict): The run's ``run_config.json``.
        binding_scorer (BindingScorer): Computes scores that are not cached.
        run_dir (Path): The model run directory.
        celltypes (Iterable[str] | None): Keep only edges of these cell types.
            None keeps all cell types.

    Returns:
        tuple[pd.DataFrame | None, torch.Tensor | None]: The edges and their
        binding scores, in the same row order. (None, None) if the split file
        does not exist or no edge is left after the cell type filter.
    """
    split_path = source["source_dir"] / f"edges_{split_name}.parquet"
    if not split_path.is_file():
        return None, None
    split_df = pd.read_parquet(split_path)
    check_gene_indices(
        split_df, source["rna_names"],
        source=f"{source['tissue']}:{source['sample_name']} {split_name}",
    )

    scores = find_cached_binding_scores(source, split_name, split_df, run_config)

    if celltypes is not None:
        # celltypes may mix the run_config spelling and --keep_slice names; compare both normalized.
        wanted = {normalize_slice_name(cell_type) for cell_type in celltypes}
        keep = split_df["cell_type"].map(normalize_slice_name).isin(wanted).to_numpy()
        split_df = split_df.loc[keep].reset_index(drop=True)
        if scores is not None:
            scores = scores[torch.from_numpy(keep)]
    if split_df.empty:
        return None, None

    if scores is None:
        source_key = f"{source['tissue']}__{source['sample_name']}"
        scores = binding_scorer(
            split_name, split_df, source,
            prepared_dir=run_dir / "holdout_evaluation" / source_key / "prepared",
        )
    return split_df, scores


@torch.no_grad()
def predict(model, edges, binding_scores, source, run_config, args, device, desc):
    """Return the model's edge probabilities for one sample's edges.

    Each edge gets one bag of up to ``run_config["max_cells_per_pair"]`` cells
    from its (sample, cell type) cell pool. The draw is fixed by
    ``run_config["seed"]`` and the edge's row position, so the same seed gives
    the same cells. Batch size and number of workers do not change the draw.

    Args:
        model (LitTFTGRegulationModel): The trained model, in eval mode on ``device``.
        edges (pd.DataFrame): The edges, from :func:`load_split_edges`.
        binding_scores (torch.Tensor): Binding scores of the edges, same row order.
        source (dict): A sample source from :func:`load_source`.
        run_config (dict): The run's ``run_config.json``. Uses
            ``max_peaks_per_tg``, ``max_cells_per_pair``, ``seed``, and
            ``batch_size`` and ``num_workers`` if ``args`` does not set them.
        args (Namespace): Has ``batch_size`` and ``num_workers``. None or 0
            for ``batch_size``, and None for ``num_workers``, use the run's value.
        device (torch.device): Device that the model is on.
        desc (str): Label for the progress bar.

    Returns:
        tuple[np.ndarray, pd.DataFrame]: The edge probabilities, and the edges in
        the same order (index reset).
    """
    dataset = TFTGEdgeBagDataset(
        edges,
        tf_embeddings_tensor=None,
        tf_mask_tensor=None,
        atac_peak_tensor=source["atac_peak_tensor"],
        atac_mat=source["atac_mat"],
        rna_mat=source["rna_mat"],
        cell_pools=source["cell_pools"],
        max_peaks_per_tg=run_config["max_peaks_per_tg"],
        resample_max_cells_per_pair=run_config["max_cells_per_pair"],
        resample_cells=False,
        binding_scores=binding_scores,
        seed=run_config["seed"],
    )
    num_workers = run_config["num_workers"] if args.num_workers is None else args.num_workers
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size or run_config["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        prefetch_factor=4 if num_workers > 0 else None,
    )

    logits = []
    for batch in tqdm(loader, desc=desc, unit="batch", dynamic_ncols=True, mininterval=30):
        batch = {
            key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        edge_logits, _ = model(batch)
        logits.append(edge_logits.float().cpu())
    return torch.cat(logits).sigmoid().numpy(), dataset.inputs


def to_grn(inputs, probabilities, tissue):
    """Make a GRN table from edges and their predicted probabilities.

    Args:
        inputs (pd.DataFrame): Edges with ``sample_id``, ``cell_type``,
            ``tf_name``, ``tg_id`` and ``label`` columns.
        probabilities (np.ndarray): One score per edge, in the same order.
        tissue (str): Value for the ``Tissue`` column.

    Returns:
        pd.DataFrame: The GRN, with the columns in ``GRN_COLUMNS``. Source and
        Target names are upper case.
    """
    return (
        inputs[["sample_id", "cell_type", "tf_name", "tg_id", "label"]]
        .rename(columns={
            "sample_id": "SampleID",
            "cell_type": "CellType",
            "tf_name": "Source",
            "tg_id": "Target",
            "label": "Label",
        })
        .assign(
            Tissue=tissue,
            Score=probabilities,
            Source=lambda frame: frame["Source"].astype(str).str.upper(),
            Target=lambda frame: frame["Target"].astype(str).str.upper(),
        )
        .loc[:, GRN_COLUMNS]
    )


def log_auroc(name, grn):
    """Log the number of edges and the AUROC of a GRN.

    The AUROC is NaN if all labels are the same.

    Args:
        name (str): Label for the log line.
        grn (pd.DataFrame): A GRN with ``Label`` and ``Score`` columns.
    """
    labels = grn["Label"].to_numpy()
    auroc = (
        roc_auc_score(labels, grn["Score"].to_numpy())
        if labels.min() != labels.max() else float("nan")
    )
    logging.info(f"{name}: {len(grn):,} edges, AUROC={auroc:.4f}")


def holdout_grn_paths(run_dir, holdout_specs, suffix=""):
    """Return the output CSV path of each holdout sample's GRN.

    The file name is ``<sample>_cross_grn<suffix>.csv``, as in the notebook. If two
    holdout samples have the same sample name, the file name is
    ``<tissue>__<sample>_cross_grn<suffix>.csv`` instead.

    Args:
        run_dir (Path): The model run directory.
        holdout_specs (list[tuple[str, str]]): The (tissue, sample name) of each
            holdout sample.
        suffix (str): Added to the file name, e.g. ``_cells100`` (see grn_suffix).

    Returns:
        dict[tuple[str, str], Path]: Maps (tissue, sample name) to the CSV path.
    """
    sample_names = [sample for _, sample in holdout_specs]
    paths = {}
    for tissue, sample in holdout_specs:
        stem = sample if sample_names.count(sample) == 1 else f"{tissue}__{sample}"
        paths[(tissue, sample)] = run_dir / f"{stem}_cross_grn{suffix}.csv"
    return paths


def grn_suffix(run_config, max_cells_per_pair):
    """``_cells<N>`` for a bag size other than the run's, else an empty string."""
    if max_cells_per_pair is None or max_cells_per_pair == run_config["max_cells_per_pair"]:
        return ""
    return f"_cells{max_cells_per_pair}"


def main():
    """Write the test set GRN and the holdout sample GRNs of a model run.

    Skips a GRN if its file exists, unless ``--overwrite`` is set. If the run
    used ``--keep_slice``, only those slices are predicted.
    """
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    run_dir = args.run_dir
    run_config = json.loads((run_dir / "run_config.json").read_text())
    checkpoint = run_dir / "checkpoints" / args.checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        logging.warning("CUDA is not available; predictions run on the CPU")

    specs = source_specs(run_config)
    holdout_specs = [tuple(value.split(":", 1)) for value in run_config.get("holdout_sample", [])]
    training_specs = [spec for spec in specs if spec not in holdout_specs]
    holdout_celltypes = set(run_config.get("holdout_celltype", []))
    # --keep_slice runs trained and tested on these slices only; use the same slices here.
    keep_slices = {}
    for value in run_config.get("keep_slice", []):
        tissue, sample_name, celltype = value.split(":", 2)
        keep_slices.setdefault((tissue, sample_name), set()).add(normalize_slice_name(celltype))
    if keep_slices:
        logging.info(f"Keeping only the run's --keep_slice slices: {sorted(run_config['keep_slice'])}")
    if args.holdout_celltypes_only and not holdout_celltypes:
        raise ValueError("--holdout_celltypes_only: the run did not hold out any cell types")

    suffix = grn_suffix(run_config, args.max_cells_per_pair)
    if suffix:
        run_cells = run_config["max_cells_per_pair"]
        if not args.batch_size:
            args.batch_size = max(1, run_config["batch_size"] * run_cells // args.max_cells_per_pair)
        logging.info(
            f"Cells per bag: {args.max_cells_per_pair} (run used {run_cells}), "
            f"batch size {args.batch_size}, GRN file suffix {suffix}"
        )
        run_config = {**run_config, "max_cells_per_pair": args.max_cells_per_pair}

    test_grn_path = run_dir / f"test_set_grn{suffix}.csv"
    holdout_paths = holdout_grn_paths(run_dir, holdout_specs, suffix)

    make_test_grn = args.overwrite or not test_grn_path.is_file()
    pending_holdouts = [
        spec for spec in holdout_specs if args.overwrite or not holdout_paths[spec].is_file()
    ]
    if not make_test_grn:
        logging.info(f"Test set GRN exists: {test_grn_path}")
    for spec in set(holdout_specs) - set(pending_holdouts):
        logging.info(f"Holdout GRN exists: {holdout_paths[spec]}")
    if not make_test_grn and not pending_holdouts:
        logging.info("All GRNs exist. Use --overwrite to regenerate them.")
        return

    # load_from_checkpoint restores the train-fitted input scaler from hyper_parameters.
    logging.info(f"Loading model from {checkpoint}")
    model = LitTFTGRegulationModel.load_from_checkpoint(str(checkpoint), map_location="cpu")
    model.requires_grad_(False).eval().to(device)
    binding_scorer = BindingScorer(run_config, device)

    # Test set GRN: test-chromosome edges of each training sample.
    if make_test_grn:
        test_grns = []
        for tissue, sample_name in training_specs:
            source = load_source(run_config, tissue, sample_name)
            edges, scores = load_split_edges(
                source, "test", run_config, binding_scorer, run_dir,
                keep_slices.get((tissue, sample_name)) if keep_slices else None,
            )
            if edges is not None:
                probabilities, inputs = predict(
                    model, edges, scores, source, run_config, args, device,
                    desc=f"{sample_name} test",
                )
                test_grns.append(to_grn(inputs, probabilities, tissue))
            del source
            gc.collect()

        if not test_grns:
            raise ValueError("No training sample has test edges")
        test_grn = pd.concat(test_grns, ignore_index=True)
        log_auroc("Test set", test_grn)
        test_grn.to_csv(test_grn_path, index=False)
        logging.info(f"Wrote {test_grn_path}")

    # Holdout GRNs: every chromosome split of each holdout sample.
    for tissue, sample_name in pending_holdouts:
        source = load_source(run_config, tissue, sample_name)
        celltypes = holdout_celltypes if args.holdout_celltypes_only else None
        if keep_slices:
            kept = keep_slices.get((tissue, sample_name), set())
            celltypes = kept if celltypes is None else {
                cell_type for cell_type in celltypes if normalize_slice_name(cell_type) in kept
            }
        split_grns = []
        for split_name in CHROMOSOME_SPLITS:
            edges, scores = load_split_edges(
                source, split_name, run_config, binding_scorer, run_dir, celltypes,
            )
            if edges is None:
                continue
            probabilities, inputs = predict(
                model, edges, scores, source, run_config, args, device,
                desc=f"{sample_name} {split_name}",
            )
            split_grns.append(to_grn(inputs, probabilities, tissue))
        del source
        gc.collect()

        if not split_grns:
            logging.warning(f"{tissue}:{sample_name} has no edges to predict; skipped")
            continue
        holdout_grn = pd.concat(split_grns, ignore_index=True)
        log_auroc(f"Holdout {tissue}:{sample_name}", holdout_grn)
        holdout_grn.to_csv(holdout_paths[(tissue, sample_name)], index=False)
        logging.info(f"Wrote {holdout_paths[(tissue, sample_name)]}")


if __name__ == "__main__":
    main()
