#!/usr/bin/env python3
"""Score one cell type's edges with the cells of each other cell type of the same sample.

Test: does the model predict a TF-TG edge differently when only the cell type changes?
Inside one sample the peaks, binding scores and edge rows stay the same. Only the cell
pool that the 50-cell bags are drawn from changes.

For the slice <key> of the subsample file (its holdout model is the entry's model_run),
the edges of cell type A (all chromosomes) are scored with:
  - pool A, seed s      -> score__self
  - pool A, seed s + 1  -> score__self_seed2   (draw noise baseline)
  - pool B, seed s      -> score__<B>          for each other cell type B of the sample
Labels of B for the same (TF, TG) are merged in as label__<B> (missing when the pair is
not in B's ground-truth box). Pool means of the inputs are saved for input-only controls:
tgexpr__<pool>, tgacc__<pool> (mean over the edge's peaks), tfexpr__<pool>.

Writes <output_dir>/<key>.parquet.

Usage (GPU node):
  python celltype_swap_scores.py --tissue Liver
"""

import argparse
import gc
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate_grns_from_model import (  # noqa: E402
    CHROMOSOME_SPLITS,
    PROJECT_DIR,
    BindingScorer,
    LitTFTGRegulationModel,
    load_split_edges,
    predict,
)
from stability_analysis.generate_stability_subsample_grns import load_source  # noqa: E402

SUBSAMPLE_FILE = Path(
    "/gpfs/Labs/Uzun/DATA/PROJECTS/2024.SINGLE_CELL_GRN_INFERENCE.MOELLER/"
    "hg38_distinct_gt_subsample_cell_dict.json"
)
OUTPUT_DIR = PROJECT_DIR / "testing_results" / "celltype_swap" / "hg38_distinct_gt_holdouts"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--tissue", required=True, help="Top-level key of the subsample file")
    parser.add_argument("--subsample_file", type=Path, default=SUBSAMPLE_FILE)
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--run_dir", help="Model run name; default: the entry's model_run")
    parser.add_argument("--checkpoint", default="last.ckpt")
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--num_workers", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max_edges", type=int, help="Smoke test: keep a random subset of A edges")
    return parser.parse_args()


def pool_mean(matrix, pool):
    block = matrix[pool]
    mean = block.mean(axis=0)
    return np.asarray(mean).ravel().astype(np.float32)


def mean_peak_access(peak_cols, peak_means):
    out = np.full(len(peak_cols), np.nan, dtype=np.float32)
    for i, cols in enumerate(peak_cols):
        if len(cols):
            out[i] = peak_means[np.asarray(cols, dtype=np.int64)].mean()
    return out


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    entry = json.loads(args.subsample_file.read_text())[args.tissue]
    dataset, sample, cell_type = entry["dataset"], entry["sample_name"], entry["cell_type"]
    out_path = args.output_dir / f"{args.tissue}.parquet"
    if out_path.is_file() and not args.overwrite:
        logging.info(f"{out_path} exists. Use --overwrite.")
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)

    run_dir = PROJECT_DIR / "checkpoints" / "celltype_tf_tg" / (args.run_dir or entry["model_run"])
    run_config = json.loads((run_dir / "run_config.json").read_text())
    logging.info(f"{args.tissue}: {dataset}:{sample} {cell_type}, model {run_dir.name}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LitTFTGRegulationModel.load_from_checkpoint(
        str(run_dir / "checkpoints" / args.checkpoint), map_location="cpu")
    model.requires_grad_(False).eval().to(device)
    binding_scorer = BindingScorer(run_config, device)

    source = load_source(run_config, dataset, sample, sample)
    pools = {ct: pos for (s, ct), pos in source["cell_pools"].items() if s == sample}
    if cell_type not in pools:
        raise KeyError(f"No pool for {cell_type}; pools: {sorted(pools)}")
    others = sorted(ct for ct in pools if ct != cell_type)
    logging.info("Pools: " + ", ".join(f"{ct}={len(p):,}" for ct, p in pools.items()))

    # Edges of A (all chromosome splits) with their binding scores.
    edge_parts, score_parts = [], []
    for split_name in CHROMOSOME_SPLITS:
        edges, scores = load_split_edges(
            source, split_name, run_config, binding_scorer, run_dir, celltypes={cell_type})
        if edges is not None:
            edge_parts.append(edges.assign(split=split_name))
            score_parts.append(scores)
    edges = pd.concat(edge_parts, ignore_index=True)
    scores = torch.cat(score_parts)
    if edges.duplicated(["tf_name", "tg_id"]).any():
        raise ValueError("Duplicate (tf_name, tg_id) rows in the A edges")
    if args.max_edges and len(edges) > args.max_edges:
        keep = np.sort(np.random.default_rng(0).choice(len(edges), args.max_edges, replace=False))
        edges, scores = edges.iloc[keep].reset_index(drop=True), scores[torch.from_numpy(keep)]
    logging.info(f"{cell_type}: {len(edges):,} edges")

    out = edges[["tf_name", "tg_id", "split", "label"]].copy()
    pa = edges["peak_atac_cols"].to_numpy()
    out["n_peaks"] = [len(c) for c in pa]

    key = (sample, cell_type)
    full_a = source["cell_pools"][key]
    runs = [("self", cell_type, 0), ("self_seed2", cell_type, 1)] + [(ct, ct, 0) for ct in others]
    for name, pool_ct, seed_add in runs:
        source["cell_pools"][key] = pools[pool_ct] if pool_ct != cell_type else full_a
        cfg = {**run_config, "seed": run_config["seed"] + seed_add}
        probs, _ = predict(model, edges, scores, source, cfg, args, device,
                           desc=f"{args.tissue} cells={name}")
        out[f"score__{name}"] = probs
        logging.info(f"cells={name}: mean score {probs.mean():.4f}")
        gc.collect()
    source["cell_pools"][key] = full_a

    # Pool-mean inputs for input-only controls.
    tg_col = edges["tg_rna_col"].to_numpy(np.int64)
    tf_col = edges["tf_rna_col"].to_numpy(np.int64)
    for ct in [cell_type] + others:
        rna_mean = pool_mean(source["rna_mat"], pools[ct])
        atac_mean = pool_mean(source["atac_mat"], pools[ct])
        name = "self" if ct == cell_type else ct
        out[f"tgexpr__{name}"] = rna_mean[tg_col]
        out[f"tfexpr__{name}"] = rna_mean[tf_col]
        out[f"tgacc__{name}"] = mean_peak_access(pa, atac_mean)

    # Labels of the other cell types for the same (TF, TG).
    src = source["source_dir"]
    all_labels = pd.concat([
        pd.read_parquet(src / f"edges_{s}.parquet", columns=["cell_type", "tf_name", "tg_id", "label"])
        for s in CHROMOSOME_SPLITS if (src / f"edges_{s}.parquet").is_file()
    ], ignore_index=True)
    for ct in others:
        lab = all_labels[all_labels["cell_type"] == ct]
        lab = lab.drop_duplicates(["tf_name", "tg_id"])[["tf_name", "tg_id", "label"]]
        out = out.merge(lab.rename(columns={"label": f"label__{ct}"}), on=["tf_name", "tg_id"], how="left")
        n = out[f"label__{ct}"].notna().sum()
        logging.info(f"{ct}: {n:,} of {len(out):,} A edges are in its GT box")

    out.attrs = {}
    out.assign(tissue=args.tissue, sample=sample, cell_type=cell_type, model_run=run_dir.name) \
        .to_parquet(out_path, index=False)
    logging.info(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
