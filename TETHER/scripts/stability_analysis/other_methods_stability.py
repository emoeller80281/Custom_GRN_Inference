"""Top-10% Jaccard stability of the subsample GRNs of every method (TETHER and multiGRNtools).

The defaults are the hg38 distinct_gt set. For another set give its subsample file, folders and
tag, for example the mm10 distinct-tissue set:
  python other_methods_stability.py --tag mm10_distinct_tissue \
      --subsample_file .../mm10_distinct_tissue_subsample_cell_dict.json \
      --other_dir .../multiGRNtools/formatted_stability_GRNs_celltype \
      --cells100_dir TETHER/testing_results/stability_results/mm10_distinct_tissue_holdouts_cells100 \
      --draws8_pairs none

Only (method, slice) pairs with all 10 subsample GRNs are scored; rerun when the
array finishes and the finished pairs load from the cache.

Uses tissue_stability() from scripts/model_evaluation/stability_jaccard.py and
writes the same cache files as compute_stability() (same names, same fingerprint,
int subsample labels as in stability.ipynb), into the cache folder that already
holds the TETHER (method key MONICA) entries.

Outputs in TETHER/new_testing_results/ (<tag> = --tag):
  jaccard_<tag>_all_methods.parquet   every pair; MONICA = 1 draw of 50 cells, MONICA_8draws = mean of
                                      8 draws, MONICA_cells100 = 1 draw of 100 cells (2026-12-11).
                                      MONICA is left out when its cache is missing for a slice, and
                                      MONICA_8draws when --draws8_pairs is "none".
  jaccard_<tag>_all_methods_summary.tsv  median Jaccard per method x slice, plus edge counts
"""
import argparse
import os
import sys
from pathlib import Path

import json
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

TETHER = Path("/gpfs/Labs/Uzun/SCRIPTS/PROJECTS/2024.SINGLE_CELL_GRN_INFERENCE.MOELLER/TETHER")
sys.path.insert(0, str(TETHER))
from scripts.model_evaluation.stability_jaccard import grn_fingerprint, tissue_stability  # noqa: E402

SUBSAMPLE_FILE = Path(
    "/gpfs/Labs/Uzun/DATA/PROJECTS/2024.SINGLE_CELL_GRN_INFERENCE.MOELLER/hg38_distinct_gt_subsample_cell_dict.json"
)
OTHER_DIR = Path(
    "/gpfs/Labs/Uzun/SCRIPTS/PROJECTS/2024.GRN_BENCHMARKING.MOELLER/multiGRNtools/hg38_formatted_stability_GRNs_celltype"
)
CACHE_DIR = TETHER / "new_testing_results/stability_jaccard_cache_hg38_distinct_gt"
# TETHER GRNs from generate_stability_subsample_grns.py --max_cells_per_pair 100 (job 4058431)
CELLS100_DIR = TETHER / "testing_results/stability_results/hg38_distinct_gt_holdouts_cells100"
CELLS100_METHOD = "MONICA_cells100"
DRAWS8_PAIRS = Path("/gpfs/Home/esm5360/claude_scratch/hg38_stability_draws8/draws8_pairs.parquet")
OUT_DIR = TETHER / "new_testing_results"

METHODS = ["Pando", "FigR", "SCENIC_PLUS", "LINGER", "CellOracle"]
TOP_PCT = 0.1
N_SUB = 10


def grn_path(method, info, i):
    prefix = method.lower().replace("_", "")
    cell_type = info["cell_type"].replace(" ", "_")
    return OTHER_DIR / method / f"{prefix}_{cell_type}_{info['sample_name']}_sub{i}.tsv"


def cache_path(method, tissue):
    return CACHE_DIR / f"{method}__{tissue}__top{TOP_PCT:g}.parquet"


def load_grn(method, info):
    parts = []
    for i in range(N_SUB):
        df = pd.read_csv(
            grn_path(method, info, i),
            sep="\t",
            usecols=["Source", "Target", "Score"],
            dtype={"Source": "category", "Target": "category", "Score": "float64"},
        )
        df["subsample"] = i
        parts.append(df)
    # Categories differ between files, so concat gives object columns that point at
    # the shared category strings (8 bytes per row), not one string per row.
    grn = pd.concat(parts, ignore_index=True)
    grn["Source"] = grn["Source"].astype(object)
    grn["Target"] = grn["Target"].astype(object)
    return grn


def run_pair(method, tissue, info):
    grn = load_grn(method, info)
    fp = grn_fingerprint(grn)
    edges = grn.groupby("subsample").size()
    path = cache_path(method, tissue)
    if path.exists():
        cached = pd.read_parquet(path)
        if (cached["input_fingerprint"] == fp).all():
            return cached.drop(columns="input_fingerprint"), float(edges.median()), "cached"
    res = tissue_stability(method, tissue, grn[["subsample", "Source", "Target", "Score"]], TOP_PCT)
    res["input_fingerprint"] = fp
    res.to_parquet(path, index=False)
    return res.drop(columns="input_fingerprint"), float(edges.median()), "computed"


def run_monica_cells100(tissue):
    """Jaccard of the 100-cell TETHER GRNs, loaded as stability.ipynb loads MONICA (int subsample labels)."""
    parts = []
    for i in range(N_SUB):
        df = pd.read_csv(CELLS100_DIR / tissue / f"subsample_{i}_grn.csv", usecols=["Source", "Target", "Score"])
        df["subsample"] = i
        parts.append(df)
    grn = pd.concat(parts, ignore_index=True)
    fp = grn_fingerprint(grn)
    path = cache_path(CELLS100_METHOD, tissue)
    if path.exists():
        cached = pd.read_parquet(path)
        if (cached["input_fingerprint"] == fp).all():
            return cached.drop(columns="input_fingerprint"), "cached"
    res = tissue_stability(CELLS100_METHOD, tissue, grn[["subsample", "Source", "Target", "Score"]], TOP_PCT)
    res["input_fingerprint"] = fp
    res.to_parquet(path, index=False)
    return res.drop(columns="input_fingerprint"), "computed"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--subsample_file", type=Path, default=SUBSAMPLE_FILE)
    parser.add_argument("--other_dir", type=Path, default=OTHER_DIR,
                        help="multiGRNtools formatted stability GRNs, one folder per method")
    parser.add_argument("--cells100_dir", type=Path, default=CELLS100_DIR,
                        help="TETHER GRNs of generate_stability_subsample_grns.py --max_cells_per_pair 100")
    parser.add_argument("--cache_dir", type=Path, default=None,
                        help="Default: new_testing_results/stability_jaccard_cache_<tag>")
    parser.add_argument("--draws8_pairs", default=str(DRAWS8_PAIRS),
                        help='Parquet of the 8-draw TETHER analysis, or "none" to leave MONICA_8draws out')
    parser.add_argument("--tag", default="hg38_distinct_gt", help="Output names: jaccard_<tag>_all_methods.*")
    return parser.parse_args()


def main():
    global SUBSAMPLE_FILE, OTHER_DIR, CELLS100_DIR, CACHE_DIR, DRAWS8_PAIRS
    args = parse_args()
    SUBSAMPLE_FILE, OTHER_DIR, CELLS100_DIR = args.subsample_file, args.other_dir, args.cells100_dir
    CACHE_DIR = args.cache_dir or TETHER / f"new_testing_results/stability_jaccard_cache_{args.tag}"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    DRAWS8_PAIRS = None if args.draws8_pairs.lower() == "none" else Path(args.draws8_pairs)
    sub = json.load(open(SUBSAMPLE_FILE))

    tasks, skipped = [], []
    for method in METHODS:
        for tissue, info in sub.items():
            n = sum(grn_path(method, info, i).exists() for i in range(N_SUB))
            (tasks if n == N_SUB else skipped).append((method, tissue, n))
    print(f"{len(tasks)} complete (method, slice) pairs; skipped {len(skipped)}:")
    for m, t, n in skipped:
        print(f"  {m:<12} {t:<22} {n}/{N_SUB}")

    # Largest methods first so the long LINGER pairs do not run last
    order = {"LINGER": 0, "FigR": 1, "CellOracle": 2, "Pando": 3, "SCENIC_PLUS": 4}
    tasks.sort(key=lambda x: order[x[0]])
    n_jobs = int(os.environ.get("N_JOBS", 4))
    out = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(run_pair)(m, t, sub[t]) for m, t, _ in tasks
    )
    for (m, t, _), (_, _, status) in zip(tasks, out):
        print(f"  {status:<9} {m:<12} {t}")

    other = pd.concat([r[0] for r in out], ignore_index=True)
    edge_counts = pd.DataFrame(
        [{"method_name": m, "tissue_name": t, "median_edges": r[1]} for (m, t, _), r in zip(tasks, out)]
    )

    # TETHER: 1 draw from its cache (written by stability.ipynb), 8-draw mean from the draws analysis
    tether = []
    no_cache = [t for t in sub if not cache_path("MONICA", t).exists()]
    if no_cache:
        print(f"MONICA (1 draw of 50 cells) left out: no cache for {no_cache} in {CACHE_DIR}")
    else:
        tether.append(pd.concat(
            [pd.read_parquet(cache_path("MONICA", t)).drop(columns="input_fingerprint") for t in sub],
            ignore_index=True,
        ))
    if DRAWS8_PAIRS is not None:
        d8 = pd.read_parquet(DRAWS8_PAIRS)
        d8 = d8[(d8["comparison"] == "different_subsamples") & (d8["n_draws"] == 8)].copy()
        d8["method_name"] = "MONICA_8draws"
        tether.append(d8)

    # TETHER: one bag of 100 cells per edge
    missing = [t for t in sub if not all((CELLS100_DIR / t / f"subsample_{i}_grn.csv").exists() for i in range(N_SUB))]
    if missing:
        raise FileNotFoundError(f"{CELLS100_METHOD}: incomplete GRNs for {missing} in {CELLS100_DIR}")
    c100_out = Parallel(n_jobs=n_jobs, verbose=5)(delayed(run_monica_cells100)(t) for t in sub)
    for t, (_, status) in zip(sub, c100_out):
        print(f"  {status:<9} {CELLS100_METHOD:<12} {t}")
    c100 = pd.concat([r[0] for r in c100_out], ignore_index=True)
    tether = [df[c100.columns] for df in tether] + [c100]

    allm = pd.concat([*tether, other], ignore_index=True)
    allm.to_parquet(OUT_DIR / f"jaccard_{args.tag}_all_methods.parquet", index=False)

    summary = (
        allm.groupby(["method_name", "tissue_name"])[["jaccard_index", "random_jaccard_index", "universe_jaccard"]]
        .median()
        .reset_index()
        .merge(edge_counts, on=["method_name", "tissue_name"], how="left")
    )
    summary.to_csv(OUT_DIR / f"jaccard_{args.tag}_all_methods_summary.tsv", sep="\t", index=False)

    # Compare methods on the slices every method has finished
    done = summary.groupby("tissue_name")["method_name"].nunique()
    common = done[done == done.max()].index
    print(f"\nSlices finished by every method ({len(common)}): {', '.join(sorted(common))}")

    pd.set_option("display.width", 250)
    tab = summary.pivot(index="tissue_name", columns="method_name", values="jaccard_index")
    tab = tab[[c for c in ["MONICA", "MONICA_8draws", CELLS100_METHOD, "LINGER", "CellOracle", "FigR", "Pando", "SCENIC_PLUS"] if c in tab]]
    print("\n== median top-10% Jaccard (45 pairs)")
    print(tab.round(3).to_string())
    print("\n== median over the common slices")
    print(tab.loc[common].median().round(3).to_string())
    print("\n== universe Jaccard (edge-set overlap between subsamples), median over common slices")
    print(summary[summary["tissue_name"].isin(common)].groupby("method_name")["universe_jaccard"].median().round(3).to_string())
    print("\n== median edges per subsample GRN, median over common slices")
    print(summary[summary["tissue_name"].isin(common)].groupby("method_name")["median_edges"].median().round(0).to_string())


if __name__ == "__main__":
    main()
