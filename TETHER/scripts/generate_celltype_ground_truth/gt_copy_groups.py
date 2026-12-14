"""Find cell-type ground truth (GT) files that are copies or near-copies of each other.

Two slices whose GT files hold the same TF-TG edges give the same labels, so a model trained on
one is scored on its own training labels when the other is held out. A distinct-GT training set
keeps one slice per copy group, and no group may span two holdout tissues.

Reads every <gt_dir>/<dataset>/<slice>_ground_truth.parquet and writes, in --out_dir:
  gt_files.tsv        one row per file: dataset, slice, edges, TFs, edge hash, exact-copy group
  gt_near_copies.tsv  pairs of distinct edge sets with edge Jaccard >= --min_jaccard, or with
                      most shared TFs given the same target set (>= --min_same_tf_fraction)

Usage (compute node only):
  python gt_copy_groups.py --gt_dir data/ground_truth_files/cell_type_specific/mm10 \
      --out_dir data/ground_truth_files/cell_type_specific/reports/gt_copy_groups_mm10
  Add --datasets kidney mESC ... to read only some dataset folders.
"""
import argparse
import hashlib
import itertools
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def edge_codes(edges: pd.DataFrame) -> np.ndarray:
    """Sorted unique uint64 code per (Source, Target) edge, case-insensitive."""
    pairs = edges["Source"].str.upper() + "\t" + edges["Target"].str.upper()
    return np.unique(pd.util.hash_pandas_object(pairs, index=False).to_numpy())


def edge_hash(edges: pd.DataFrame) -> str:
    """md5 of the sorted unique edge list: equal hashes mean identical edge sets."""
    pairs = sorted(set(zip(edges["Source"].str.upper(), edges["Target"].str.upper())))
    return hashlib.md5("\n".join(f"{s}\t{t}" for s, t in pairs).encode()).hexdigest()[:8]


def same_target_fraction(a: pd.DataFrame, b: pd.DataFrame) -> tuple[int, float]:
    """(shared TFs, fraction of shared TFs whose target sets are identical)."""
    targets_a = a.groupby(a["Source"].str.upper())["Target"].agg(lambda s: frozenset(s.str.upper()))
    targets_b = b.groupby(b["Source"].str.upper())["Target"].agg(lambda s: frozenset(s.str.upper()))
    shared = targets_a.index.intersection(targets_b.index)
    if len(shared) == 0:
        return 0, 0.0
    same = sum(targets_a[tf] == targets_b[tf] for tf in shared)
    return len(shared), same / len(shared)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt_dir", type=Path, required=True, help="<gt_root>/<organism>, holding one folder per dataset")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--datasets", nargs="*", default=None, help="dataset folders to read (default: all)")
    ap.add_argument("--min_jaccard", type=float, default=0.3)
    ap.add_argument("--min_same_tf_fraction", type=float, default=0.5)
    args = ap.parse_args()

    dataset_dirs = sorted(p for p in args.gt_dir.iterdir() if p.is_dir())
    if args.datasets:
        dataset_dirs = [p for p in dataset_dirs if p.name in set(args.datasets)]
    files = [f for d in dataset_dirs for f in sorted(d.glob("*_ground_truth.parquet"))]
    assert files, f"no *_ground_truth.parquet under {args.gt_dir}"

    rows, edges_by_hash, codes_by_hash = [], {}, {}
    for path in files:
        edges = pd.read_parquet(path, columns=["Source", "Target"])
        digest = edge_hash(edges)
        rows.append({
            "dataset": path.parent.name,
            "slice": path.name.removesuffix("_ground_truth.parquet"),
            "edges": len(edges.drop_duplicates()),
            "tfs": edges["Source"].str.upper().nunique(),
            "edge_hash": digest,
            "file_date": pd.Timestamp(path.stat().st_mtime, unit="s").strftime("%Y-%m-%d"),
        })
        if digest not in edges_by_hash:
            edges_by_hash[digest] = edges.drop_duplicates()
            codes_by_hash[digest] = edge_codes(edges)
    table = pd.DataFrame(rows)
    group_size = table.groupby("edge_hash")["slice"].transform("size")
    table["copies"] = group_size
    table["copy_group"] = table.groupby("edge_hash")["slice"].transform(
        lambda s: " = ".join(f"{d}:{c}" for d, c in zip(table.loc[s.index, "dataset"], s)))
    logging.info(f"{len(table)} GT files, {table['edge_hash'].nunique()} distinct edge sets")

    pair_rows = []
    for h1, h2 in itertools.combinations(sorted(codes_by_hash), 2):
        c1, c2 = codes_by_hash[h1], codes_by_hash[h2]
        shared = len(np.intersect1d(c1, c2, assume_unique=True))
        jaccard = shared / (len(c1) + len(c2) - shared)
        if jaccard < 0.05:
            continue
        shared_tfs, same_fraction = same_target_fraction(edges_by_hash[h1], edges_by_hash[h2])
        if jaccard >= args.min_jaccard or same_fraction >= args.min_same_tf_fraction:
            name = lambda h: table.loc[table["edge_hash"] == h, "copy_group"].iloc[0]  # noqa: E731
            pair_rows.append({
                "group_a": name(h1), "group_b": name(h2), "hash_a": h1, "hash_b": h2,
                "edge_jaccard": round(jaccard, 3), "edges_a": len(c1), "edges_b": len(c2),
                "shared_tfs": shared_tfs, "same_target_tf_fraction": round(same_fraction, 3),
            })
    near = pd.DataFrame(pair_rows)
    if len(near):
        near = near.sort_values("edge_jaccard", ascending=False)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    table.sort_values(["copies", "edge_hash", "dataset"], ascending=[False, True, True]).to_csv(
        args.out_dir / "gt_files.tsv", sep="\t", index=False)
    near.to_csv(args.out_dir / "gt_near_copies.tsv", sep="\t", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    exact = table[table["copies"] > 1].drop_duplicates("edge_hash")
    print(f"\nExact-copy groups ({len(exact)}):")
    print(exact[["copy_group", "edges", "tfs"]].to_string(index=False))
    print(f"\nNear-copy pairs ({len(near)}):")
    if len(near):
        print(near[["group_a", "group_b", "edge_jaccard", "same_target_tf_fraction"]].to_string(index=False))
    logging.info(f"Wrote gt_files.tsv and gt_near_copies.tsv in {args.out_dir}")


if __name__ == "__main__":
    main()
