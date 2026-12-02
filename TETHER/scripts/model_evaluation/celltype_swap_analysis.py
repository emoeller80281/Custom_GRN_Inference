#!/usr/bin/env python3
"""Summarize the cell-type swap scores (celltype_swap_scores.py).

For each slice A and each other cell type B of its sample:

1. Sensitivity (all A edges): how much do the scores move when A's cells are replaced by
   B's cells, compared with a second random draw of A's own cells?
   - mean |dScore|, Spearman, top-10% Jaccard: A cells vs B cells, and A vs A (seed 2)
   - excess = var(s_A - s_B) - var(s_A - s_A2): the part of the change that is not draw noise
   - TF / TG share: fraction of var(s_B - s_A) explained by the TF mean or TG mean shift

2. Own-cells AUROC: AUROC of A's labels with A cells vs with B cells, and of B's labels
   (edges in both GT boxes) with B cells vs with A cells.

3. Paired test on edges in both GT boxes with different labels:
   correct when the score is higher with the cells of the cell type where the edge is true.
   Balanced per TF: mean of the two directions (A+B- and A-B+) per TF, then the mean over
   TFs; 95% CI from a TF bootstrap. The same test with input-only differences
   (TG expression, TG peak accessibility) and a null (A seed 2 used as "B").

Usage:
  python celltype_swap_analysis.py [--input_dir DIR] [--output_prefix PREFIX]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

PROJECT_DIR = Path(__file__).resolve().parents[2]
INPUT_DIR = PROJECT_DIR / "testing_results" / "celltype_swap" / "hg38_distinct_gt_holdouts"
OUTPUT_PREFIX = PROJECT_DIR / "new_testing_results" / "celltype_swap_hg38_distinct_gt"
TOP = 0.1
N_BOOT = 1000


def top_jaccard(a, b, top=TOP):
    k = max(1, int(round(len(a) * top)))
    ia = set(np.argpartition(-a, k - 1)[:k])
    ib = set(np.argpartition(-b, k - 1)[:k])
    return len(ia & ib) / len(ia | ib)


def share_explained(d, groups):
    """Fraction of var(d) explained by the group means of d, corrected for chance
    (epsilon squared: (SS_between - (G - 1) * MS_within) / SS_total)."""
    frame = pd.DataFrame({"d": d, "g": groups})
    means = frame.groupby("g")["d"].transform("mean").to_numpy()
    ss_total = float(((d - d.mean()) ** 2).sum())
    ss_within = float(((d - means) ** 2).sum())
    n_groups, n = frame["g"].nunique(), len(d)
    if ss_total == 0 or n <= n_groups:
        return np.nan
    return ((ss_total - ss_within) - (n_groups - 1) * ss_within / (n - n_groups)) / ss_total


def auroc(y, s):
    return roc_auc_score(y, s) if 0 < y.mean() < 1 else np.nan


def mean_per_tf_auroc(tf, y, s):
    frame = pd.DataFrame({"tf": tf, "y": y, "s": s})
    vals = [auroc(g["y"].to_numpy(), g["s"].to_numpy()) for _, g in frame.groupby("tf")]
    return float(np.nanmean(vals)) if len(vals) else np.nan


def paired_per_tf(tf, label_a, label_b, diff):
    """Per-TF balanced paired accuracy. diff = value(A) - value(B). Returns per-TF table."""
    frame = pd.DataFrame({"tf": tf, "a": label_a, "b": label_b, "d": diff})
    frame = frame[frame["a"] != frame["b"]]
    # correct: A+B- and d > 0, or A-B+ and d < 0; ties 0.5
    sign = np.sign(frame["d"].to_numpy()) * np.where(frame["a"].to_numpy() == 1, 1, -1)
    frame["correct"] = (sign > 0) + 0.5 * (sign == 0)
    frame["dir"] = np.where(frame["a"] == 1, "a_pos", "b_pos")
    acc = frame.pivot_table(index="tf", columns="dir", values="correct", aggfunc="mean")
    n = frame.pivot_table(index="tf", columns="dir", values="correct", aggfunc="size")
    if not {"a_pos", "b_pos"} <= set(acc.columns):
        return pd.DataFrame(columns=["balanced", "n_a_pos", "n_b_pos"])
    acc = acc.dropna(subset=["a_pos", "b_pos"])
    return pd.DataFrame({
        "balanced": (acc["a_pos"] + acc["b_pos"]) / 2,
        "n_a_pos": n.loc[acc.index, "a_pos"],
        "n_b_pos": n.loc[acc.index, "b_pos"],
    })


def boot_ci(values, rng):
    values = np.asarray(values)
    if len(values) < 2:
        return np.nan, np.nan
    boots = rng.choice(values, size=(N_BOOT, len(values)), replace=True).mean(axis=1)
    return tuple(np.percentile(boots, [2.5, 97.5]))


def analyze(df, rng):
    rows, tf_tables = [], []
    tissue, cell_a = df["tissue"].iat[0], df["cell_type"].iat[0]
    others = [c.split("__", 1)[1] for c in df.columns
              if c.startswith("score__") and c not in ("score__self", "score__self_seed2")]
    s_a = df["score__self"].to_numpy()
    s_a2 = df["score__self_seed2"].to_numpy()
    tf, tg = df["tf_name"].to_numpy(), df["tg_id"].to_numpy()
    y_a = df["label"].to_numpy()
    noise_var = np.var(s_a - s_a2)

    for b in others:
        s_b = df[f"score__{b}"].to_numpy()
        d = s_b - s_a
        row = {
            "tissue": tissue, "cell_type": cell_a, "other": b, "edges": len(df),
            "mean_abs_d_other": float(np.mean(np.abs(d))),
            "mean_abs_d_seed": float(np.mean(np.abs(s_a2 - s_a))),
            "spearman_other": float(spearmanr(s_a, s_b)[0]),
            "spearman_seed": float(spearmanr(s_a, s_a2)[0]),
            "jaccard_other": top_jaccard(s_a, s_b),
            "jaccard_seed": top_jaccard(s_a, s_a2),
            "excess_var_share": float((np.var(d) - noise_var) / np.var(d)),
            "tf_share": share_explained(d, tf),
            "tg_share": share_explained(d, tg),
            "auroc_A_cellsA": auroc(y_a, s_a),
            "auroc_A_cellsB": auroc(y_a, s_b),
            "perTF_auroc_A_cellsA": mean_per_tf_auroc(tf, y_a, s_a),
            "perTF_auroc_A_cellsB": mean_per_tf_auroc(tf, y_a, s_b),
        }
        both = df[f"label__{b}"].notna().to_numpy()
        y_b = df.loc[both, f"label__{b}"].to_numpy().astype(int)
        row.update({
            "edges_both_gt": int(both.sum()),
            "label_disagree": int((y_a[both] != y_b).sum()),
            "auroc_B_cellsB": auroc(y_b, s_b[both]),
            "auroc_B_cellsA": auroc(y_b, s_a[both]),
        })
        tests = {
            "model": s_a - s_b,
            "null_seed": s_a - s_a2,
            "tg_expr": df["tgexpr__self"].to_numpy() - df[f"tgexpr__{b}"].to_numpy(),
            "tg_access": df["tgacc__self"].to_numpy() - df[f"tgacc__{b}"].to_numpy(),
        }
        for name, diff in tests.items():
            per_tf = paired_per_tf(tf[both], y_a[both], y_b, diff[both])
            lo, hi = boot_ci(per_tf["balanced"].to_numpy(), rng)
            row[f"paired_{name}"] = float(per_tf["balanced"].mean()) if len(per_tf) else np.nan
            row[f"paired_{name}_lo"], row[f"paired_{name}_hi"] = lo, hi
            if name == "model":
                row["paired_n_tf"] = len(per_tf)
                tf_tables.append(per_tf.reset_index().assign(tissue=tissue, cell_type=cell_a, other=b))
        rows.append(row)
    return rows, tf_tables


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output_prefix", type=Path, default=OUTPUT_PREFIX)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    rows, tf_tables = [], []
    for path in sorted(args.input_dir.glob("*.parquet")):
        r, t = analyze(pd.read_parquet(path), rng)
        rows += r
        tf_tables += t
        print(f"{path.stem}: {len(r)} cell-type pairs", flush=True)

    summary = pd.DataFrame(rows)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(f"{args.output_prefix}_pairs.tsv", sep="\t", index=False)
    if tf_tables:
        pd.concat(tf_tables, ignore_index=True).to_csv(
            f"{args.output_prefix}_paired_per_tf.tsv", sep="\t", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    show = ["tissue", "other", "mean_abs_d_other", "mean_abs_d_seed", "jaccard_other", "jaccard_seed",
            "excess_var_share", "tf_share", "tg_share", "auroc_A_cellsA", "auroc_A_cellsB",
            "auroc_B_cellsB", "auroc_B_cellsA", "paired_n_tf", "paired_model", "paired_model_lo",
            "paired_model_hi", "paired_null_seed", "paired_tg_expr", "paired_tg_access"]
    print(summary[show].round(3).to_string(index=False))
    print("\nMedian over pairs:")
    print(summary[show[2:]].median().round(3).to_string())


if __name__ == "__main__":
    main()
