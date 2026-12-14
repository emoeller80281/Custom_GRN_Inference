"""Stability boxplot + heatmap of the holdout subsample GRNs, in the style of
stability.ipynb (cells 16-17, the mm10 figures in new_plots/mouse_stability/).

--tag picks the set (default hg38_distinct_gt; mm10: mm10_distinct_tissue). <set> below = --tag.
Input : TETHER/new_testing_results/jaccard_<set>_all_methods.parquet
        (made by other_methods_stability.py; MONICA = 1 draw of 50 cells, MONICA_8draws = mean of
        8 draws, MONICA_cells100 = 1 draw of 100 cells).
        --monica picks the TETHER result shown as MONICA; the other TETHER rows are left out.
Output: TETHER/new_plots/<set>_stability<tag>/stability_method_{boxplot,heatmap}.png
        + PDF copies in TETHER/plots_pdf/<set>_stability<tag>/
        tag: "" for --monica 8draws (the 2026-12-03 figures), "_cells100" for --monica cells100.

Only slices that every method has finished are plotted, so each box covers the same slices.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_DIR = Path("/gpfs/Labs/Uzun/SCRIPTS/PROJECTS/2024.SINGLE_CELL_GRN_INFERENCE.MOELLER/TETHER")
# --monica choice -> (method_name in IN_FILE, output folder tag)
MONICA_VARIANTS = {
    "cells100": ("MONICA_cells100", "_cells100"),
    "8draws": ("MONICA_8draws", ""),
    "1draw": ("MONICA", "_1draw"),
}
TETHER_METHODS = {name for name, _ in MONICA_VARIANTS.values()}

fm.fontManager.addfont(PROJECT_DIR / "fonts" / "Arial.ttf")
arial = fm.FontProperties(fname=PROJECT_DIR / "fonts" / "Arial.ttf").get_name()
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = [arial, "Helvetica", "Liberation Sans", "DejaVu Sans"]
mpl.rcParams["pdf.fonttype"] = 42

method_rename_map = {
    "MONICA": "MONICA",
    "LINGER": "LINGER",
    "SCENIC_PLUS": "SCENIC+",
    "CellOracle": "CellOracle",
    "FigR": "FigR",
    "Pando": "Pando",
}

method_color_dict = {
    "MONICA": "#4195df",
    "LINGER": "#EF767A",
    "CellOracle": "#F9C60D",
    "Pando": "#EF9CFA",
    "SCENIC_PLUS": "#82EC32",
    "FigR": "#FDA7BB",
    "GRaNIE": "#F98637",
}


def plot_method_stability_boxplot(jaccard_plot_df, method_rename_map, method_color_dict):
    fig, ax = plt.subplots(figsize=(7, 5))

    medians = (
        jaccard_plot_df.groupby("method_name")["jaccard_index"]
        .median()
        .sort_values(ascending=False)
    )
    median_order = medians.index

    sns.boxplot(
        data=jaccard_plot_df,
        x="method_name",
        y="jaccard_index",
        showfliers=False,
        hue="method_name",
        saturation=1,
        palette=method_color_dict,
        order=median_order,
        hue_order=median_order,
        legend=False,
        ax=ax,
    )

    ax.set_title("Stability", fontsize=18)
    ax.set_xticks(range(len(median_order)))
    ax.set_xticklabels(
        [method_rename_map.get(m, m) for m in median_order],
        rotation=45, ha="right", fontsize=14,
    )
    ax.tick_params(axis="y", labelsize=14)
    ax.set_ylabel("Pairwise Jaccard Index", fontsize=16)
    ax.set_xlabel("")
    ax.set_ylim(0, 1)

    handles = [
        mpatches.Patch(
            color=method_color_dict[m],
            label=f"{method_rename_map.get(m, m)} = {medians[m]:.3f}",
        )
        for m in median_order
    ]
    ax.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=14,
        title="Median Jaccard",
        title_fontsize=16,
        frameon=False,
    )
    return fig, ax


def plot_method_stability_heatmap(jaccard_plot_df, method_rename_map, tissue_rename_map=None):
    tissue_rename_map = tissue_rename_map or {}

    # Median over the 45 subsample pairs for each (method, tissue)
    med_df = (
        jaccard_plot_df
        .groupby(["method_name", "tissue_name"], sort=False)[["jaccard_index", "random_jaccard_index"]]
        .median()
        .rename(columns={"jaccard_index": "Stability", "random_jaccard_index": "Random"})
        .reset_index()
    )
    long_df = med_df.melt(
        id_vars=["method_name", "tissue_name"],
        value_vars=["Stability", "Random"],
        var_name="kind",
        value_name="value",
    )
    heat = long_df.pivot_table(index=["tissue_name", "kind"], columns="method_name", values="value")

    tissue_order = list(dict.fromkeys(jaccard_plot_df["tissue_name"]))
    row_order = [(t, k) for t in tissue_order for k in ("Stability", "Random")]
    heat = heat.reindex([r for r in row_order if r in heat.index])
    method_order = (
        jaccard_plot_df.groupby("method_name")["jaccard_index"]
        .median()
        .sort_values(ascending=False)
        .index
    )
    heat = heat.reindex(method_order, axis=1)

    fig, ax = plt.subplots(figsize=(1.1 * heat.shape[1] + 2, 0.4 * heat.shape[0] + 1))
    sns.heatmap(
        heat,
        annot=True,
        fmt=".2f",
        cmap="viridis_r",
        annot_kws={"fontsize": 14},
        vmin=0,
        vmax=1,
        square=False,
        ax=ax,
    )
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=14)
    cbar.set_label("Median Pairwise Jaccard Index", size=14)

    ax.set_yticklabels(
        [f"{tissue_rename_map.get(t, t)}-{k}" for (t, k) in heat.index],
        rotation=0, fontsize=14,
    )
    ax.set_xticklabels(
        [method_rename_map.get(m, m) for m in heat.columns],
        rotation=45, ha="right", fontsize=14,
    )
    ax.set_ylabel("")
    ax.set_xlabel("")
    ax.set_title("Stability", fontsize=18)
    plt.tight_layout()
    return fig, ax


def save(fig, name, set_tag, tag):
    plot_dir = PROJECT_DIR / "new_plots" / f"{set_tag}_stability{tag}"
    pdf_dir = PROJECT_DIR / "plots_pdf" / f"{set_tag}_stability{tag}"
    plot_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_dir / f"{name}.png", bbox_inches="tight", dpi=300)
    fig.savefig(pdf_dir / f"{name}.pdf", bbox_inches="tight", format="pdf")
    print(f"wrote {plot_dir / name}.png (+ pdf)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--monica", choices=sorted(MONICA_VARIANTS), default="cells100")
    parser.add_argument("--tag", default="hg38_distinct_gt",
                        help="Set name: reads jaccard_<tag>_all_methods.parquet")
    args = parser.parse_args()
    shown, tag = MONICA_VARIANTS[args.monica]

    df = pd.read_parquet(PROJECT_DIR / "new_testing_results" / f"jaccard_{args.tag}_all_methods.parquet")
    if shown not in set(df["method_name"]):
        raise ValueError(f"--monica {args.monica}: no {shown} rows; methods: {sorted(df['method_name'].unique())}")
    # Show the chosen TETHER result as MONICA and leave out the other TETHER rows
    df = df[~df["method_name"].isin(TETHER_METHODS - {shown})].copy()
    df["method_name"] = df["method_name"].replace({shown: "MONICA"})

    n_methods = df["method_name"].nunique()
    per_tissue = df.groupby("tissue_name")["method_name"].nunique()
    common = per_tissue[per_tissue == n_methods].index
    dropped = sorted(set(per_tissue.index) - set(common))
    print(f"Plotting {len(common)} slices finished by all {n_methods} methods; left out: {dropped}")

    plot_df = df[df["tissue_name"].isin(common)].copy()
    # Rows of the heatmap: slices from most to least stable for MONICA
    order = (
        plot_df[plot_df["method_name"] == "MONICA"]
        .groupby("tissue_name")["jaccard_index"].median()
        .sort_values(ascending=False).index
    )
    plot_df["tissue_name"] = pd.Categorical(plot_df["tissue_name"], categories=list(order), ordered=True)
    plot_df = plot_df.sort_values(["tissue_name", "method_name"])
    plot_df["tissue_name"] = plot_df["tissue_name"].astype(str)

    fig, _ = plot_method_stability_boxplot(plot_df, method_rename_map, method_color_dict)
    save(fig, "stability_method_boxplot", args.tag, tag)
    fig, _ = plot_method_stability_heatmap(plot_df, method_rename_map)
    save(fig, "stability_method_heatmap", args.tag, tag)


if __name__ == "__main__":
    main()
