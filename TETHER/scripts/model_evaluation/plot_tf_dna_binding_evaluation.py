"""TF-DNA binding model performance on its test set: ROC, PRC and per-TF AUROC/AUPRC plots.

Standalone version of the "Evaluate TF-DNA Model Performance" section of
celltype_model_evaluation.ipynb (cells 5, 7 and 9), for one species per run.

Predictions are cached in new_testing_results/tf_dna_prediction_eval_data/<species>_tf_dna_*
(same files as the notebook). Without a cache, or with --force_predict, the TF-DNA model scores
the test set again; that needs a GPU.

Plots: new_plots/tf_dna_binding_evaluation/{roc,prc,per_tf_auroc_auprc}_<species>_tf_dna_vs_test_set.png,
each with a PDF copy at the same path under plots_pdf.

Example (on a compute node):
    python TETHER/scripts/model_evaluation/plot_tf_dna_binding_evaluation.py --species mm10
"""
import argparse
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_DIR = Path("/gpfs/Labs/Uzun/SCRIPTS/PROJECTS/2024.SINGLE_CELL_GRN_INFERENCE.MOELLER/TETHER")
sys.path.append(str(PROJECT_DIR))

PLOT_ROOT = PROJECT_DIR / "new_plots"
PDF_PLOT_ROOT = PROJECT_DIR / "plots_pdf"
mpl.rcParams["pdf.fonttype"] = 42

# TF-DNA models in celltype_model_evaluation.ipynb, cell 0
TF_DNA_MODEL_PATHS = {
    "mm10": PROJECT_DIR / "checkpoints" / "tf_dna_mm10_3928135" / "epoch_19.ckpt",
    "hg38": PROJECT_DIR / "checkpoints" / "tf_dna_hg38_3930720" / "epoch_18.ckpt",
}

MODEL_COLOR = "#4195df"
METRIC_NAME_MAP = {"auroc": "AUROC", "auprc": "AUPRC"}


def save_figure(fig, path):
    """Save the PNG and a PDF copy (new_plots/<x>.png -> plots_pdf/<x>.pdf)."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.15)

    if path.is_relative_to(PLOT_ROOT):
        pdf_path = (PDF_PLOT_ROOT / path.relative_to(PLOT_ROOT)).with_suffix(".pdf")
    else:
        pdf_path = path.with_suffix(".pdf")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.15)

    plt.close(fig)
    logging.info(f"Saved {path} and {pdf_path}")


def roc_plot(scores, labels):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_aspect("equal")
    rng = np.random.default_rng(42)

    fpr, tpr, _ = roc_curve(labels, scores)
    ax.plot(fpr, tpr, lw=3, color=MODEL_COLOR, label=f"AUC-Model = {roc_auc_score(labels, scores):.3f}")

    # One shuffled-score baseline
    rand_scores = rng.permutation(scores)
    rand_fpr, rand_tpr, _ = roc_curve(labels, rand_scores)
    ax.plot(rand_fpr, rand_tpr, color="black", linestyle="--", lw=2, alpha=0.6, zorder=1,
            label=f"AUC-Random = {roc_auc_score(labels, rand_scores):.3f}")

    ax.set_title("ROC", fontsize=30)
    ax.set_xlabel("False Positive Rate", fontsize=20)
    ax.set_ylabel("True Positive Rate", fontsize=20)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.tick_params(axis="both", labelsize=16)
    ax.legend(loc="center", bbox_to_anchor=(0.5, -0.30), frameon=False, fontsize=20)
    fig.subplots_adjust(left=0.10, right=0.72, bottom=0.10, top=0.90)
    return fig


def prc_plot(scores, labels):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_aspect("equal")
    rng = np.random.default_rng(42)

    precision, recall, _ = precision_recall_curve(labels, scores)
    ax.plot(recall, precision, lw=3, color=MODEL_COLOR,
            label=f"AUC-Model = {average_precision_score(labels, scores):.3f}")

    rand_scores = rng.permutation(scores)
    rand_precision, rand_recall, _ = precision_recall_curve(labels, rand_scores)
    ax.plot(rand_recall, rand_precision, color="black", linestyle="--", lw=2, alpha=0.6, zorder=1,
            label=f"AUC-Random = {average_precision_score(labels, rand_scores):.3f}")

    ax.set_title("PRC", fontsize=30)
    ax.set_xlabel("Recall", fontsize=20)
    ax.set_ylabel("Precision", fontsize=20)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.tick_params(axis="both", labelsize=16)
    ax.legend(loc="center", bbox_to_anchor=(0.5, -0.35), frameon=False, fontsize=20)
    fig.subplots_adjust(left=0.10, right=0.72, bottom=0.25, top=0.90)
    return fig


def per_tf_metrics(prediction_df, min_edges_per_class=5, neg_per_pos=10, seed=42):
    """Per-TF AUROC and AUPRC. A TF needs at least min_edges_per_class bound and unbound
    edges. The random baselines shuffle the scores inside each TF.

    AUROC uses all of the TF's test edges. AUPRC depends on the class ratio, so it uses a
    1:neg_per_pos bound:unbound sample of the TF's edges, as the PRC plot does. The per-TF
    test set is about 1:1, so the sample keeps n_neg // neg_per_pos bound edges. AUPRC is NaN
    when fewer than min_edges_per_class bound edges remain."""
    rng = np.random.default_rng(seed)
    rows = []
    for tf, tf_df in prediction_df.groupby("TF"):
        labels = tf_df["Label"].to_numpy().astype(int)
        scores = tf_df["Score"].to_numpy()
        n_pos = int(labels.sum())
        n_neg = len(labels) - n_pos
        if min(n_pos, n_neg) < min_edges_per_class:
            continue
        row = {
            "TF": tf,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "auroc": roc_auc_score(labels, scores),
            "random_auroc": roc_auc_score(labels, rng.permutation(scores)),
            "n_pos_auprc": 0,
            "n_neg_auprc": 0,
            "auprc": np.nan,
            "random_auprc": np.nan,
        }

        n_pos_sampled = min(n_pos, n_neg // neg_per_pos)
        if n_pos_sampled >= min_edges_per_class:
            sample = np.concatenate([
                rng.choice(np.flatnonzero(labels == 1), size=n_pos_sampled, replace=False),
                rng.choice(np.flatnonzero(labels == 0), size=neg_per_pos * n_pos_sampled, replace=False),
            ])
            sample_labels, sample_scores = labels[sample], scores[sample]
            row.update({
                "n_pos_auprc": n_pos_sampled,
                "n_neg_auprc": neg_per_pos * n_pos_sampled,
                "auprc": average_precision_score(sample_labels, sample_scores),
                "random_auprc": average_precision_score(sample_labels, rng.permutation(sample_scores)),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def per_tf_boxplot(per_tf_df):
    fig, axes = plt.subplots(1, 2, figsize=(6, 5), sharey=True)
    for ax, metric in zip(axes, ["auroc", "auprc"]):
        # AUPRC is NaN for TFs with too few bound edges after the 1:10 sampling
        values = per_tf_df[metric].dropna()
        # Same box style as the TF-TG method boxplots (compare_grn_methods.py): no outliers,
        # no box edge, dashed whiskers, thin median line
        ax.boxplot(
            values,
            widths=0.6,
            patch_artist=True,
            showfliers=False,
            boxprops={"facecolor": MODEL_COLOR, "linewidth": 0},
            medianprops={"color": "black", "linewidth": 1},
            whiskerprops={"color": "black", "linewidth": 1, "linestyle": (5, (10, 3))},
            capprops={"color": "black", "linewidth": 1},
            label=f"{METRIC_NAME_MAP[metric]} = {values.median():.3f}",
        )
        # Median of the per-TF shuffled baselines
        rand_median = per_tf_df[f"random_{metric}"].median()
        ax.axhline(rand_median, color="grey", linestyle="--", lw=2, zorder=4,
                   label=f"Random = {rand_median:.3f}")
        ax.set_title(METRIC_NAME_MAP[metric], fontsize=24)
        ax.set_xticks([])
        ax.set_ylim(0, 1)
        ax.tick_params(axis="both", labelsize=16)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=14)

    axes[0].set_ylabel("Per-TF score", fontsize=18)
    fig.subplots_adjust(left=0.15, right=0.95, bottom=0.15, top=0.90, wspace=0.15)
    return fig


def load_or_predict(species, eval_dir, force_predict):
    prediction_path = eval_dir / f"{species}_tf_dna_predictions.csv"
    score_path = eval_dir / f"{species}_tf_dna_scores.npy"
    label_path = eval_dir / f"{species}_tf_dna_labels.npy"

    if all(p.exists() for p in (prediction_path, score_path, label_path)) and not force_predict:
        logging.info(f"Loading cached TF-DNA predictions from {eval_dir}")
        return pd.read_csv(prediction_path), np.load(score_path), np.load(label_path)

    import torch
    import utils
    if not torch.cuda.is_available():
        raise RuntimeError("No cached predictions and no GPU: run this on a GPU node.")

    cache_dir = PROJECT_DIR / "cached_data" / species / "tf_dna_cache_site_merged_overlap_filtered"
    model_path = TF_DNA_MODEL_PATHS[species]
    logging.info(f"Scoring the test set of {cache_dir} with {model_path}")
    prediction_df, scores, labels = utils.generate_tf_dna_binding_predictions(
        tf_dna_input_cache_dir=cache_dir,
        tf_dna_model_path=model_path,
    )
    eval_dir.mkdir(parents=True, exist_ok=True)
    np.save(score_path, scores)
    np.save(label_path, labels)
    prediction_df.to_csv(prediction_path, index=False)
    return prediction_df, scores, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--species", required=True, choices=sorted(TF_DNA_MODEL_PATHS))
    parser.add_argument("--force_predict", action="store_true",
                        help="Score the test set again even when cached predictions exist")
    parser.add_argument("--score_threshold", type=float, default=0.5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    # PDF font subsetting logs every glyph at INFO
    logging.getLogger("fontTools.subset").setLevel(logging.WARNING)

    eval_dir = PROJECT_DIR / "new_testing_results" / "tf_dna_prediction_eval_data"
    prediction_df, scores, labels = load_or_predict(args.species, eval_dir, args.force_predict)
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected binary labels encoded as 0/1 or False/True.")

    predicted = scores > args.score_threshold
    logging.info(
        f"Accuracy {accuracy_score(labels, predicted):.4f}, precision {precision_score(labels, predicted):.4f}, "
        f"recall {recall_score(labels, predicted):.4f}, F1 {f1_score(labels, predicted):.4f}, "
        f"AUPRC {average_precision_score(labels, scores):.4f}, AUROC {roc_auc_score(labels, scores):.4f}"
    )

    plot_dir = PLOT_ROOT / "tf_dna_binding_evaluation"
    save_figure(roc_plot(scores, labels), plot_dir / f"roc_{args.species}_tf_dna_vs_test_set.png")

    # The PRC uses a 1:10 True:False sample
    rng = np.random.default_rng(42)
    true_indices = np.flatnonzero(labels == 1)
    false_indices = np.flatnonzero(labels == 0)
    n_true = min(true_indices.size, false_indices.size // 10)
    if n_true == 0:
        raise ValueError("Need at least one positive and ten negatives for a 1:10 ratio.")
    sample_indices = np.concatenate([
        rng.choice(true_indices, size=n_true, replace=False),
        rng.choice(false_indices, size=10 * n_true, replace=False),
    ])
    logging.info(f"PRC sample: {n_true:,} True / {true_indices.size:,}, "
                 f"{10 * n_true:,} False / {false_indices.size:,}")
    save_figure(prc_plot(scores[sample_indices], labels[sample_indices].astype(bool)),
                plot_dir / f"prc_{args.species}_tf_dna_vs_test_set.png")

    per_tf_df = per_tf_metrics(prediction_df)
    logging.info(f"Per-TF AUROC for {len(per_tf_df)} of {prediction_df['TF'].nunique()} TFs, "
                 f"median {per_tf_df['auroc'].median():.4f}; per-TF AUPRC (1:10) for "
                 f"{per_tf_df['auprc'].notna().sum()} TFs, median {per_tf_df['auprc'].median():.4f} "
                 f"(random {per_tf_df['random_auprc'].median():.4f})")
    save_figure(per_tf_boxplot(per_tf_df), plot_dir / f"per_tf_auroc_auprc_{args.species}_tf_dna_vs_test_set.png")


if __name__ == "__main__":
    main()
