"""Motif baselines for the TF-DNA model: HOMER known motifs and a CIS-BP sliding-window scan.

Two evaluations, each scored per (TF, 256-bp window):

  test_set  The TF-DNA model test set (chr20-22 for hg38). The windows are the one-hot
            sequences in the TF-DNA cache (peak_onehot_array.pt), so the baselines scan
            the same DNA that the model saw. The model scores come from
            plot_tf_dna_binding_evaluation.py / celltype_model_evaluation.ipynb
            (<species>_tf_dna_predictions.csv).
  cutrun    The CUT&RUN peak windows and their GC-matched HOMER background windows of the
            CUT&RUN notebook (binding_predictions.parquet). The sliding-window score is
            already in that table (motif_scores); this adds the HOMER score.

Scores
  sliding_window_score  Max log-odds of the TF's CIS-BP PWM over all positions on both
                        strands (log2 of PWM probability over 0.25, pseudocount 0.01).
                        Same rule and motif choice (direct motifs only,
                        utils.load_cisbp_motifs) as motif_scores in the CUT&RUN notebook.
  homer_score           homer2 find -mscore with HOMER's vertebrate known motifs
                        (data/knownTFs/vertebrates/known.motifs): the best log-odds score
                        of the motif in the window (both strands) minus the motif's HOMER
                        detection threshold, so a value above 0 is a HOMER motif hit. A TF
                        with more than one HOMER motif gets the maximum over its motifs.

TFs without a motif have NaN scores. HOMER motif names are matched to TF names after
upper-casing and removing "-", ".", "_" and spaces, with the curated aliases below. Composite
motifs (A:B, fusions) and family motifs (GATA, RUNX, ETS, ...) are not used. The mapping is
written to <out>/..._homer_motif_map.tsv.

Usage (compute node; HOMER comes from the LINGER conda env):
  python tf_dna_motif_baselines.py test_set --species hg38 --n_jobs 32
  python tf_dna_motif_baselines.py cutrun --cutrun_dir TETHER/new_testing_results/tf_dna_cutrun_hg38_hg38_3930720_epoch_18
"""
import argparse
import io
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_DIR = Path("/gpfs/Labs/Uzun/SCRIPTS/PROJECTS/2024.SINGLE_CELL_GRN_INFERENCE.MOELLER/TETHER")
sys.path.insert(0, str(PROJECT_DIR))
import utils  # noqa: E402

DATA_DIR = PROJECT_DIR.parent / "data"
RESULT_DIR = PROJECT_DIR / "new_testing_results"
TF_DNA_CACHE_DIRS = {
    "hg38": PROJECT_DIR / "cached_data" / "hg38" / "tf_dna_cache_site_merged_overlap_filtered",
    "mm10": PROJECT_DIR / "cached_data" / "mm10" / "tf_dna_cache_site_merged_overlap_filtered",
}
HOMER_DIR = Path.home() / ".conda" / "envs" / "LINGER" / "share" / "homer"
HOMER2 = HOMER_DIR / "bin" / "homer2"
HOMER_KNOWN_MOTIFS = HOMER_DIR / "data" / "knownTFs" / "vertebrates" / "known.motifs"

PWM_PSEUDOCOUNT = 0.01
SEQUENCE_CHUNK = 20_000

# HOMER motif name (text before "(") -> gene symbols. Only names that name one gene, or a
# clear gene pair, are listed. Names not listed are matched to the TF list as they are.
HOMER_ALIASES = {
    "AMYB": ["MYBL1"], "BMYB": ["MYBL2"],
    "AP-2alpha": ["TFAP2A"], "AP-2gamma": ["TFAP2C"], "Ap4": ["TFAP4"],
    "AR-halfsite": ["AR"], "ARE": ["AR"], "PR": ["PGR"], "GRE": ["NR3C1"], "MRE": ["NR3C2"],
    "ERE": ["ESR1"], "ERb": ["ESR2"], "Erra": ["ESRRA"], "ERRg": ["ESRRG"],
    "FXR": ["NR1H4"], "SF1": ["NR5A1"], "Nur77": ["NR4A1"], "TR4": ["NR2C2"],
    "COUP-TFII": ["NR2F2"], "EAR2": ["NR2F6"], "Reverb": ["NR1D1"],
    "RORg": ["RORC"], "RORgt": ["RORC"], "RXR": ["RXRA"],
    "BMAL1": ["ARNTL", "BMAL1"], "NPAS": ["NPAS2"], "HIF-1b": ["ARNT"], "HIF2a": ["EPAS1"],
    "c-Myc": ["MYC"], "n-Myc": ["MYCN"], "MyoD": ["MYOD1"], "SCL": ["TAL1"],
    "E2A": ["TCF3"], "HEB": ["TCF12"], "Twist": ["TWIST1"],
    "Srebp1a": ["SREBF1"], "Srebp2": ["SREBF2"],
    "BORIS": ["CTCFL"], "REST-NRSF": ["REST"], "ZNF143|STAF": ["ZNF143"], "LRF": ["ZBTB7A"],
    "Zac1": ["PLAGL1"], "Zfp281": ["ZNF281"], "Ronin": ["THAP11"], "Slug": ["SNAI2"],
    "Snail1": ["SNAI1"],
    "Bapx1": ["NKX3-2"], "Brachyury": ["TBXT", "T"], "Tbet": ["TBX21"],
    "Brn1": ["POU3F3"], "Brn2": ["POU3F2"], "Oct2": ["POU2F2"], "Oct4": ["POU5F1"],
    "Oct6": ["POU3F1"], "Oct11": ["POU2F3"], "Pit1": ["POU1F1"],
    "HNF6": ["ONECUT1"], "Hnf6b": ["ONECUT2"], "Hnf1": ["HNF1A"], "Tcfcp2l1": ["TFCP2L1"],
    "CArG": ["SRF"], "CEBP": ["CEBPB"], "Chop": ["DDIT3"],
    "Jun-AP1": ["JUN"], "c-Jun-CRE": ["JUN"], "Fra1": ["FOSL1"], "Fra2": ["FOSL2"],
    "Nrf2": ["NFE2L2"], "EKLF": ["KLF1"], "HRE": ["HSF1"], "PU.1": ["SPI1"],
    "NFAT": ["NFATC1"], "NFkB-p65": ["RELA"], "NFkB-p50,p52": ["NFKB1"], "NFkB2-p52": ["NFKB2"],
    "STAT5": ["STAT5A", "STAT5B"], "Rbpj1": ["RBPJ"], "TCFL2": ["TCF7L2"],
    # HOMER's Tcf3(HMG) is the HMG-box TCF7L1, not the bHLH TCF3 (E2A)
    "Tcf3": ["TCF7L1"],
    "p53": ["TP53"], "p63": ["TP63"], "p73": ["TP73"],
}


def normalize_name(name):
    return re.sub(r"[-._ ]", "", str(name).upper())


# ======================================================================
# HOMER
# ======================================================================

def read_homer_motifs(path=HOMER_KNOWN_MOTIFS):
    """Each motif in a HOMER motif file: name, detection threshold and its text block."""
    motifs, block = [], None
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            fields = line[1:].split("\t")
            block = {"name": fields[1], "threshold": float(fields[2]), "lines": [line]}
            motifs.append(block)
        elif block is not None and line.strip():
            block["lines"].append(line)
    return motifs


def homer_motifs_for_tfs(tf_names, motif_path=HOMER_KNOWN_MOTIFS):
    """{TF name: [HOMER motifs]} for the TFs in tf_names (see the module docstring)."""
    tf_by_norm = {normalize_name(tf): tf for tf in tf_names}
    by_tf = {}
    for motif in read_homer_motifs(motif_path):
        base = motif["name"].split("/")[0].split("(")[0].strip()
        if ":" in base or "fusion" in base.lower():
            continue
        for symbol in HOMER_ALIASES.get(base, [base]):
            tf = tf_by_norm.get(normalize_name(symbol))
            if tf is not None:
                by_tf.setdefault(tf, []).append(motif)
    return by_tf


def homer_motif_map_table(by_tf):
    return pd.DataFrame([
        {"tf_name": tf, "homer_motif": motif["name"], "homer_threshold": motif["threshold"]}
        for tf, motifs in sorted(by_tf.items()) for motif in motifs
    ])


def run_homer_mscore(sequences, motifs, work_dir, tag):
    """
    homer2 find -mscore for one TF. sequences: array of str. Returns, per sequence, the
    maximum over the motifs of (best motif score - the motif's detection threshold).
    """
    # homer2 writes temporary .seq/.group files in its working directory with names that two
    # processes started at the same moment can share, so each call runs in its own directory.
    run_dir = work_dir / tag
    run_dir.mkdir()
    fasta = run_dir / f"{tag}.fa"
    motif_file = run_dir / f"{tag}.motif"
    with open(fasta, "w") as handle:
        for i, sequence in enumerate(sequences):
            handle.write(f">{i}\n{sequence}\n")
    motif_file.write_text("\n".join(line for motif in motifs for line in motif["lines"]) + "\n")

    result = subprocess.run(
        [str(HOMER2), "find", "-i", str(fasta), "-m", str(motif_file), "-mscore"],
        capture_output=True, text=True, check=True, cwd=run_dir,
    )
    shutil.rmtree(run_dir)

    scores = pd.read_csv(
        io.StringIO(result.stdout), sep="\t", header=None,
        names=["seq", "offset", "consensus", "motif", "strand", "score"],
        dtype={"seq": np.int64},
    )
    if scores.empty:
        raise RuntimeError(f"homer2 returned no scores for {tag}: {result.stderr[-500:]}")
    thresholds = {motif["name"]: motif["threshold"] for motif in motifs}
    scores["above_threshold"] = scores["score"] - scores["motif"].map(thresholds)
    best = scores.groupby("seq")["above_threshold"].max()
    out = np.full(len(sequences), np.nan)
    out[best.index.to_numpy()] = best.to_numpy()
    if np.isnan(out).any():
        raise RuntimeError(f"homer2 skipped {int(np.isnan(out).sum())} sequences of {tag}")
    return out


def homer_scores_by_tf(sequences_by_tf, homer_by_tf, n_jobs):
    """{TF: score array} for every TF in sequences_by_tf that has a HOMER motif."""
    tfs = [tf for tf in sequences_by_tf if tf in homer_by_tf]
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        work_dir = Path(tmp)
        with ThreadPoolExecutor(max_workers=n_jobs) as pool:
            futures = {
                tf: pool.submit(run_homer_mscore, sequences_by_tf[tf], homer_by_tf[tf], work_dir, f"tf_{i}")
                for i, tf in enumerate(tfs)
            }
            results = {}
            for done, (tf, future) in enumerate(futures.items(), start=1):
                results[tf] = future.result()
                if done % 25 == 0 or done == len(futures):
                    logging.info(f"HOMER: {done}/{len(futures)} TFs scored")
    return results


# ======================================================================
# CIS-BP sliding window
# ======================================================================

def pwm_log_odds(pwm):
    pwm = (pwm + PWM_PSEUDOCOUNT) / (1 + 4 * PWM_PSEUDOCOUNT)
    return np.log2(pwm / 0.25).astype(np.float32)  # [motif length, 4]


def max_log_odds(onehot, log_odds):
    """
    Max log-odds over all positions on both strands. onehot: [n, length, 4] (A, C, G, T),
    an all-zero row (N) adds 0. Same score as the max log-odds scan of the CUT&RUN notebook.
    """
    motif_len = len(log_odds)
    out = np.empty(len(onehot), dtype=np.float32)
    for start in range(0, len(onehot), SEQUENCE_CHUNK):
        chunk = onehot[start:start + SEQUENCE_CHUNK].astype(np.float32)
        best = None
        # Reverse complement: reverse the positions and the A,C,G,T channel order
        for strand in (chunk, chunk[:, ::-1, ::-1]):
            n_positions = strand.shape[1] - motif_len + 1
            scores = np.zeros((len(strand), n_positions), dtype=np.float32)
            for m in range(motif_len):
                scores += strand[:, m:m + n_positions, :] @ log_odds[m]
            strand_best = scores.max(axis=1)
            best = strand_best if best is None else np.maximum(best, strand_best)
        out[start:start + len(chunk)] = best
    return out


def onehot_from_strings(sequences):
    lookup = np.full(256, 4, dtype=np.int64)
    for i, base in enumerate("ACGT"):
        lookup[ord(base)] = i
    codes = lookup[np.frombuffer("".join(sequences).encode(), dtype=np.uint8)].reshape(len(sequences), -1)
    eye = np.vstack([np.eye(4, dtype=np.uint8), np.zeros((1, 4), dtype=np.uint8)])
    return eye[codes]


def strings_from_onehot(onehot):
    letters = np.frombuffer(b"ACGTN", dtype="S1")
    codes = np.where(onehot.any(axis=2), onehot.argmax(axis=2), 4)
    return letters[codes].view(f"S{onehot.shape[1]}").ravel().astype(str)


# ======================================================================
# Metrics
# ======================================================================

def per_tf_metrics(df, score_columns, min_edges_per_class=5, neg_per_pos=10, seed=42):
    """
    Per-TF AUROC (all test edges) and AUPRC (1:neg_per_pos bound:unbound sample), as
    tf_dna_per_tf_metrics in celltype_model_evaluation.ipynb. Every score column of a TF
    uses the same sample; a column is NaN for a TF without that score.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for tf, tf_df in df.groupby("TF", sort=True):
        labels = tf_df["Label"].to_numpy().astype(int)
        n_pos = int(labels.sum())
        n_neg = len(labels) - n_pos
        if min(n_pos, n_neg) < min_edges_per_class:
            continue
        row = {"TF": tf, "n_pos": n_pos, "n_neg": n_neg}

        n_pos_sampled = min(n_pos, n_neg // neg_per_pos)
        sample = None
        if n_pos_sampled >= min_edges_per_class:
            sample = np.concatenate([
                rng.choice(np.flatnonzero(labels == 1), size=n_pos_sampled, replace=False),
                rng.choice(np.flatnonzero(labels == 0), size=neg_per_pos * n_pos_sampled, replace=False),
            ])
        row["n_pos_auprc"] = n_pos_sampled if sample is not None else 0

        for column in score_columns:
            scores = tf_df[column].to_numpy()
            has_score = not np.isnan(scores).any()
            row[f"{column}_auroc"] = roc_auc_score(labels, scores) if has_score else np.nan
            row[f"{column}_auprc"] = (
                average_precision_score(labels[sample], scores[sample])
                if has_score and sample is not None else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


# ======================================================================
# Test set
# ======================================================================

def load_test_edges(cache_dir):
    """One row per test edge: TF, DNA (peak ID), Label and the cache peak index."""
    test_idx = torch.load(cache_dir / "test_idx.pt", weights_only=True)
    tf_idx = torch.load(cache_dir / "edge_tf_idx.pt", weights_only=True)[test_idx].numpy()
    peak_idx = torch.load(cache_dir / "edge_peak_idx.pt", weights_only=True)[test_idx].numpy()
    labels = torch.load(cache_dir / "edge_labels.pt", weights_only=True)[test_idx].numpy()

    tf_names = pd.read_csv(cache_dir / "tf_name_to_idx.csv").set_index("tf_idx")["tf_name"]
    peak_ids = pd.read_csv(cache_dir / "peak_id_to_idx.csv", engine="pyarrow")
    peak_ids = pd.Series(peak_ids["peak_id"].to_numpy(), index=peak_ids["peak_idx"].to_numpy())
    peak_ids = peak_ids.loc[np.unique(peak_idx)]

    return pd.DataFrame({
        "TF": tf_names.loc[tf_idx].to_numpy(),
        "DNA": peak_ids.loc[peak_idx].to_numpy(),
        "Label": labels.astype(float),
        "peak_idx": peak_idx.astype(np.int64),
    })


def run_test_set(args):
    cache_dir = TF_DNA_CACHE_DIRS[args.species]
    eval_dir = RESULT_DIR / "tf_dna_prediction_eval_data"
    prefix = eval_dir / f"{args.species}_tf_dna"

    edges = load_test_edges(cache_dir)
    logging.info(f"{len(edges):,} test edges, {edges['TF'].nunique()} TFs, {edges['peak_idx'].nunique():,} windows")

    # Model scores of the same edges
    predictions = pd.read_csv(f"{prefix}_predictions.csv", engine="pyarrow")
    for name, frame in (("test edges", edges), ("predictions", predictions)):
        if frame.duplicated(["TF", "DNA"]).any():
            raise ValueError(f"(TF, DNA) is not unique in the {name}")
    edges = edges.merge(predictions, on=["TF", "DNA"], how="left", suffixes=("", "_pred"), validate="one_to_one")
    if edges["Score"].isna().any() or not (edges["Label"] == edges["Label_pred"]).all():
        raise ValueError("The model predictions do not match the test edges of the cache")
    edges = edges.drop(columns="Label_pred")

    # One-hot windows of the test edges, read once in index order from the memory-mapped cache
    peak_tensor = torch.load(cache_dir / "peak_onehot_array.pt", mmap=True, weights_only=True)
    unique_peaks = np.unique(edges["peak_idx"].to_numpy())
    logging.info(f"Reading {len(unique_peaks):,} windows from {cache_dir / 'peak_onehot_array.pt'}")
    onehot = peak_tensor[torch.from_numpy(unique_peaks)].numpy()
    del peak_tensor
    row_of_peak = pd.Series(np.arange(len(unique_peaks)), index=unique_peaks)

    tf_names = sorted(edges["TF"].unique())
    rows_by_tf = {tf: np.flatnonzero(edges["TF"].to_numpy() == tf) for tf in tf_names}
    onehot_rows_by_tf = {
        tf: row_of_peak.loc[edges["peak_idx"].to_numpy()[rows]].to_numpy() for tf, rows in rows_by_tf.items()
    }

    # CIS-BP sliding window
    cisbp = utils.load_cisbp_motifs(DATA_DIR / "databases" / "motif_information" / args.species,
                                    tf_names, include_inferred=False)
    edges["sliding_window_score"] = np.nan
    sliding_column = edges.columns.get_loc("sliding_window_score")
    cisbp_rows = []
    for i, tf in enumerate(tf_names):
        motif = cisbp.get(tf.upper())
        if motif is None:
            continue
        edges.iloc[rows_by_tf[tf], sliding_column] = max_log_odds(onehot[onehot_rows_by_tf[tf]], pwm_log_odds(motif["pwm"]))
        cisbp_rows.append({"tf_name": tf, "cisbp_motif_id": motif["motif_id"], "motif_length": len(motif["pwm"]),
                           "total_information_content": round(motif["total_ic"], 2)})
        if (i + 1) % 100 == 0:
            logging.info(f"Sliding window: {i + 1}/{len(tf_names)} TFs")
    logging.info(f"Sliding window: {len(cisbp_rows)} of {len(tf_names)} TFs have a direct CIS-BP motif")

    # HOMER
    homer_by_tf = homer_motifs_for_tfs(tf_names)
    logging.info(f"HOMER: {len(homer_by_tf)} of {len(tf_names)} TFs have a HOMER known motif")
    sequences_by_tf = {
        tf: strings_from_onehot(onehot[onehot_rows_by_tf[tf]]) for tf in tf_names if tf in homer_by_tf
    }
    homer_scores = homer_scores_by_tf(sequences_by_tf, homer_by_tf, args.n_jobs)
    edges["homer_score"] = np.nan
    homer_column = edges.columns.get_loc("homer_score")
    for tf, scores in homer_scores.items():
        edges.iloc[rows_by_tf[tf], homer_column] = scores

    # Outputs
    edges.drop(columns="peak_idx").to_parquet(f"{prefix}_motif_baselines.parquet", index=False)
    motif_map = homer_motif_map_table(homer_by_tf).merge(
        pd.DataFrame(cisbp_rows), on="tf_name", how="outer")
    motif_map.to_csv(f"{prefix}_motif_baseline_motifs.tsv", sep="\t", index=False)

    score_columns = ["Score", "sliding_window_score", "homer_score"]
    per_tf = per_tf_metrics(edges, score_columns).rename(columns=lambda c: c.replace("Score_", "model_"))
    per_tf.to_csv(f"{prefix}_motif_baselines_per_tf.tsv", sep="\t", index=False)

    summarize_test_set(edges, per_tf)
    logging.info(f"Wrote {prefix}_motif_baselines{{.parquet,_per_tf.tsv}} and {prefix}_motif_baseline_motifs.tsv")


def summarize_test_set(edges, per_tf):
    print("\nMedian per-TF metrics (AUROC on all test edges, AUPRC on the 1:10 sample):")
    rows = []
    for baseline in ("sliding_window_score", "homer_score"):
        subset = per_tf[per_tf[f"{baseline}_auroc"].notna()]
        rows.append({
            "TFs": f"with {baseline}", "n_TFs": len(subset),
            "model_auroc": subset["model_auroc"].median(), "baseline_auroc": subset[f"{baseline}_auroc"].median(),
            "model_auprc": subset["model_auprc"].median(), "baseline_auprc": subset[f"{baseline}_auprc"].median(),
            "model_better_auroc": (subset["model_auroc"] > subset[f"{baseline}_auroc"]).mean(),
        })
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    print("\nPooled AUROC over the edges of the TFs that have the baseline score:")
    for baseline in ("sliding_window_score", "homer_score"):
        subset = edges[edges[baseline].notna()]
        print(f"  {baseline:<22} n={len(subset):,}  model {roc_auc_score(subset['Label'], subset['Score']):.3f}"
              f"  baseline {roc_auc_score(subset['Label'], subset[baseline]):.3f}"
              "  (baseline scores of different motifs are not on one scale)")
    homer = edges[edges["homer_score"].notna()]
    print(f"\nHOMER hit rate (score > 0): bound {np.mean(homer.loc[homer['Label'] == 1, 'homer_score'] > 0):.3f}, "
          f"unbound {np.mean(homer.loc[homer['Label'] == 0, 'homer_score'] > 0):.3f}")


# ======================================================================
# CUT&RUN
# ======================================================================

def run_cutrun(args):
    cutrun_dir = args.cutrun_dir
    predictions = pd.read_parquet(cutrun_dir / "binding_predictions.parquet")
    # The notebook reads homer_scores.parquet (HOMER cell) before it writes metric_summary.tsv.
    # On a first run, write the HOMER scores only; run this mode again after the notebook for the summary.
    metric_summary_path = cutrun_dir / "metric_summary.tsv"
    metric_summary = pd.read_csv(metric_summary_path, sep="\t") if metric_summary_path.is_file() else None
    logging.info(f"{len(predictions):,} CUT&RUN and background windows, {predictions['dataset'].nunique()} datasets")

    tf_names = sorted(predictions["tf_name"].unique())
    homer_by_tf = homer_motifs_for_tfs(tf_names)
    missing = sorted(set(tf_names) - set(homer_by_tf))
    logging.info(f"HOMER motifs for {len(homer_by_tf)} of {len(tf_names)} TFs; none for {missing}")

    # Each TF scores the unique sequences of its datasets (controls use the TF they are scored as)
    unique_by_tf = {
        tf: predictions.loc[predictions["tf_name"] == tf, "sequence"].drop_duplicates().to_numpy()
        for tf in homer_by_tf
    }
    scores_by_tf = homer_scores_by_tf(unique_by_tf, homer_by_tf, args.n_jobs)
    score_table = pd.concat(
        [pd.DataFrame({"tf_name": tf, "sequence": unique_by_tf[tf], "homer_score": scores})
         for tf, scores in scores_by_tf.items()],
        ignore_index=True,
    )
    scored = predictions[["row_id", "dataset", "tf_name", "label", "sequence"]].merge(
        score_table, on=["tf_name", "sequence"], how="left", validate="many_to_one",
    )
    assert np.array_equal(scored["row_id"], predictions["row_id"])

    # The sliding-window score of the notebook, checked against this script's scan
    check = predictions.sample(n=min(500, len(predictions)), random_state=0)
    cisbp = utils.load_cisbp_motifs(DATA_DIR / "databases" / "motif_information" / args.species,
                                    tf_names, include_inferred=False)
    for tf, group in check.groupby("tf_name"):
        recomputed = max_log_odds(onehot_from_strings(group["sequence"].tolist()),
                                  pwm_log_odds(cisbp[tf.upper()]["pwm"]))
        np.testing.assert_allclose(recomputed, group["motif_scores"].to_numpy(), atol=1e-3)
    logging.info("Sliding-window scan matches the notebook's motif_scores")

    scored = scored.merge(
        predictions[["row_id", "model_binding_score", "motif_scores"]], on="row_id", validate="one_to_one",
    ).rename(columns={"motif_scores": "sliding_window_score"})
    scored.drop(columns="sequence").to_parquet(cutrun_dir / "homer_scores.parquet", index=False)
    homer_motif_map_table(homer_by_tf).to_csv(cutrun_dir / "homer_motif_map.tsv", sep="\t", index=False)
    if metric_summary is None:
        logging.info(f"No metric_summary.tsv in {cutrun_dir}: wrote homer_scores.parquet and homer_motif_map.tsv only. "
                     "Run the notebook, then run this mode again for metric_summary_with_homer.tsv")
        return

    rows = []
    for dataset, group in scored.groupby("dataset", sort=False):
        labels = group["label"].to_numpy()
        row = {"dataset": dataset}
        if group["homer_score"].notna().all():
            homer = group["homer_score"].to_numpy()
            row.update({
                "homer_auroc": roc_auc_score(labels, homer),
                "homer_precision": average_precision_score(labels, homer),
                "homer_hit_rate_peaks": float(np.mean(homer[labels == 1] > 0)),
                "homer_hit_rate_background": float(np.mean(homer[labels == 0] > 0)),
            })
        rows.append(row)
    homer_summary = pd.DataFrame(rows)
    # The notebook can already hold HOMER columns from homer_scores.parquet: this script's values replace them
    overlap = [c for c in homer_summary.columns if c != "dataset" and c in metric_summary.columns]
    summary = metric_summary.drop(columns=overlap).merge(homer_summary, on="dataset", how="left",
                                                         validate="one_to_one")
    summary["homer_motifs"] = summary["tf_name"].map(
        lambda tf: "; ".join(m["name"] for m in homer_by_tf.get(tf, [])))
    summary["model_minus_homer_auroc"] = summary["model_auroc"] - summary["homer_auroc"]
    summary.to_csv(cutrun_dir / "metric_summary_with_homer.tsv", sep="\t", index=False)

    pd.set_option("display.width", 200)
    print(summary[["dataset", "tf_name", "positive_windows", "model_auroc", "motif_auroc", "homer_auroc",
                   "homer_hit_rate_peaks", "homer_hit_rate_background"]].round(3).to_string(index=False))
    logging.info(f"Wrote homer_scores.parquet, metric_summary_with_homer.tsv and homer_motif_map.tsv in {cutrun_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("evaluation", choices=["test_set", "cutrun"])
    parser.add_argument("--species", default="hg38", choices=sorted(TF_DNA_CACHE_DIRS))
    parser.add_argument("--cutrun_dir", type=Path,
                        default=RESULT_DIR / "tf_dna_cutrun_hg38_hg38_3930720_epoch_18",
                        help="CUT&RUN notebook result folder (binding_predictions.parquet, metric_summary.tsv)")
    parser.add_argument("--n_jobs", type=int, default=len(os.sched_getaffinity(0)),
                        help="Parallel homer2 processes")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    if not HOMER2.is_file():
        raise FileNotFoundError(f"homer2 not found at {HOMER2}")
    {"test_set": run_test_set, "cutrun": run_cutrun}[args.evaluation](args)


if __name__ == "__main__":
    main()
