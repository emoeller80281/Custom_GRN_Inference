"""Cell-type edge-bag model from test_build_celltype_tf_tg_data.ipynb."""
import math
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import pytorch_lightning as pl
import numpy as np
import pandas as pd
from pytorch_lightning.utilities.rank_zero import rank_zero_info
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def within_group_auroc(labels, scores, keys, min_each=10):
    """AUROC over positive-negative pairs that share a group.

    keys: arrays that together define the group, e.g. (sample, cell type, TF).
    Returns (pair-weighted AUROC over all groups with both classes, mean AUROC of the groups
    with at least min_each positives and min_each negatives, number of groups in the mean).
    Ties count one half, as in roc_auc_score.
    """
    frame = pd.DataFrame({f"k{i}": np.asarray(k) for i, k in enumerate(keys)})
    group = frame.groupby(list(frame.columns), sort=False).ngroup().to_numpy()
    if len(group) == 0:
        return float("nan"), float("nan"), 0
    is_pos = np.asarray(labels, dtype=bool)
    # Rank of each score inside its group; ties share the average rank.
    ranks = pd.Series(np.asarray(scores, dtype=np.float64)).groupby(group).rank(method="average")
    n_groups = group.max() + 1
    pos = np.bincount(group, weights=is_pos, minlength=n_groups)
    neg = np.bincount(group, minlength=n_groups) - pos
    rank_pos = np.bincount(group, weights=ranks.to_numpy() * is_pos, minlength=n_groups)
    u = rank_pos - pos * (pos + 1) / 2
    both = (pos > 0) & (neg > 0)
    if not both.any():
        return float("nan"), float("nan"), 0
    pair_weighted = float(u[both].sum() / (pos[both] * neg[both]).sum())
    big = (pos >= min_each) & (neg >= min_each)
    macro = float(np.mean(u[big] / (pos[big] * neg[big]))) if big.any() else float("nan")
    return pair_weighted, macro, int(big.sum())


class PlateauTriggeredCosine:
    """Learning-rate factor per optimizer step for lr_schedule="plateau_cosine".

    1. Linear warmup over warmup_steps.
    2. Constant factor 1.0 until val/loss has not improved by more than min_delta for
       `patience` validations in a row. update() records each validation.
    3. Cosine decay from 1.0 to min_ratio over decay_steps, starting at the step of the
       validation that triggered it. finished() is then true at the end of the decay.

    All state is plain attributes, so LambdaLR.state_dict() saves it in the checkpoint.
    """

    def __init__(self, warmup_steps, decay_steps, min_ratio, patience, min_delta):
        self.warmup_steps = int(warmup_steps)
        self.decay_steps = max(1, int(decay_steps))
        self.min_ratio = float(min_ratio)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best = None
        self.bad_epochs = 0
        self.decay_start = None

    def __call__(self, step):
        if step < self.warmup_steps:
            return (step + 1) / self.warmup_steps
        if self.decay_start is None:
            return 1.0
        progress = min(1.0, (step - self.decay_start) / self.decay_steps)
        return self.min_ratio + (1 - self.min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    def update(self, val_loss, step):
        """Record one validation. Return True if this call starts the decay."""
        if self.decay_start is not None:
            return False
        if math.isfinite(val_loss) and (self.best is None or val_loss < self.best - self.min_delta):
            self.best = val_loss
            self.bad_epochs = 0
            return False
        if step < self.warmup_steps:
            return False  # the LR is still rising; do not count this epoch
        self.bad_epochs += 1
        if self.bad_epochs >= self.patience:
            self.decay_start = int(step)
            return True
        return False

    def finished(self, step):
        return self.decay_start is not None and step >= self.decay_start + self.decay_steps


class CrossAttentionBlock(nn.Module):
    """Refine the per-cell peak context with one more pass over the peak tokens."""

    def __init__(self, d_model, num_heads, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_norm = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )
        self.feed_forward_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, context, peak_tokens, key_padding_mask):
        attended, _ = self.attention(
            query=context.unsqueeze(1), key=peak_tokens, value=peak_tokens,
            key_padding_mask=key_padding_mask, need_weights=False,
        )
        context = self.attention_norm(context + self.dropout(attended.squeeze(1)))
        return self.feed_forward_norm(
            context + self.dropout(self.feed_forward(context))
        )


class SimpleTFTGRegulationModel(nn.Module):
    def __init__(
        self,
        pretrained_tf_peak_model=None,
        d_model=128,
        num_heads=4,
        dropout=0.1,
        num_cross_attn_layers=1,
        tf_expression_mean=0.0,
        tf_expression_std=1.0,
        tg_expression_mean=0.0,
        tg_expression_std=1.0,
        peak_accessibility_mean=0.0,
        peak_accessibility_std=1.0,
    ):
        super().__init__()

        self.tf_peak_model = pretrained_tf_peak_model
        if self.tf_peak_model is not None:
            self.tf_peak_model.requires_grad_(False)
            self.tf_peak_model.eval()

        # Values in the input matrices are already depth-normalized and log1p
        # transformed. These shared statistics are fitted from training edges only.
        # They are reconstructed from Lightning hyperparameters when loading a
        # checkpoint, so non-persistent buffers preserve old-checkpoint compatibility.
        scaler_values = {
            "tf_expression_mean": tf_expression_mean,
            "tf_expression_std": tf_expression_std,
            "tg_expression_mean": tg_expression_mean,
            "tg_expression_std": tg_expression_std,
            "peak_accessibility_mean": peak_accessibility_mean,
            "peak_accessibility_std": peak_accessibility_std,
        }
        for name in (
            "tf_expression_std", "tg_expression_std", "peak_accessibility_std"
        ):
            if float(scaler_values[name]) <= 0:
                raise ValueError(f"{name} must be positive")
        for name, value in scaler_values.items():
            self.register_buffer(name, torch.tensor(float(value)), persistent=False)

        # Binding, accessibility, scaled distance, distance weight.
        self.peak_feature_proj = nn.Sequential(
            nn.Linear(4, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.tf_expr_proj = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.tg_expr_proj = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.tg_query_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.peak_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm = nn.LayerNorm(d_model)

        # Layers after the first. The first keeps the names peak_attention and norm,
        # so one-layer checkpoints load unchanged.
        if num_cross_attn_layers < 1:
            raise ValueError("num_cross_attn_layers must be at least 1")
        self.extra_cross_attention = nn.ModuleList(
            CrossAttentionBlock(d_model, num_heads, dropout)
            for _ in range(num_cross_attn_layers - 1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def train(self, mode=True):
        super().train(mode)
        if self.tf_peak_model is not None:
            self.tf_peak_model.eval()
        return self

    def forward(self, batch, pooling_temperature=1.0):
        if pooling_temperature <= 0:
            raise ValueError("pooling_temperature must be positive")
        if not batch["cell_mask"].any(dim=1).all():
            raise ValueError("Every edge must contain at least one real cell")
        
        accessibility = batch["peak_accessibility"].float()
        distance = batch["peak_distance"].float()
        peak_mask = batch["peak_mask"].bool()
        cell_mask = batch["cell_mask"].bool()

        B, C, P = accessibility.shape

        # Standardize real entries and restore padding to zero. Biological zeros are
        # real measurements and remain part of the train-fitted distribution.
        tf_expression = (
            batch["tf_expression"].float() - self.tf_expression_mean
        ) / self.tf_expression_std
        tg_expression = (
            batch["tg_expression"].float() - self.tg_expression_mean
        ) / self.tg_expression_std
        accessibility = (
            accessibility - self.peak_accessibility_mean
        ) / self.peak_accessibility_std
        tf_expression = tf_expression.masked_fill(~cell_mask, 0)
        tg_expression = tg_expression.masked_fill(~cell_mask, 0)
        accessibility = accessibility.masked_fill(
            ~(cell_mask[:, :, None] & peak_mask[:, None, :]), 0
        )

        if "binding_score" in batch:
            binding = batch["binding_score"]
        else:
            if self.tf_peak_model is None:
                raise ValueError("Supply precomputed binding_score or a TF-DNA model")
            sequences = batch["peak_sequences"].float()
            L = sequences.shape[2]

            with torch.no_grad():
                binding = self.tf_peak_model(
                    tf_embedding=batch["tf_embedding"].repeat_interleave(P, dim=0),
                    tf_mask=batch["tf_mask"].repeat_interleave(P, dim=0),
                    peak_embedding=sequences.reshape(B * P, L, 4),
                ).reshape(B, P).sigmoid()

        # 2. Same distance transformations as your original model.
        abs_distance = distance.abs()
        distance_scaled = (abs_distance / 250_000.0).clamp(0, 1)
        distance_weight = torch.exp(-abs_distance / 50_000.0)

        binding = binding.masked_fill(~peak_mask, 0)
        distance_scaled = distance_scaled.masked_fill(~peak_mask, 0)
        distance_weight = distance_weight.masked_fill(~peak_mask, 0)

        accessibility = accessibility.masked_fill(
            ~peak_mask[:, None, :], 0
        )

        # 3. Build one token per peak for each sampled cell.
        peak_features = torch.stack(
            [
                binding[:, None, :].expand(B, C, P),
                accessibility,
                distance_scaled[:, None, :].expand(B, C, P),
                distance_weight[:, None, :].expand(B, C, P),
            ],
            dim=-1,
        )                                               # [B, C, P, 4]

        peak_tokens = self.peak_feature_proj(
            peak_features.reshape(B * C, P, 4)
        )                                               # [B*C, P, d_model]

        # 4. Expression-conditioned query.
        tf_token = self.tf_expr_proj(
            tf_expression.reshape(B * C, 1)
        )
        tg_token = self.tg_expr_proj(
            tg_expression.reshape(B * C, 1)
        )

        query = self.tg_query_proj(
            tf_token + tg_token
        ).unsqueeze(1)                                  # [B*C, 1, d_model]

        # 5. Attend to candidate peaks.
        valid_peaks = (
            peak_mask[:, None, :]
            .expand(B, C, P)
            .reshape(B * C, P)
        )

        # Empty bags receive zero peak context.
        # Only nonempty bags enter attention.
        has_peaks = valid_peaks.any(dim=1)
        peak_context = torch.zeros_like(tf_token)

        rows = has_peaks.nonzero(as_tuple=True)[0]
        for selected in rows.split(32768):
            if selected.numel() == 0:
                continue
            attended, _ = self.peak_attention(
                query=query[selected], key=peak_tokens[selected],
                value=peak_tokens[selected],
                key_padding_mask=~valid_peaks[selected], need_weights=False,
            )
            
            normalized_context = self.norm(attended.squeeze(1))
            for block in self.extra_cross_attention:
                normalized_context = block(
                    normalized_context, peak_tokens[selected],
                    ~valid_peaks[selected],
                )
            peak_context[selected] = normalized_context.to(
                device=peak_context.device,
                dtype=peak_context.dtype,
            )

        # 6. One logit per sampled cell.
        features = torch.cat(
            [peak_context, tf_token, tg_token],
            dim=-1,
        )

        cell_logits = self.classifier(features).reshape(B, C)

        # 7. Normalized log-sum-exp over real cells.
        # Each example must contain at least one real cell.
        temperature = pooling_temperature
        masked_logits = cell_logits.masked_fill(
            ~cell_mask, float("-inf")
        )

        edge_logits = temperature * (
            torch.logsumexp(masked_logits / temperature, dim=1)
            - cell_mask.sum(dim=1).float().log()
        )

        return edge_logits, cell_logits

class LitTFTGRegulationModel(pl.LightningModule):
    """Lightning training for precomputed binding scores and cell-type bags.

    Metrics are exact over the epoch. With DDP (several GPUs), each rank validates its own
    contiguous, unpadded shard of the val/test edges; val/loss and val/acc are reduced across
    ranks, and the AUROC/AUPRC metrics are computed on the predictions of all ranks, gathered
    in rank order, so they equal the single-GPU values.
    Checkpoints contain the downstream model; TF-DNA provenance is in run_config.json.

    lr_schedule: "plateau" (ReduceLROnPlateau on val/loss, x0.1 after plateau_patience epochs),
        "cosine" (linear warmup for warmup_epochs, then cosine decay to min_lr_ratio * lr at
        max_epochs, per optimizer step), the schedule of LitTFPeakBindingModel in tf_to_dna.py,
        or "plateau_cosine" (linear warmup, constant lr until val/loss has not improved by more
        than decay_min_delta for decay_patience epochs, then cosine decay to min_lr_ratio * lr
        over decay_epochs epochs, after which training stops; see PlateauTriggeredCosine).
        The default stays "plateau" so that checkpoints saved before the option load unchanged.
    """

    def __init__(self, d_model=128, num_heads=4, dropout=0.1, lr=1e-4,
                 weight_decay=1e-4, pooling_temperature=1.0, pos_weight=1.0,
                 plateau_patience=4, tf_expression_mean=0.0,
                 tf_expression_std=1.0, tg_expression_mean=0.0,
                 tg_expression_std=1.0, peak_accessibility_mean=0.0,
                 peak_accessibility_std=1.0, enable_timing_sync=False,
                 num_cross_attn_layers=1, lr_schedule="plateau",
                 warmup_epochs=1.0, min_lr_ratio=0.01,
                 decay_patience=5, decay_epochs=20, decay_min_delta=1e-4):
        super().__init__()
        if lr_schedule not in ("plateau", "cosine", "plateau_cosine"):
            raise ValueError(f"Unknown lr_schedule: {lr_schedule!r}")
        self.save_hyperparameters()
        self.model = SimpleTFTGRegulationModel(
            d_model=d_model, num_heads=num_heads, dropout=dropout,
            num_cross_attn_layers=num_cross_attn_layers,
            tf_expression_mean=tf_expression_mean,
            tf_expression_std=tf_expression_std,
            tg_expression_mean=tg_expression_mean,
            tg_expression_std=tg_expression_std,
            peak_accessibility_mean=peak_accessibility_mean,
            peak_accessibility_std=peak_accessibility_std)
        self.register_buffer("pos_weight", torch.tensor(float(pos_weight)))
        self._predictions = {"val": [], "test": []}
        # Edge-weighted val/loss sum for the plateau_cosine trigger. Lightning's own epoch
        # mean of val/loss reaches callback_metrics only after on_validation_epoch_end.
        self._val_loss_sum = 0.0
        self._val_loss_count = 0
        self._lr_factor = None
        self._celltype_metric_history = {"val": {}, "test": {}}
        self._hidden_wandb_metrics = set()
        # Latest validation ROC/PR curves and the epoch they were last logged at (see
        # CURVE_LOG_EVERY): on_train_end logs the final curves if that epoch was skipped.
        self._last_val_curves = None
        self._curves_logged_epoch = None
        self._prev_batch_end_time = None
        self._epoch_start_time = None
        self._step_start_time = None
        self._backward_start_time = None
        self._timing_window_size = 50
        self._timing_windows = {
            "load": [],
            "h2d": [],
            "forward": [],
            "backward": [],
            "step": [],
        }
        self._latest_timing_avgs = {}

    def _sync_if_cuda(self, device=None):
        if self.hparams.enable_timing_sync and torch.cuda.is_available():
            torch.cuda.synchronize(device)

    def _record_timing(self, name, value):
        window = self._timing_windows[name]
        window.append(value)
        if len(window) > self._timing_window_size:
            window.pop(0)
        self._latest_timing_avgs[name] = sum(window) / len(window)

    def forward(self, batch):
        return self.model(batch, self.hparams.pooling_temperature)

    def _step(self, batch, stage):
        forward_start = None
        if stage == "train":
            self._sync_if_cuda()
            forward_start = time.perf_counter()

        logits, _ = self(batch)

        if forward_start is not None:
            self._sync_if_cuda()
            self._record_timing("forward", time.perf_counter() - forward_start)

        labels = batch["label"].float()
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits.float(), labels, pos_weight=self.pos_weight)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite {stage} loss")
        # val/test: reduce the edge-weighted epoch means across DDP ranks, so that checkpointing,
        # early stopping and ReduceLROnPlateau see the loss over all val edges. No effect on one GPU.
        sync = stage != "train"
        self.log(f"{stage}/loss", loss, on_step=stage == "train",
                 on_epoch=True, prog_bar=True, batch_size=len(labels), sync_dist=sync)
        if stage == "val":
            self._val_loss_sum = self._val_loss_sum + loss.detach().double() * len(labels)
            self._val_loss_count += len(labels)
        probs = logits.detach().float().sigmoid()
        self.log(f"{stage}/acc", ((probs >= .5) == labels.bool()).float().mean(),
                 on_step=False, on_epoch=True, batch_size=len(labels), sync_dist=sync)
        if stage != "train":
            self._predictions[stage].append((
                probs.cpu(), labels.int().cpu(),
                list(batch["sample_id"]), list(batch["cell_type"]),
                list(batch["tf_name"]), list(batch["tg_id"])))
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def on_before_batch_transfer(self, batch, dataloader_idx):
        if not self.training:
            return batch
        if self._prev_batch_end_time is not None:
            self._record_timing(
                "load", time.perf_counter() - self._prev_batch_end_time
            )
        return batch

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        if not self.training:
            return super().transfer_batch_to_device(batch, device, dataloader_idx)
        start_time = time.perf_counter()
        batch = super().transfer_batch_to_device(batch, device, dataloader_idx)
        self._sync_if_cuda(device)
        self._record_timing("h2d", time.perf_counter() - start_time)
        return batch

    def on_train_epoch_start(self):
        for window in self._timing_windows.values():
            window.clear()
        self._latest_timing_avgs.clear()
        self._prev_batch_end_time = None
        self._epoch_start_time = time.perf_counter()

    def on_train_batch_start(self, batch, batch_idx):
        self._sync_if_cuda()
        self._step_start_time = time.perf_counter()

    def on_before_backward(self, loss):
        self._sync_if_cuda()
        self._backward_start_time = time.perf_counter()

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure):
        start_time = self._backward_start_time or time.perf_counter()
        result = super().optimizer_step(
            epoch, batch_idx, optimizer, optimizer_closure
        )
        self._sync_if_cuda()
        self._record_timing("backward", time.perf_counter() - start_time)
        self._backward_start_time = None
        return result

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self._step_start_time is None:
            return
        self._sync_if_cuda()
        self._record_timing("step", time.perf_counter() - self._step_start_time)
        self._step_start_time = None
        self._prev_batch_end_time = time.perf_counter()

        if batch_idx % 50 == 0:
            for name, avg_value in self._latest_timing_avgs.items():
                self.log(
                    f"train/{name}_time_avg", avg_value,
                    on_step=True, on_epoch=False, prog_bar=False,
                    logger=True, sync_dist=False,
                )

    def on_train_epoch_end(self):
        if self._epoch_start_time is None:
            return
        self._sync_if_cuda()
        epoch_time_mins = (
            time.perf_counter() - self._epoch_start_time
        ) / 60.0
        self._epoch_start_time = None
        self.log(
            "train/epoch_time_min", epoch_time_mins,
            on_step=False, on_epoch=True, prog_bar=True,
            logger=True, sync_dist=False,
        )

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._step(batch, "test")

    def on_validation_epoch_start(self):
        self._predictions["val"].clear()
        self._val_loss_sum = 0.0
        self._val_loss_count = 0

    def on_test_epoch_start(self):
        self._predictions["test"].clear()

    def _metric_epoch(self, stage):
        # The explicit step-zero validation is epoch 0. Validation after the first
        # training epoch is epoch 1, although Lightning's current_epoch is still 0.
        epoch = int(self.current_epoch)
        if stage == "val" and self.global_step > 0:
            epoch += 1
        return epoch

    def _record_celltype_metric(self, stage, key, value):
        # The one-batch sanity validation of a resumed run would overwrite the last epoch
        if self.trainer.sanity_checking:
            return
        epoch = self._metric_epoch(stage)

        series = self._celltype_metric_history[stage].setdefault(
            key.removeprefix(f"{stage}/"), {"epochs": [], "values": []}
        )
        if series["epochs"] and series["epochs"][-1] == epoch:
            series["values"][-1] = float(value)
        else:
            series["epochs"].append(epoch)
            series["values"].append(float(value))

        experiment = getattr(self.logger, "experiment", None)
        if (key not in self._hidden_wandb_metrics
                and callable(getattr(experiment, "define_metric", None))):
            # Retain the scalar history and summary without creating one automatic
            # W&B panel for every sample/cell-type/metric combination.
            experiment.define_metric(key, hidden=True)
            self._hidden_wandb_metrics.add(key)

    # W&B keeps every logged table as a new file. Per-epoch history charts therefore grew
    # with the square of the epoch count (about 200 MB for a 165-epoch, 74-slice run), and
    # a W&B table holds at most 10,000 rows. So the history charts are logged once, in
    # on_train_end, and the ROC/PR curve tables only every CURVE_LOG_EVERY epochs.
    # The per-slice scalar metrics are still logged every epoch.
    CURVE_LOG_EVERY = 10
    WANDB_TABLE_MAX_ROWS = 10_000

    def on_train_end(self):
        if getattr(self.trainer, "fast_dev_run", False):
            return
        self._log_combined_celltype_metrics("val")
        if self._last_val_curves is not None and self._curves_logged_epoch != self._last_val_curves[0]:
            self._log_validation_curves(*self._last_val_curves[1:])

    def _log_combined_celltype_metrics(self, stage):
        history = self._celltype_metric_history[stage]
        experiment = getattr(self.logger, "experiment", None)
        if (stage != "val" or not history or self.global_rank != 0
                or not callable(getattr(experiment, "define_metric", None))):
            return

        import wandb

        charts = {}
        for metric, title in (
            ("auroc", "Validation AUROC by cell type"),
            ("auprc", "Validation AUPRC by cell type"),
            ("acc", "Validation accuracy by cell type"),
        ):
            suffix = f"/{metric}"
            ordered = sorted(
                (name.removesuffix(suffix), series)
                for name, series in history.items()
                if name.endswith(suffix)
            )
            if not ordered:
                continue
            # Stay under the W&B row limit: keep evenly spaced epochs (first and last
            # included) when slices x epochs is larger.
            max_points = max(2, self.WANDB_TABLE_MAX_ROWS // len(ordered))
            xs, ys = [], []
            for _, series in ordered:
                keep = np.arange(len(series["epochs"]))
                if len(keep) > max_points:
                    keep = np.unique(np.linspace(0, len(keep) - 1, max_points).round().astype(int))
                xs.append([series["epochs"][i] for i in keep])
                ys.append([series["values"][i] for i in keep])
            charts[f"val/celltype_{metric}_history"] = wandb.plot.line_series(
                xs=xs,
                ys=ys,
                keys=[name for name, _ in ordered],
                title=title,
                xname="Epoch",
            )
        if charts:
            self.logger.log_metrics(charts, step=self.global_step)

    @staticmethod
    def _sample_curve(x, y, max_points=20):
        if len(x) <= max_points:
            return x, y
        indices = np.linspace(0, len(x) - 1, max_points).astype(int)
        return x[indices], y[indices]

    def _log_validation_curves(
        self,
        overall_roc,
        overall_pr,
        celltype_roc,
        celltype_pr_lift,
    ):
        experiment = getattr(self.logger, "experiment", None)
        if (self.global_rank != 0
                or not callable(getattr(experiment, "define_metric", None))):
            return

        import wandb

        charts = {}
        if overall_roc is not None:
            charts["val/overall_roc_curve"] = wandb.plot.line_series(
                xs=[overall_roc[0]], ys=[overall_roc[1]], keys=["Overall"],
                title="Validation overall ROC curve", xname="False positive rate",
            )
        if overall_pr is not None:
            charts["val/overall_precision_recall_curve"] = wandb.plot.line_series(
                xs=[overall_pr[0]], ys=[overall_pr[1]], keys=["Overall"],
                title="Validation overall precision-recall curve", xname="Recall",
            )
        if celltype_roc:
            charts["val/celltype_roc_curves"] = wandb.plot.line_series(
                xs=[curve[1] for curve in celltype_roc],
                ys=[curve[2] for curve in celltype_roc],
                keys=[curve[0] for curve in celltype_roc],
                title="Validation ROC curves by cell type",
                xname="False positive rate",
            )
        if celltype_pr_lift:
            charts["val/celltype_precision_recall_lift_curves"] = (
                wandb.plot.line_series(
                    xs=[[0.0, 1.0]] + [curve[1] for curve in celltype_pr_lift],
                    ys=[[1.0, 1.0]] + [curve[2] for curve in celltype_pr_lift],
                    keys=["Baseline"] + [curve[0] for curve in celltype_pr_lift],
                    title="Validation precision-recall lift by cell type",
                    xname="Recall",
                )
            )
        if charts:
            self.logger.log_metrics(charts, step=self.global_step)

    @staticmethod
    def _distributed():
        return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1

    def _epoch_metrics(self, stage):
        batches = self._predictions[stage]
        if batches:
            local = (
                torch.cat([b[0] for b in batches]).numpy(),
                torch.cat([b[1] for b in batches]).numpy(),
                np.asarray([s for b in batches for s in b[2]]),
                np.asarray([s for b in batches for s in b[3]]),
                np.asarray([s for b in batches for s in b[4]]),
                np.asarray([s for b in batches for s in b[5]]),
            )
        else:
            local = None
        batches.clear()
        if self._distributed():
            # Every rank must reach this collective, also a rank without batches. Ranks hold
            # contiguous shards (ContiguousShardSampler), so rank order restores edge order.
            gathered = [None] * dist.get_world_size()
            dist.all_gather_object(gathered, local)
            parts = [part for part in gathered if part is not None]
            local = (tuple(np.concatenate([part[i] for part in parts]) for i in range(6))
                     if parts else None)
        if local is None:
            return
        probs, labels, samples, slices, tfs, tgs = local
        # Ranking inside one (sample, cell type, TF) or one (sample, cell type, TG): the
        # pooled AUROC also rewards ranking TFs or TGs by their positive rate.
        for name, key in (("tf", tfs), ("tg", tgs)):
            pair_weighted, macro_auc, n_groups = within_group_auroc(
                labels, probs, (samples, slices, key))
            if np.isfinite(pair_weighted):
                self.log(f"{stage}/within_{name}_auroc", pair_weighted)
            if n_groups:
                self.log(f"{stage}/macro_{name}_auroc", macro_auc)
        unique_samples = np.unique(samples)
        groups = [(None, None, np.ones(len(labels), dtype=bool))]
        if len(unique_samples) == 1:
            groups.extend(("celltype", s, slices == s) for s in np.unique(slices))
        else:
            for sample in unique_samples:
                sample_mask = samples == sample
                groups.append(("sample", sample, sample_mask))
                for cell_type in np.unique(slices[sample_mask]):
                    groups.append((
                        f"sample/{sample}/celltype", cell_type,
                        sample_mask & (slices == cell_type),
                    ))
        macro = {"auroc": [], "auprc": []}
        overall_roc = None
        overall_pr = None
        celltype_roc = []
        celltype_pr_lift = []
        for group, name, mask in groups:
            group_labels = labels[mask]
            group_probs = probs[mask]
            is_celltype = group == "celltype" or (
                group and group.endswith("/celltype")
            )
            if is_celltype:
                accuracy = float(
                    ((group_probs >= .5) == group_labels.astype(bool)).mean()
                )
                accuracy_key = f"{stage}/{group}/{name}/acc"
                self._record_celltype_metric(
                    stage, accuracy_key, accuracy
                )
                self.log(accuracy_key, accuracy)

            if len(np.unique(group_labels)) < 2:
                continue
            values = {"auroc": roc_auc_score(group_labels, group_probs),
                      "auprc": average_precision_score(group_labels, group_probs)}
            for metric, value in values.items():
                key = f"{stage}/{metric}" if name is None else f"{stage}/{group}/{name}/{metric}"
                if is_celltype:
                    self._record_celltype_metric(stage, key, value)
                self.log(key, float(value), prog_bar=name is None)
                if is_celltype:
                    macro[metric].append(value)

            if stage != "val":
                continue
            fpr, tpr, _ = roc_curve(group_labels, group_probs)
            precision, recall, _ = precision_recall_curve(
                group_labels, group_probs
            )
            fpr, tpr = self._sample_curve(fpr, tpr)
            # sklearn returns PR points from high to low recall. Reverse them so
            # W&B draws the x-axis from low to high recall.
            recall, precision = self._sample_curve(
                recall[::-1], precision[::-1]
            )
            if name is None:
                overall_roc = (fpr, tpr)
                overall_pr = (recall, precision)
            elif is_celltype:
                curve_name = (
                    str(name) if group == "celltype"
                    else f"{group.removeprefix('sample/').removesuffix('/celltype')}/{name}"
                )
                celltype_roc.append((curve_name, fpr, tpr))
                positive_rate = float(group_labels.mean())
                celltype_pr_lift.append((
                    curve_name, recall, precision / positive_rate
                ))
        for metric, values in macro.items():
            if values:
                self.log(f"{stage}/macro_celltype_{metric}", float(np.mean(values)))
        if stage == "val" and not self.trainer.sanity_checking:
            epoch = self._metric_epoch(stage)
            self._last_val_curves = (epoch, overall_roc, overall_pr, celltype_roc, celltype_pr_lift)
            if epoch % self.CURVE_LOG_EVERY == 0:
                self._log_validation_curves(
                    overall_roc, overall_pr, celltype_roc, celltype_pr_lift
                )
                self._curves_logged_epoch = epoch

    def on_save_checkpoint(self, checkpoint):
        checkpoint["celltype_metric_history"] = self._celltype_metric_history

    def on_load_checkpoint(self, checkpoint):
        history = checkpoint.get("celltype_metric_history")
        if history is not None:
            self._celltype_metric_history = history

    def on_validation_epoch_end(self):
        self._epoch_metrics("val")
        self._update_plateau_cosine()

    def _update_plateau_cosine(self):
        """Feed this epoch's val/loss to the plateau_cosine schedule.

        Runs before ModelCheckpoint saves (on_validation_end), so every checkpoint holds the
        schedule state that includes this epoch.
        """
        factor, trainer = self._lr_factor, self.trainer
        if factor is None or trainer.sanity_checking or trainer.state.fn != "fit":
            return
        loss_sum, loss_count = float(self._val_loss_sum), float(self._val_loss_count)
        if self._distributed():
            # Same val/loss on every rank, so every rank takes the same schedule decision
            # (different learning rates would make the DDP replicas drift apart).
            totals = torch.tensor([loss_sum, loss_count], dtype=torch.float64, device=self.device)
            dist.all_reduce(totals)
            loss_sum, loss_count = totals.tolist()
        if loss_count == 0:
            return
        val_loss = loss_sum / loss_count
        step = trainer.global_step
        if factor.update(val_loss, step):
            rank_zero_info(
                f"plateau_cosine: val/loss has not improved by more than "
                f"{factor.min_delta:g} for {factor.patience} epochs (best {factor.best:.5f}). "
                f"Cosine decay starts after epoch {self.current_epoch} (step {step:,}) and runs "
                f"{factor.decay_steps:,} steps ({self.hparams.decay_epochs} epochs)."
            )
        self.log("lr_schedule/decay_active", float(factor.decay_start is not None))
        self.log("lr_schedule/epochs_without_improvement", float(factor.bad_epochs))
        if factor.finished(step):
            rank_zero_info(f"plateau_cosine: decay complete at step {step:,}; training stops.")
            trainer.should_stop = True

    def on_test_epoch_end(self):
        self._epoch_metrics("test")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr,
                                      weight_decay=self.hparams.weight_decay)
        if self.hparams.lr_schedule == "plateau_cosine":
            max_epochs = max(1, self.trainer.max_epochs)
            steps_per_epoch = max(1, math.ceil(self.trainer.estimated_stepping_batches / max_epochs))
            self._lr_factor = PlateauTriggeredCosine(
                warmup_steps=round(steps_per_epoch * self.hparams.warmup_epochs),
                decay_steps=steps_per_epoch * self.hparams.decay_epochs,
                min_ratio=self.hparams.min_lr_ratio,
                patience=self.hparams.decay_patience,
                min_delta=self.hparams.decay_min_delta,
            )
            # LambdaLR saves the attributes of a callable object in its state_dict, so a
            # requeued run resumes in the same phase (hold or decay).
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, self._lr_factor)
            return {"optimizer": optimizer, "lr_scheduler": {
                "scheduler": scheduler, "interval": "step", "frequency": 1}}
        if self.hparams.lr_schedule == "cosine":
            # Same schedule as LitTFPeakBindingModel.configure_optimizers (tf_to_dna.py).
            total_steps = max(1, int(self.trainer.estimated_stepping_batches))
            warmup_steps = int(total_steps * self.hparams.warmup_epochs / max(1, self.trainer.max_epochs))
            min_ratio = self.hparams.min_lr_ratio

            def lr_factor(step):
                if step < warmup_steps:
                    return (step + 1) / warmup_steps
                progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
                return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
            return {"optimizer": optimizer, "lr_scheduler": {
                "scheduler": scheduler, "interval": "step", "frequency": 1}}
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=.1, patience=self.hparams.plateau_patience, cooldown=2)
        return {"optimizer": optimizer, "lr_scheduler": {
            "scheduler": scheduler, "monitor": "val/loss"}}
