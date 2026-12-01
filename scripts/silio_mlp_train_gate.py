#!/usr/bin/env python3
"""Train a first-pass MLP gate for SI-LIO updates."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Sampler, Subset, TensorDataset


class EqualSequenceSampler(Sampler[int]):
    """Draw exactly the same number of examples from every sequence each epoch."""

    def __init__(self, sequence_ids: np.ndarray, seed: int):
        ids = np.asarray(sequence_ids, dtype=np.int64).reshape(-1)
        self.groups = [np.flatnonzero(ids == value) for value in np.unique(ids)]
        if not self.groups or min(map(len, self.groups)) == 0:
            raise ValueError("empty sequence group")
        self.per_group = max(1, len(ids) // len(self.groups))
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self) -> int:
        return self.per_group * len(self.groups)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        chosen = []
        for group in self.groups:
            if len(group) >= self.per_group:
                part = rng.choice(group, self.per_group, replace=False)
            else:
                part = rng.choice(group, self.per_group, replace=True)
            chosen.append(part)
        output = np.concatenate(chosen)
        rng.shuffle(output)
        return iter(output.tolist())


def equal_sequence_subset(sequence_ids: np.ndarray, seed: int) -> np.ndarray:
    """Return a deterministic equal-count subset, indexed relative to the input."""
    ids = np.asarray(sequence_ids, dtype=np.int64).reshape(-1)
    groups = [np.flatnonzero(ids == value) for value in np.unique(ids)]
    target = min(map(len, groups))
    rng = np.random.default_rng(int(seed))
    selected = [rng.choice(group, target, replace=False) for group in groups]
    return np.concatenate(selected).astype(np.int64)


def expand_gate(gate: torch.Tensor, gate_mode: str) -> torch.Tensor:
    if gate_mode in ("state18", "state18_body_action", "state18_body_input_action"):
        return gate
    if gate_mode == "pose6":
        identity_tail = torch.ones(
            gate.shape[0], 12, dtype=gate.dtype, device=gate.device)
        return torch.cat((gate, identity_tail), dim=1)
    if gate_mode == "block6":
        return torch.repeat_interleave(gate, repeats=3, dim=1)
    raise ValueError(f"unknown gate_mode: {gate_mode}")


def quat_xyzw_to_rot_numpy(quaternion: np.ndarray) -> np.ndarray:
    """Convert xyzw quaternions to R_world_body."""
    q = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError("x_prior_state contains a zero-norm quaternion")
    x, y, z, w = np.moveaxis(q / norm, -1, 0)
    rotation = np.empty((*q.shape[:-1], 3, 3), dtype=np.float64)
    rotation[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    rotation[..., 0, 1] = 2.0 * (x * y - z * w)
    rotation[..., 0, 2] = 2.0 * (x * z + y * w)
    rotation[..., 1, 0] = 2.0 * (x * y + z * w)
    rotation[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    rotation[..., 1, 2] = 2.0 * (y * z - x * w)
    rotation[..., 2, 0] = 2.0 * (x * z - y * w)
    rotation[..., 2, 1] = 2.0 * (y * z + x * w)
    rotation[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return rotation


def world_state_blocks_to_prior_body(delta: np.ndarray,
                                     prior_state: np.ndarray) -> np.ndarray:
    """Rotate world position/velocity/gravity increments into prior IMU axes.

    SI-LIO's rotation increment is already right-local/body-frame, while IMU
    biases already use sensor axes. Only blocks 3:6, 6:9, and 15:18 rotate.
    """
    if delta.shape[0] != prior_state.shape[0] or prior_state.shape[1] < 4:
        raise ValueError("delta and x_prior_state shapes are incompatible")
    rotation_world_body = quat_xyzw_to_rot_numpy(prior_state[:, :4])
    rotation_body_world = np.swapaxes(rotation_world_body, -1, -2)
    transformed = np.asarray(delta, dtype=np.float64).copy()
    for begin in (3, 6, 15):
        transformed[:, begin:begin + 3] = np.einsum(
            "nij,nj->ni", rotation_body_world, transformed[:, begin:begin + 3]
        )
    return transformed.astype(delta.dtype, copy=False)


class GateMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, layers: int = 3,
                 gate_range: float = 0.5, out_dim: int = 18):
        super().__init__()
        blocks = []
        d = in_dim
        for _ in range(layers):
            blocks += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.SiLU()]
            d = hidden
        blocks.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*blocks)
        if isinstance(gate_range, (list, tuple, np.ndarray)):
            gate_range_arr = np.asarray(gate_range, dtype=np.float32).reshape(-1)
            if gate_range_arr.shape[0] != out_dim:
                raise ValueError(f"gate_range vector length {gate_range_arr.shape[0]} != out_dim {out_dim}")
            self.gate_range = gate_range_arr
        else:
            self.gate_range = float(gate_range)
        self.out_dim = int(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # gate in [1 - gate_range, 1 + gate_range], e.g. [0.5, 1.5].
        raw = self.net(x)
        if isinstance(self.gate_range, np.ndarray):
            gate_range = torch.as_tensor(self.gate_range, dtype=raw.dtype, device=raw.device).view(1, -1)
        else:
            gate_range = self.gate_range
        return 1.0 + gate_range * torch.tanh(raw)


def split_indices(n: int, train_ratio: float, val_ratio: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Time-contiguous split, since this is one trajectory.
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = np.arange(0, n_train)
    val = np.arange(n_train, n_train + n_val)
    test = np.arange(n_train + n_val, n)
    return train, val, test


def parse_sequence_id_list(spec: str) -> np.ndarray:
    values = [int(item.strip()) for item in spec.split(",") if item.strip()]
    if not values:
        raise ValueError("empty sequence-id list")
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate sequence id in '{spec}'")
    return np.asarray(values, dtype=np.int64)


def weighted_mse(pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor,
                 loss_scale: torch.Tensor, weight_placement: str) -> torch.Tensor:
    normalized_error_sq = ((pred - target) / loss_scale) ** 2
    if weight_placement == "inside-square":
        return torch.mean(normalized_error_sq * (weights ** 2))
    if weight_placement == "outside-square":
        return torch.mean(normalized_error_sq * weights)
    raise ValueError(f"unknown weight placement: {weight_placement}")


def homoscedastic_pose_loss(normalized_error_sq: torch.Tensor,
                            sample_weights: torch.Tensor,
                            log_var_rot: torch.Tensor,
                            log_var_pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """DeepLIO-style global task uncertainty for rotation and position.

    The division by six preserves the historical outside-square loss scale at
    initialization when exp(-log_var_rot)=rot_weight and
    exp(-log_var_pos)=pos_weight.  This keeps a fixed edge coefficient
    comparable to the existing 3/11 experiments.
    """
    sw = sample_weights.reshape(-1, 1)
    denom = torch.clamp(torch.sum(sw), min=1e-6)
    rot_per_sample = torch.mean(normalized_error_sq[:, 0:3], dim=1, keepdim=True)
    pos_per_sample = torch.mean(normalized_error_sq[:, 3:6], dim=1, keepdim=True)
    rot_mse = torch.sum(rot_per_sample * sw) / denom
    pos_mse = torch.sum(pos_per_sample * sw) / denom
    loss = (
        torch.exp(-log_var_rot) * rot_mse + log_var_rot
        + torch.exp(-log_var_pos) * pos_mse + log_var_pos
    ) / 6.0
    return loss, rot_mse, pos_mse


def edge_barrier_loss(gate_raw: torch.Tensor, gate_range: float,
                      active_mask: Optional[torch.Tensor],
                      eps: float) -> torch.Tensor:
    if isinstance(gate_range, np.ndarray):
        gate_range_t = torch.as_tensor(gate_range, dtype=gate_raw.dtype, device=gate_raw.device).view(1, -1)
        if gate_range_t.shape[1] != gate_raw.shape[1]:
            raise ValueError("gate_range vector dimension does not match gate output dimension")
    else:
        if gate_range <= 0.0:
            return torch.zeros((), device=gate_raw.device, dtype=gate_raw.dtype)
        gate_range_t = torch.full_like(gate_raw, float(gate_range))
    if torch.max(gate_range_t).item() <= 0.0:
        return torch.zeros((), device=gate_raw.device, dtype=gate_raw.dtype)
    low = 1.0 - gate_range_t
    high = 1.0 + gate_range_t
    g = gate_raw
    if active_mask is not None:
        if active_mask.shape[1] != gate_raw.shape[1]:
            raise ValueError("active mask dimension does not match gate output dimension")
        g = g[:, active_mask.reshape(-1)]
        low = low[:, active_mask.reshape(-1)]
        high = high[:, active_mask.reshape(-1)]
        gate_range_t = gate_range_t[:, active_mask.reshape(-1)]
        if g.numel() == 0:
            return torch.zeros((), device=gate_raw.device, dtype=gate_raw.dtype)
    center_barrier = 2.0 / ((gate_range_t + eps) ** 2)
    barrier = 1.0 / ((g - low + eps) ** 2) + 1.0 / ((high - g + eps) ** 2)
    return torch.mean(barrier - center_barrier)


def parse_gate_ranges(spec: str, out_dim: int) -> Optional[np.ndarray]:
    if not spec:
        return None
    block_names = ("rot", "pos", "vel", "bg", "ba", "grav")
    if "=" in spec:
        values = {}
        for item in spec.split(","):
            if not item.strip():
                continue
            key, value = item.split("=", 1)
            values[key.strip()] = float(value)
        if out_dim == 18:
            ranges = []
            for name in block_names:
                if name not in values:
                    raise ValueError(f"missing gate range for block '{name}'")
                ranges.extend([values[name]] * 3)
            return np.asarray(ranges, dtype=np.float32)
        if out_dim == 6:
            return np.asarray([values[name] for name in block_names], dtype=np.float32)
        raise ValueError("--gate-ranges block syntax only supports out_dim 18 or 6")
    values = np.asarray([float(v) for v in spec.split(",") if v.strip()], dtype=np.float32)
    if values.shape[0] != out_dim:
        raise ValueError(f"--gate-ranges length {values.shape[0]} != out_dim {out_dim}")
    return values


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device,
             weights: torch.Tensor, gate_mode: str,
             loss_scale: Optional[torch.Tensor] = None,
             weight_placement: str = "inside-square",
             gate_preserve_weight: float = 0.0,
             gate_edge_weight: float = 0.0,
             gate_edge_eps: float = 0.02,
             active_gate_mask: Optional[torch.Tensor] = None,
             gate_range: float = 0.5,
             learned_pose_uncertainty: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> Dict[str, float]:
    model.eval()
    if loss_scale is None:
        loss_scale = torch.ones(1, 18, device=device)
    total = 0
    loss_sum = 0.0
    pred_err_sum = torch.zeros(18, device=device)
    base_err_sum = torch.zeros(18, device=device)
    gate_out_dim = 6 if gate_mode in ("block6", "pose6") else 18
    gate_sum = torch.zeros(gate_out_dim, device=device)
    gate_min = torch.full((gate_out_dim,), float("inf"), device=device)
    gate_max = torch.full((gate_out_dim,), float("-inf"), device=device)
    rot_mse_sum = 0.0
    pos_mse_sum = 0.0
    for batch_items in loader:
        xb, dx_post, dx_gt = batch_items[:3]
        xb = xb.to(device)
        dx_post = dx_post.to(device)
        dx_gt = dx_gt.to(device)
        sw = (batch_items[3].to(device) if len(batch_items) >= 4
              else torch.ones(xb.shape[0], 1, device=device))
        gate_raw = model(xb)
        gate = expand_gate(gate_raw, gate_mode)
        pred = gate * dx_post
        preserve_loss = torch.mean((gate_raw - 1.0) ** 2)
        edge_loss = edge_barrier_loss(gate_raw, gate_range, active_gate_mask, gate_edge_eps)
        bs = xb.shape[0]
        total += bs
        normalized_error_sq = ((pred - dx_gt) / loss_scale) ** 2
        if learned_pose_uncertainty is not None:
            pose_loss, rot_mse, pos_mse = homoscedastic_pose_loss(
                normalized_error_sq, sw, *learned_pose_uncertainty)
            rot_mse_sum += float(rot_mse.detach().cpu()) * bs
            pos_mse_sum += float(pos_mse.detach().cpu()) * bs
        else:
            pose_loss = weighted_mse(pred, dx_gt, weights, loss_scale, weight_placement)
        loss = (pose_loss + gate_preserve_weight * preserve_loss +
                gate_edge_weight * edge_loss)
        loss_sum += float(loss.detach().cpu()) * bs
        pred_err_sum += torch.sum((pred - dx_gt) ** 2, dim=0)
        base_err_sum += torch.sum((dx_post - dx_gt) ** 2, dim=0)
        gate_sum += torch.sum(gate_raw, dim=0)
        gate_min = torch.minimum(gate_min, torch.amin(gate_raw, dim=0))
        gate_max = torch.maximum(gate_max, torch.amax(gate_raw, dim=0))
    pred_rmse = torch.sqrt(pred_err_sum / max(total, 1)).detach().cpu().numpy()
    base_rmse = torch.sqrt(base_err_sum / max(total, 1)).detach().cpu().numpy()
    metrics = {
        "loss": loss_sum / max(total, 1),
        "pred_rmse_mean": float(np.mean(pred_rmse)),
        "base_rmse_mean": float(np.mean(base_rmse)),
        "pred_rmse_pos": float(np.mean(pred_rmse[3:6])),
        "base_rmse_pos": float(np.mean(base_rmse[3:6])),
        "pred_rmse_rot": float(np.mean(pred_rmse[0:3])),
        "base_rmse_rot": float(np.mean(base_rmse[0:3])),
        "gate_mean": (gate_sum / max(total, 1)).detach().cpu().tolist(),
        "gate_min": gate_min.detach().cpu().tolist(),
        "gate_max": gate_max.detach().cpu().tolist(),
        "edge_loss": float(edge_loss.detach().cpu()),
    }
    if learned_pose_uncertainty is not None:
        log_var_rot, log_var_pos = learned_pose_uncertainty
        metrics.update({
            "normalized_rot_mse": rot_mse_sum / max(total, 1),
            "normalized_pos_mse": pos_mse_sum / max(total, 1),
            "log_var_rot": float(log_var_rot.detach().cpu()),
            "log_var_pos": float(log_var_pos.detach().cpu()),
            "learned_rot_weight": float(torch.exp(-log_var_rot).detach().cpu()),
            "learned_pos_weight": float(torch.exp(-log_var_pos).detach().cpu()),
        })
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--init-checkpoint", type=Path, default=None,
        help="Optional GateMLP checkpoint used to initialize model weights for fine-tuning.",
    )
    parser.add_argument(
        "--input-normalization", type=Path, default=None,
        help=("Optional normalization.npz whose x_mean/x_std are reused instead of "
              "being recomputed from the current training split."),
    )
    parser.add_argument(
        "--init-normalization", type=Path, default=None,
        help=("Input normalization paired with --init-checkpoint. When it differs "
              "from the current normalization, the first layer is reparameterized "
              "so the initialized raw-input function is exactly preserved."),
    )
    parser.add_argument(
        "--select-initial-model", action="store_true",
        help=("Evaluate an initialized model before fine-tuning and allow epoch 0 "
              "to remain the validation-selected checkpoint."),
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--gate-range", type=float, default=0.5)
    parser.add_argument("--gate-ranges", type=str, default="",
                        help=("Optional per-output gate ranges. Either 18 comma-separated values, "
                              "or block syntax rot=0.5,pos=0.5,vel=0.25,bg=0.1,ba=0.1,grav=0.1."))
    parser.add_argument(
        "--gate-mode",
        choices=("state18", "state18_body_action", "state18_body_input_action", "block6", "pose6"),
        default="state18",
        help=(
            "state18_body_action keeps the 436D input unchanged but expresses "
            "position, velocity, and gravity gate actions/targets in the prior "
            "IMU frame. state18_body_input_action additionally expects the "
            "fully body-action-tangent 436D input."
        ),
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rot-weight", type=float, default=1.0)
    parser.add_argument("--pos-weight", type=float, default=2.0)
    parser.add_argument("--vel-weight", type=float, default=0.5)
    parser.add_argument("--bias-weight", type=float, default=0.1)
    parser.add_argument("--gravity-weight", type=float, default=0.1)
    parser.add_argument(
        "--learn-pose-uncertainty", action="store_true",
        help=("Jointly learn DeepLIO-style global log variances for the "
              "rotation and position loss blocks. Initial weights are taken "
              "from --rot-weight and --pos-weight."),
    )
    parser.add_argument(
        "--pose-uncertainty-lr", type=float, default=1e-2,
        help="Learning rate for the two global pose log-variance parameters.",
    )
    parser.add_argument("--pose-log-var-min", type=float, default=-12.0)
    parser.add_argument("--pose-log-var-max", type=float, default=6.0)
    parser.add_argument("--gate-preserve-weight", type=float, default=0.0,
                        help="Penalty weight for keeping raw gate outputs near 1.")
    parser.add_argument("--gate-edge-weight", type=float, default=0.0,
                        help="Penalty weight for keeping raw gate outputs away from range edges.")
    parser.add_argument("--gate-edge-eps", type=float, default=0.02,
                        help="Small positive epsilon used by the inverse edge barrier.")
    parser.add_argument("--gate-edge-active-only", action="store_true",
                        help="Apply edge barrier only to gate outputs whose state loss weight is nonzero.")
    parser.add_argument(
        "--loss-normalization",
        choices=("none", "identity-val-rms"),
        default="none",
        help=(
            "When identity-val-rms is selected, divide each active 3D state "
            "block by its validation identity-gate vector RMS before applying "
            "the historical per-element state weights."
        ),
    )
    parser.add_argument(
        "--weight-placement",
        choices=("inside-square", "outside-square"),
        default="inside-square",
        help=(
            "inside-square keeps the historical single-frame behavior "
            "mean(((error / scale) * weight)^2). outside-square uses "
            "mean((error / scale)^2 * weight), matching the window losses."
        ),
    )
    parser.add_argument("--sample-weights", type=Path, default=None,
                        help="Optional .npz/.npy containing per-sample weights, aligned with dataset rows.")
    parser.add_argument(
        "--balance-sequences", action="store_true",
        help=("Require dataset sequence_ids and give every sequence exactly equal "
              "sampling weight in train/validation/test."),
    )
    parser.add_argument("--train-sequence-ids", type=str, default="")
    parser.add_argument("--val-sequence-ids", type=str, default="")
    parser.add_argument("--test-sequence-ids", type=str, default="")
    parser.add_argument(
        "--normalization-stats-split", choices=("train", "val"), default="val",
        help=("Split used to compute identity RMS loss normalization. Input "
              "feature normalization always uses train only."),
    )
    parser.add_argument(
        "--skip-test-evaluation", action="store_true",
        help="Do not inspect offline test metrics while selecting a model.",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.dataset, allow_pickle=True)
    X = data["X"].astype(np.float32)
    dx_post = data["dx_post"].astype(np.float32)
    dx_gt = data["dx_gt"].astype(np.float32)
    sequence_ids = (data["sequence_ids"].astype(np.int64)
                    if "sequence_ids" in data else np.zeros(len(X), dtype=np.int64))
    if len(sequence_ids) != len(X):
        raise ValueError("sequence_ids length does not match samples")
    if args.balance_sequences and len(np.unique(sequence_ids)) < 2:
        raise ValueError("--balance-sequences requires at least two sequence_ids")
    if args.gate_mode in ("state18_body_action", "state18_body_input_action"):
        if "x_prior_state" not in data:
            raise RuntimeError("state18_body_action requires x_prior_state")
        prior_state = data["x_prior_state"].astype(np.float32)
        dx_post = world_state_blocks_to_prior_body(dx_post, prior_state)
        dx_gt = world_state_blocks_to_prior_body(dx_gt, prior_state)
    sample_weights = np.ones((len(X),), dtype=np.float32)
    if args.sample_weights is not None:
        weight_data = np.load(args.sample_weights, allow_pickle=True)
        if isinstance(weight_data, np.lib.npyio.NpzFile):
            if "weights" in weight_data.files:
                sample_weights = weight_data["weights"].astype(np.float32)
            else:
                sample_weights = weight_data[weight_data.files[0]].astype(np.float32)
        else:
            sample_weights = weight_data.astype(np.float32)
        if sample_weights.shape[0] != len(X):
            raise ValueError(f"sample weights length {sample_weights.shape[0]} != samples {len(X)}")
        sample_weights = np.clip(sample_weights, 1e-6, np.inf)

    explicit_specs = (args.train_sequence_ids, args.val_sequence_ids,
                      args.test_sequence_ids)
    if any(explicit_specs):
        if not args.train_sequence_ids or not args.val_sequence_ids:
            raise ValueError("explicit train and validation sequence splits are required")
        train_ids = parse_sequence_id_list(args.train_sequence_ids)
        val_ids = parse_sequence_id_list(args.val_sequence_ids)
        if args.test_sequence_ids:
            test_ids = parse_sequence_id_list(args.test_sequence_ids)
        elif args.skip_test_evaluation:
            test_ids = np.empty((0,), dtype=np.int64)
        else:
            raise ValueError("test sequence split is required unless test evaluation is skipped")
        split_sets = [set(values.tolist()) for values in (train_ids, val_ids, test_ids)]
        if split_sets[0] & split_sets[1] or split_sets[0] & split_sets[2] or split_sets[1] & split_sets[2]:
            raise ValueError("explicit sequence splits overlap")
        present = set(np.unique(sequence_ids).tolist())
        requested = set.union(*split_sets)
        if requested != present:
            raise ValueError(f"sequence split mismatch: missing={sorted(present-requested)}, "
                             f"unknown={sorted(requested-present)}")
        train_idx = np.flatnonzero(np.isin(sequence_ids, train_ids))
        val_idx = np.flatnonzero(np.isin(sequence_ids, val_ids))
        test_idx = np.flatnonzero(np.isin(sequence_ids, test_ids))
    else:
        train_idx, val_idx, test_idx = split_indices(
            len(X), args.train_ratio, args.val_ratio)
    if args.input_normalization is not None:
        normalization = np.load(args.input_normalization)
        if "x_mean" not in normalization or "x_std" not in normalization:
            raise ValueError("input normalization must contain x_mean and x_std")
        x_mean = normalization["x_mean"].astype(np.float32)
        x_std = normalization["x_std"].astype(np.float32)
        expected_shape = (1, X.shape[1])
        if x_mean.shape != expected_shape or x_std.shape != expected_shape:
            raise ValueError(
                f"input normalization shapes {(x_mean.shape, x_std.shape)} "
                f"do not match {expected_shape}"
            )
        if not np.isfinite(x_mean).all() or not np.isfinite(x_std).all():
            raise ValueError("input normalization contains non-finite values")
        if np.any(x_std <= 0.0):
            raise ValueError("input normalization contains non-positive x_std")
    else:
        if args.balance_sequences:
            train_groups = [train_idx[sequence_ids[train_idx] == value]
                            for value in np.unique(sequence_ids[train_idx])]
            x_mean = np.mean([X[group].mean(axis=0) for group in train_groups],
                             axis=0, keepdims=True)
            x_var = np.mean([np.mean((X[group] - x_mean) ** 2, axis=0)
                             for group in train_groups], axis=0, keepdims=True)
            x_std = np.sqrt(x_var)
        else:
            x_mean = X[train_idx].mean(axis=0, keepdims=True)
            x_std = X[train_idx].std(axis=0, keepdims=True)
        x_std = np.where(x_std < 1e-6, 1.0, x_std)
    Xn = (X - x_mean) / x_std

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_np = np.ones(18, dtype=np.float32)
    weights_np[0:3] = args.rot_weight
    weights_np[3:6] = args.pos_weight
    weights_np[6:9] = args.vel_weight
    weights_np[9:12] = args.bias_weight
    weights_np[12:15] = args.bias_weight
    weights_np[15:18] = args.gravity_weight
    weights = torch.tensor(weights_np, device=device).view(1, 18)
    loss_scale_np = np.ones(18, dtype=np.float32)
    if args.loss_normalization == "identity-val-rms":
        normalization_idx = train_idx if args.normalization_stats_split == "train" else val_idx
        base_error = dx_post[normalization_idx] - dx_gt[normalization_idx]
        blocks = (
            (0, 3, args.rot_weight),
            (3, 6, args.pos_weight),
            (6, 9, args.vel_weight),
            (9, 12, args.bias_weight),
            (12, 15, args.bias_weight),
            (15, 18, args.gravity_weight),
        )
        for begin, end, weight in blocks:
            if weight <= 0.0:
                continue
            block_sq = np.sum(base_error[:, begin:end] ** 2, axis=1)
            if args.balance_sequences:
                normalization_ids = sequence_ids[normalization_idx]
                block_mean = np.mean([
                    np.mean(block_sq[normalization_ids == value])
                    for value in np.unique(normalization_ids)
                ])
            else:
                block_mean = np.mean(block_sq)
            block_rms = float(np.sqrt(block_mean))
            loss_scale_np[begin:end] = max(block_rms, 1e-12)
    loss_scale = torch.tensor(loss_scale_np, device=device).view(1, 18)
    if args.gate_mode in ("state18", "state18_body_action", "state18_body_input_action"):
        active_gate_mask = torch.tensor(weights_np > 0.0, device=device).view(1, 18)
    elif args.gate_mode == "block6":
        active_gate_mask = torch.tensor(
            [
                args.rot_weight > 0.0,
                args.pos_weight > 0.0,
                args.vel_weight > 0.0,
                args.bias_weight > 0.0,
                args.bias_weight > 0.0,
                args.gravity_weight > 0.0,
            ],
            device=device,
        ).view(1, 6)
    elif args.gate_mode == "pose6":
        active_gate_mask = torch.tensor(
            [args.rot_weight > 0.0] * 3 + [args.pos_weight > 0.0] * 3,
            device=device,
        ).view(1, 6)
    else:
        active_gate_mask = None
    if not args.gate_edge_active_only:
        active_gate_mask = None

    def make_loader(idx: np.ndarray, shuffle: bool) -> DataLoader:
        ds = TensorDataset(
            torch.from_numpy(Xn[idx]),
            torch.from_numpy(dx_post[idx]),
            torch.from_numpy(dx_gt[idx]),
            torch.from_numpy(sample_weights[idx].reshape(-1, 1)),
        )
        if not args.balance_sequences:
            return DataLoader(ds, batch_size=args.batch_size,
                              shuffle=shuffle, num_workers=0)
        local_ids = sequence_ids[idx]
        if shuffle:
            sampler = EqualSequenceSampler(local_ids, args.seed)
            return DataLoader(ds, batch_size=args.batch_size,
                              sampler=sampler, num_workers=0)
        subset = Subset(ds, equal_sequence_subset(local_ids, args.seed))
        return DataLoader(subset, batch_size=args.batch_size,
                          shuffle=False, num_workers=0)

    train_loader = make_loader(train_idx, True)
    val_loader = make_loader(val_idx, False)
    test_loader = None if args.skip_test_evaluation else make_loader(test_idx, False)

    out_dim = 6 if args.gate_mode in ("block6", "pose6") else 18
    gate_ranges = parse_gate_ranges(args.gate_ranges, out_dim)
    gate_range_for_model = gate_ranges if gate_ranges is not None else args.gate_range
    model = GateMLP(X.shape[1], hidden=args.hidden, layers=args.layers,
                    gate_range=gate_range_for_model, out_dim=out_dim).to(device)
    if args.init_checkpoint is not None:
        init_checkpoint = torch.load(args.init_checkpoint, map_location=device)
        init_state = (init_checkpoint["model"]
                      if isinstance(init_checkpoint, dict) and "model" in init_checkpoint
                      else init_checkpoint)
        if args.init_normalization is not None:
            with np.load(args.init_normalization) as init_stats:
                old_mean = init_stats["x_mean"].astype(np.float32)
                old_std = init_stats["x_std"].astype(np.float32)
            expected_shape = (1, X.shape[1])
            if old_mean.shape != expected_shape or old_std.shape != expected_shape:
                raise ValueError("initial normalization shape does not match model input")
            if (not np.isfinite(old_mean).all() or not np.isfinite(old_std).all()
                    or np.any(old_std <= 0.0)):
                raise ValueError("initial normalization is invalid")
            first_weight = init_state["net.0.weight"].detach().clone()
            first_bias = init_state["net.0.bias"].detach().clone()
            ratio = torch.as_tensor(
                (x_std / old_std).reshape(-1),
                dtype=first_weight.dtype, device=first_weight.device,
            )
            shift = torch.as_tensor(
                ((x_mean - old_mean) / old_std).reshape(-1),
                dtype=first_weight.dtype, device=first_weight.device,
            )
            init_state = dict(init_state)
            init_state["net.0.weight"] = first_weight * ratio.reshape(1, -1)
            init_state["net.0.bias"] = first_bias + first_weight @ shift
        model.load_state_dict(init_state, strict=True)
    learned_pose_uncertainty = None
    if args.learn_pose_uncertainty:
        if args.rot_weight <= 0.0 or args.pos_weight <= 0.0:
            raise ValueError("learned pose uncertainty requires positive rot/pos initial weights")
        if args.pose_uncertainty_lr <= 0.0:
            raise ValueError("--pose-uncertainty-lr must be positive")
        log_var_rot = nn.Parameter(torch.tensor(
            -math.log(args.rot_weight), dtype=torch.float32, device=device))
        log_var_pos = nn.Parameter(torch.tensor(
            -math.log(args.pos_weight), dtype=torch.float32, device=device))
        learned_pose_uncertainty = (log_var_rot, log_var_pos)
        opt = torch.optim.AdamW([
            {"params": model.parameters(), "lr": args.lr, "weight_decay": 1e-4},
            {"params": [log_var_rot, log_var_pos],
             "lr": args.pose_uncertainty_lr, "weight_decay": 0.0},
        ])
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))

    best_val = float("inf")
    history = []
    best_path = args.out_dir / "best_gate_mlp.pt"
    latest_path = args.out_dir / "latest_gate_mlp.pt"

    if args.select_initial_model:
        if args.init_checkpoint is None:
            raise ValueError("--select-initial-model requires --init-checkpoint")
        initial_metrics = evaluate(
            model, val_loader, device, weights, args.gate_mode, loss_scale,
            args.weight_placement, args.gate_preserve_weight,
            args.gate_edge_weight, args.gate_edge_eps, active_gate_mask,
            gate_range_for_model, learned_pose_uncertainty,
        )
        best_val = initial_metrics["loss"]
        initial_row = {
            "epoch": 0,
            "train_loss": None,
            "lr": float(args.lr),
            **{f"val_{key}": value for key, value in initial_metrics.items()
               if not isinstance(value, list)},
        }
        history.append(initial_row)
        torch.save({"model": model.state_dict(), "epoch": 0}, best_path)
        print(json.dumps(initial_row, ensure_ascii=False))

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_total = 0
        for xb, dpost, dgt, sw in train_loader:
            xb = xb.to(device)
            dpost = dpost.to(device)
            dgt = dgt.to(device)
            sw = sw.to(device)
            gate_raw = model(xb)
            gate = expand_gate(gate_raw, args.gate_mode)
            pred = gate * dpost
            normalized_error_sq = ((pred - dgt) / loss_scale) ** 2
            if learned_pose_uncertainty is not None:
                loss, _, _ = homoscedastic_pose_loss(
                    normalized_error_sq, sw, *learned_pose_uncertainty)
            else:
                if args.weight_placement == "inside-square":
                    per_elem = normalized_error_sq * (weights ** 2)
                elif args.weight_placement == "outside-square":
                    per_elem = normalized_error_sq * weights
                else:
                    raise ValueError(f"unknown weight placement: {args.weight_placement}")
                loss = torch.sum(torch.mean(per_elem, dim=1, keepdim=True) * sw) / torch.clamp(torch.sum(sw), min=1e-6)
            if args.gate_preserve_weight > 0.0:
                loss = loss + args.gate_preserve_weight * torch.mean((gate_raw - 1.0) ** 2)
            if args.gate_edge_weight > 0.0:
                loss = loss + args.gate_edge_weight * edge_barrier_loss(
                    gate_raw, gate_range_for_model, active_gate_mask, args.gate_edge_eps)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if learned_pose_uncertainty is not None:
                with torch.no_grad():
                    for value in learned_pose_uncertainty:
                        value.clamp_(args.pose_log_var_min, args.pose_log_var_max)
            bs = xb.shape[0]
            train_loss_sum += float(loss.detach().cpu()) * bs
            train_total += bs
        sched.step()
        val_metrics = evaluate(model, val_loader, device, weights, args.gate_mode,
                               loss_scale,
                               args.weight_placement,
                               args.gate_preserve_weight,
                               args.gate_edge_weight,
                               args.gate_edge_eps,
                               active_gate_mask,
                               gate_range_for_model,
                               learned_pose_uncertainty)
        row = {
            "epoch": epoch,
            "train_loss": train_loss_sum / max(train_total, 1),
            "lr": float(sched.get_last_lr()[0]),
            **{f"val_{k}": v for k, v in val_metrics.items() if not isinstance(v, list)},
        }
        if learned_pose_uncertainty is not None:
            row.update({
                "log_var_rot": float(log_var_rot.detach().cpu()),
                "log_var_pos": float(log_var_pos.detach().cpu()),
                "learned_rot_weight": float(torch.exp(-log_var_rot).detach().cpu()),
                "learned_pos_weight": float(torch.exp(-log_var_pos).detach().cpu()),
            })
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        checkpoint = {"model": model.state_dict(), "epoch": epoch}
        if learned_pose_uncertainty is not None:
            checkpoint["log_var_rot"] = float(log_var_rot.detach().cpu())
            checkpoint["log_var_pos"] = float(log_var_pos.detach().cpu())
        torch.save(checkpoint, latest_path)
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(checkpoint, best_path)

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    if learned_pose_uncertainty is not None:
        with torch.no_grad():
            log_var_rot.copy_(torch.tensor(ckpt["log_var_rot"], device=device))
            log_var_pos.copy_(torch.tensor(ckpt["log_var_pos"], device=device))
    val_metrics = evaluate(model, val_loader, device, weights, args.gate_mode,
                           loss_scale,
                           args.weight_placement,
                           args.gate_preserve_weight,
                           args.gate_edge_weight,
                           args.gate_edge_eps,
                           active_gate_mask,
                           gate_range_for_model,
                           learned_pose_uncertainty)
    test_metrics = None
    if test_loader is not None:
        test_metrics = evaluate(model, test_loader, device, weights, args.gate_mode,
                                loss_scale,
                                args.weight_placement,
                                args.gate_preserve_weight,
                                args.gate_edge_weight,
                                args.gate_edge_eps,
                                active_gate_mask,
                                gate_range_for_model,
                                learned_pose_uncertainty)
    args_dict = {}
    for key, value in vars(args).items():
        args_dict[key] = str(value) if isinstance(value, Path) else value
    summary = {
        "dataset": str(args.dataset),
        "samples": int(len(X)),
        "feature_dim": int(X.shape[1]),
        "gate_mode": args.gate_mode,
        "out_dim": int(out_dim),
        "gate_range_vector": None if gate_ranges is None else gate_ranges.astype(float).tolist(),
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "test_samples": int(len(test_idx)),
        "sequence_counts": {
            split: {
                str(int(value)): int(np.sum(sequence_ids[index] == value))
                for value in np.unique(sequence_ids[index])
            }
            for split, index in (("train", train_idx), ("val", val_idx),
                                 ("test", test_idx))
        },
        "best_epoch": int(ckpt["epoch"]),
        "weight_placement": args.weight_placement,
        "loss_normalization": {
            "mode": args.loss_normalization,
            "statistics_split": args.normalization_stats_split,
            "scale": loss_scale_np.astype(float).tolist(),
            "rot_vector_rms_scale_rad": float(loss_scale_np[0]),
            "pos_vector_rms_scale_m": float(loss_scale_np[3]),
            "vel_vector_rms_scale_mps": float(loss_scale_np[6]),
            "bg_vector_rms_scale": float(loss_scale_np[9]),
            "ba_vector_rms_scale": float(loss_scale_np[12]),
            "grav_vector_rms_scale": float(loss_scale_np[15]),
        },
        "learned_pose_uncertainty": None if learned_pose_uncertainty is None else {
            "log_var_rot": float(log_var_rot.detach().cpu()),
            "log_var_pos": float(log_var_pos.detach().cpu()),
            "rot_weight": float(torch.exp(-log_var_rot).detach().cpu()),
            "pos_weight": float(torch.exp(-log_var_pos).detach().cpu()),
            "pos_to_rot_weight_ratio": float(torch.exp(log_var_rot - log_var_pos).detach().cpu()),
        },
        "val": val_metrics,
        "test": test_metrics,
        "args": args_dict,
    }
    with (args.out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with (args.out_dir / "history.jsonl").open("w", encoding="utf-8") as f:
        for row in history:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    np.savez_compressed(args.out_dir / "normalization.npz", x_mean=x_mean.astype(np.float32), x_std=x_std.astype(np.float32))
    print("saved", best_path)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
