#!/usr/bin/env python3
"""Fine-tune an SI-LIO gate with a configurable-window relative-pose endpoint loss.

Each frame predicts its own 18-D gate.  Counterfactual deviations from the
recorded ungated reset teacher trajectory are transported with the recorded
Phi and I-KH matrices. The loss compares the predicted and GT relative pose
from the preceding reset anchor to the final frame of the window.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from silio_mlp_train_gate import (
    EqualSequenceSampler,
    GateMLP,
    edge_barrier_loss,
    equal_sequence_subset,
    expand_gate,
)
from silio_mlp_train_gate_se3_window import (
    quat_to_rot,
    so3_exp,
    so3_left_jacobian,
    so3_log,
)


def left_error(actual_R, actual_v, nominal_R, nominal_v):
    """Log(actual * nominal^-1) for the extended rotation/vector group."""
    error_R = actual_R @ nominal_R.transpose(-1, -2)
    error_rot = so3_log(error_R)
    jac = so3_left_jacobian(error_rot)
    columns = (actual_v.reshape(-1, 5, 3) -
               (error_R[:, None] @ nominal_v.reshape(-1, 5, 3).unsqueeze(-1)).squeeze(-1))
    rho = torch.linalg.solve(
        jac[:, None].expand(-1, 5, -1, -1), columns.unsqueeze(-1)
    ).squeeze(-1).reshape(-1, 15)
    return torch.cat((error_rot, rho), dim=-1)


def left_apply(error, nominal_R, nominal_v):
    """Apply an extended-group left perturbation to a nominal state."""
    error_R = so3_exp(error[:, :3])
    jac = so3_left_jacobian(error[:, :3])
    rho = error[:, 3:18].reshape(-1, 5, 3)
    translated = (jac[:, None] @ rho.unsqueeze(-1)).squeeze(-1).reshape(-1, 15)
    rotated = (error_R[:, None] @ nominal_v.reshape(-1, 5, 3).unsqueeze(-1)).squeeze(-1)
    return error_R @ nominal_R, rotated.reshape(-1, 15) + translated


def apply_gate_in_action_frame(gate, dx, prior_R, action_frame):
    """Apply diagonal gates either in stored state axes or prior IMU axes."""
    gated = gate * dx
    if action_frame == "state":
        return gated
    if action_frame != "prior-body":
        raise ValueError(f"unknown gate action frame: {action_frame}")

    # Rotation is already a right-local increment and biases already use IMU
    # axes. Position, velocity, and gravity are stored in world coordinates.
    # Express only the change from identity in body axes so gate==1 remains an
    # exact no-op rather than accumulating R*R^T roundoff.
    gated = gated.clone()
    body_world = prior_R.transpose(-1, -2)
    for begin in (3, 6, 15):
        raw_world = dx[:, begin:begin + 3]
        raw_body = (body_world @ raw_world.unsqueeze(-1)).squeeze(-1)
        body_delta = (gate[:, begin:begin + 3] - 1.0) * raw_body
        gated[:, begin:begin + 3] = raw_world + (
            prior_R @ body_delta.unsqueeze(-1)
        ).squeeze(-1)
    return gated


class ResetBlockDataset(Dataset):
    def __init__(self, x, dx, phi, measurement_transition, prior, gt,
                 frame_ids, segment_ids, reset_after, sequence_ids,
                 begin, end, window=5):
        self.x = torch.from_numpy(x)
        self.dx = torch.from_numpy(dx)
        self.phi = torch.from_numpy(phi)
        self.measurement_transition = torch.from_numpy(measurement_transition)
        self.prior = torch.from_numpy(prior)
        self.gt = torch.from_numpy(gt)
        starts = []
        for s in range(max(1, begin), end - window + 1):
            e = s + window
            if frame_ids[s] != frame_ids[s - 1] + 1:
                continue
            if not reset_after[s - 1] or not reset_after[e - 1]:
                continue
            if not np.all(np.diff(frame_ids[s:e]) == 1):
                continue
            if not np.all(segment_ids[s:e] == segment_ids[s]):
                continue
            starts.append(s)
        self.starts = np.asarray(starts, dtype=np.int64)
        self.sequence_ids = np.asarray(sequence_ids, dtype=np.int64)[self.starts]
        self.window = int(window)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        s = int(self.starts[index])
        e = s + self.window
        return (self.x[s:e], self.dx[s:e], self.phi[s:e],
                self.measurement_transition[s:e], self.prior[s:e],
                self.gt[s:e], self.gt[s - 1])


class MultiPhaseResetBlockDataset(Dataset):
    """Independent reset/rollout windows selected from phase-shifted teachers.

    Every source was collected with the same reset interval but a different
    reset phase.  A window is taken only from the source that has a real GT
    reset immediately before its start and another reset at its endpoint.
    This permits overlapping start times without ever reusing a preceding
    window's counterfactual rollout state.
    """

    def __init__(self, sources, lower_start_frame, upper_endpoint_frame,
                 origin_start_frame, window=5, stride=5):
        self.sources = sources
        self.window = int(window)
        starts = {}
        for source_index, source in enumerate(sources):
            frame_ids = source["frame_ids"]
            segment_ids = source["segment_ids"]
            reset_after = source["reset_after"]
            for s in range(1, len(frame_ids) - window + 1):
                e = s + window
                start_frame = int(frame_ids[s])
                if start_frame < lower_start_frame:
                    continue
                if int(frame_ids[e - 1]) > upper_endpoint_frame:
                    continue
                if (start_frame - origin_start_frame) % stride != 0:
                    continue
                if frame_ids[s] != frame_ids[s - 1] + 1:
                    continue
                if not reset_after[s - 1] or not reset_after[e - 1]:
                    continue
                if not np.all(np.diff(frame_ids[s:e]) == 1):
                    continue
                if not np.all(segment_ids[s:e] == segment_ids[s]):
                    continue
                if start_frame in starts:
                    raise RuntimeError(
                        f"duplicate independently reset window at frame {start_frame}"
                    )
                starts[start_frame] = (source_index, s)
        self.items = [starts[frame] for frame in sorted(starts)]
        self.start_frames = np.asarray(sorted(starts), dtype=np.int64)
        self.sequence_ids = np.zeros(len(self.items), dtype=np.int64)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        source_index, s = self.items[index]
        source = self.sources[source_index]
        e = s + self.window
        return (
            source["x"][s:e], source["dx"][s:e], source["phi"][s:e],
            source["measurement_transition"][s:e], source["prior"][s:e],
            source["gt"][s:e], source["gt"][s - 1],
        )


def rollout_relative_endpoint(gate, dx, phi, measurement_transition, prior, gt, anchor,
                              gate_action_frame="state"):
    """First-order counterfactual rollout around the recorded ungated branch."""
    batch, window, _ = dx.shape
    prior_R = quat_to_rot(prior[..., :4])
    prior_v = prior[..., 4:19]
    gt_R = quat_to_rot(gt[..., :4])
    gt_p = gt[..., 4:7]
    gt_vel = gt[..., 7:10]
    anchor_R = quat_to_rot(anchor[..., :4])
    anchor_p = anchor[..., 4:7]

    delta_post = torch.zeros(batch, 18, dtype=dx.dtype, device=dx.device)
    pred_R = None
    pred_v = None
    for k in range(window):
        if k == 0:
            delta_prior = torch.zeros_like(delta_post)
        else:
            delta_prior = torch.bmm(phi[:, k], delta_post.unsqueeze(-1)).squeeze(-1)

        raw_R = prior_R[:, k] @ so3_exp(dx[:, k, :3])
        raw_v = prior_v[:, k] + dx[:, k, 3:18]
        gated_dx = apply_gate_in_action_frame(
            gate[:, k], dx[:, k], prior_R[:, k], gate_action_frame)
        zero_prior_gated_R = prior_R[:, k] @ so3_exp(gated_dx[:, :3])
        zero_prior_gated_v = prior_v[:, k] + gated_dx[:, 3:18]

        gate_intervention = left_error(
            zero_prior_gated_R, zero_prior_gated_v, raw_R, raw_v)
        delta_post = (
            torch.bmm(measurement_transition[:, k], delta_prior.unsqueeze(-1)).squeeze(-1)
            + gate_intervention
        )
        pred_R, pred_v = left_apply(delta_post, raw_R, raw_v)

    rel_pred_R = anchor_R.transpose(-1, -2) @ pred_R
    rel_gt_R = anchor_R.transpose(-1, -2) @ gt_R[:, -1]
    rot_error = so3_log(rel_gt_R.transpose(-1, -2) @ rel_pred_R)
    rel_pred_p = (anchor_R.transpose(-1, -2) @
                  (pred_v[:, :3] - anchor_p).unsqueeze(-1)).squeeze(-1)
    rel_gt_p = (anchor_R.transpose(-1, -2) @
                (gt_p[:, -1] - anchor_p).unsqueeze(-1)).squeeze(-1)
    rel_pred_vel = (anchor_R.transpose(-1, -2) @
                    pred_v[:, 3:6].unsqueeze(-1)).squeeze(-1)
    rel_gt_vel = (anchor_R.transpose(-1, -2) @
                  gt_vel[:, -1].unsqueeze(-1)).squeeze(-1)
    return rot_error, rel_pred_p - rel_gt_p, rel_pred_vel - rel_gt_vel


def losses(model, batch, args, gate_override=None):
    xb, dx, phi, measurement_transition, prior, gt, anchor = batch
    batch_size, window, dim = xb.shape
    if gate_override == "identity":
        gate_raw = torch.ones(
            batch_size, window, args.gate_out_dim,
            dtype=xb.dtype, device=xb.device)
    else:
        gate_raw = model(xb.reshape(batch_size * window, dim)).reshape(
            batch_size, window, args.gate_out_dim)
    gate = expand_gate(
        gate_raw.reshape(batch_size * window, args.gate_out_dim),
        args.gate_mode,
    ).reshape(batch_size, window, 18)
    rot_error, pos_error, vel_error = rollout_relative_endpoint(
        gate, dx, phi, measurement_transition, prior, gt, anchor,
        args.gate_action_frame)
    rot_loss = torch.sum(rot_error * rot_error, dim=-1).mean()
    pos_loss = torch.sum(pos_error * pos_error, dim=-1).mean()
    vel_loss = torch.sum(vel_error * vel_error, dim=-1).mean()
    scaled_rot_loss = rot_loss / args.rot_loss_scale_sq
    scaled_pos_loss = pos_loss / args.pos_loss_scale_sq
    scaled_vel_loss = vel_loss / args.vel_loss_scale_sq
    edge = edge_barrier_loss(
        gate_raw.reshape(-1, args.gate_out_dim),
        args.gate_range, None, args.gate_edge_eps)
    preserve = torch.mean((gate_raw - 1.0) ** 2)
    total = (args.rot_weight * scaled_rot_loss + args.pos_weight * scaled_pos_loss +
             args.vel_weight * scaled_vel_loss +
             args.gate_edge_weight * edge + args.gate_preserve_weight * preserve)
    return (total, rot_loss, pos_loss, vel_loss, edge, preserve,
            rot_error, pos_error, vel_error, gate_raw)


@torch.no_grad()
def evaluate(model, loader, device, args, gate_override=None):
    model.eval()
    sums = np.zeros(6, dtype=np.float64)
    gate_sum = np.zeros(args.gate_out_dim, dtype=np.float64)
    rot_sq = pos_sq = vel_sq = 0.0
    windows = frames = 0
    for batch in loader:
        batch = tuple(value.to(device) for value in batch)
        out = losses(model, batch, args, gate_override=gate_override)
        count = batch[0].shape[0]
        for i in range(6):
            sums[i] += float(out[i].cpu()) * count
        rot_sq += float(torch.sum(out[6] * out[6]).cpu())
        pos_sq += float(torch.sum(out[7] * out[7]).cpu())
        vel_sq += float(torch.sum(out[8] * out[8]).cpu())
        flat_gate = out[9].reshape(-1, args.gate_out_dim).cpu().numpy()
        gate_sum += flat_gate.sum(axis=0)
        frames += len(flat_gate)
        windows += count
    names = ("loss", "rot_loss", "pos_loss", "vel_loss", "edge", "preserve")
    result = {name: float(sums[i] / max(windows, 1)) for i, name in enumerate(names)}
    result.update(
        windows=int(windows),
        endpoint_rot_component_rmse_rad=float(np.sqrt(rot_sq / max(3 * windows, 1))),
        endpoint_pos_component_rmse_m=float(np.sqrt(pos_sq / max(3 * windows, 1))),
        endpoint_vel_component_rmse_mps=float(np.sqrt(vel_sq / max(3 * windows, 1))),
        gate_mean=(gate_sum / max(frames, 1)).tolist(),
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--phase-datasets", type=Path, nargs="*", default=(),
        help=(
            "Optional phase-shifted reset-teacher datasets. When supplied, "
            "independently reset windows are selected across these sources."
        ),
    )
    parser.add_argument("--initial-checkpoint", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument(
        "--window-stride", type=int, default=5,
        help="Start-frame stride for independently reset phase windows.",
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--gate-range", type=float, default=0.5)
    parser.add_argument(
        "--gate-mode", choices=("state18", "pose6"), default="state18",
        help=(
            "pose6 predicts component-wise rotation xyz and position xyz "
            "gates; velocity, biases, and gravity remain exactly identity."
        ),
    )
    parser.add_argument(
        "--gate-action-frame",
        choices=("state", "prior-body"),
        default="state",
        help=(
            "prior-body applies position, velocity, and gravity gate axes in "
            "the recorded prior IMU frame while leaving the 436D input unchanged."
        ),
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--rot-weight", type=float, default=3.0)
    parser.add_argument("--pos-weight", type=float, default=11.0)
    parser.add_argument("--vel-weight", type=float, default=0.0)
    parser.add_argument("--gate-edge-weight", type=float, default=1e-4)
    parser.add_argument("--gate-edge-eps", type=float, default=0.02)
    parser.add_argument("--gate-preserve-weight", type=float, default=0.0)
    parser.add_argument(
        "--loss-normalization",
        choices=("none", "identity-val-rms"),
        default="none",
        help=(
            "When identity-val-rms is selected, divide endpoint rotation and "
            "position squared losses by the validation identity-gate squared "
            "vector RMS before applying rot/pos weights."
        ),
    )
    parser.add_argument("--rot-loss-scale-sq", type=float, default=1.0)
    parser.add_argument("--pos-loss-scale-sq", type=float, default=1.0)
    parser.add_argument("--vel-loss-scale-sq", type=float, default=1.0)
    parser.add_argument(
        "--fixed-loss-scales", action="store_true",
        help=(
            "Keep the explicitly supplied loss scale squares instead of "
            "re-estimating them from this stride's validation windows."
        ),
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--balance-sequences", action="store_true",
        help="Give every sequence_id exactly equal sampling weight in every split.",
    )
    parser.add_argument(
        "--save-epochs",
        type=str,
        default="",
        help="Optional comma-separated epoch numbers whose checkpoints are retained.",
    )
    args = parser.parse_args()
    args.gate_out_dim = 6 if args.gate_mode == "pose6" else 18
    if (args.rot_loss_scale_sq <= 0.0 or args.pos_loss_scale_sq <= 0.0 or
            args.vel_loss_scale_sq <= 0.0):
        raise ValueError("loss scale squares must be positive")
    if args.window_stride < 1 or args.window_stride > args.window:
        raise ValueError("window stride must be in [1, window]")
    save_epochs = {
        int(value.strip()) for value in args.save_epochs.split(",") if value.strip()
    }
    invalid_save_epochs = sorted(
        epoch for epoch in save_epochs if epoch < 1 or epoch > args.epochs
    )
    if invalid_save_epochs:
        raise ValueError(
            f"save epochs outside [1, {args.epochs}]: {invalid_save_epochs}"
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(args.dataset, allow_pickle=True)
    required = ("X", "dx_post", "phi_from_prev", "measurement_transition",
                "x_prior_state", "x_gt_state", "frame_ids", "segment_ids",
                "reset_after_frame")
    missing = [name for name in required if name not in data]
    if missing:
        raise RuntimeError(f"dataset is missing {missing}")

    norm = np.load(args.normalization)
    x_mean = norm["x_mean"].astype(np.float32)
    x_std = norm["x_std"].astype(np.float32)
    x = ((data["X"].astype(np.float32) - x_mean) / x_std)
    arrays = (
        x,
        data["dx_post"].astype(np.float32),
        data["phi_from_prev"].astype(np.float32),
        data["measurement_transition"].astype(np.float32),
        data["x_prior_state"].astype(np.float32),
        data["x_gt_state"].astype(np.float32),
    )
    frame_ids = data["frame_ids"].astype(np.int64)
    segment_ids = data["segment_ids"].astype(np.int64)
    sequence_ids = (data["sequence_ids"].astype(np.int64)
                    if "sequence_ids" in data else np.zeros(len(x), dtype=np.int64))
    if args.balance_sequences and len(np.unique(sequence_ids)) < 2:
        raise RuntimeError("--balance-sequences requires at least two sequence_ids")
    reset_after = data["reset_after_frame"].astype(bool)
    count = len(x)
    train_end = int(count * args.train_ratio)
    val_end = train_end + int(count * args.val_ratio)

    phase_row_counts = [count]
    if args.phase_datasets:
        sources = []
        for path in args.phase_datasets:
            phase = np.load(path, allow_pickle=True)
            phase_missing = [name for name in required if name not in phase]
            if phase_missing:
                raise RuntimeError(f"phase dataset {path} is missing {phase_missing}")
            phase_x = ((phase["X"].astype(np.float32) - x_mean) / x_std)
            phase_source = {
                "x": torch.from_numpy(phase_x),
                "dx": torch.from_numpy(phase["dx_post"].astype(np.float32)),
                "phi": torch.from_numpy(phase["phi_from_prev"].astype(np.float32)),
                "measurement_transition": torch.from_numpy(
                    phase["measurement_transition"].astype(np.float32)
                ),
                "prior": torch.from_numpy(phase["x_prior_state"].astype(np.float32)),
                "gt": torch.from_numpy(phase["x_gt_state"].astype(np.float32)),
                "frame_ids": phase["frame_ids"].astype(np.int64),
                "segment_ids": phase["segment_ids"].astype(np.int64),
                "reset_after": phase["reset_after_frame"].astype(bool),
            }
            sources.append(phase_source)
        phase_row_counts = [len(source["frame_ids"]) for source in sources]
        # The historical non-overlapping W5 windows begin at frame 6. Derive
        # this origin from the phase-0 source rather than hard-coding it.
        phase_zero = sources[0]
        eligible = []
        for s in range(1, len(phase_zero["frame_ids"]) - args.window + 1):
            e = s + args.window
            if (phase_zero["reset_after"][s - 1] and
                    phase_zero["reset_after"][e - 1] and
                    np.all(np.diff(phase_zero["frame_ids"][s:e]) == 1) and
                    np.all(phase_zero["segment_ids"][s:e] ==
                           phase_zero["segment_ids"][s])):
                eligible.append(int(phase_zero["frame_ids"][s]))
        if not eligible:
            raise RuntimeError("phase-0 dataset has no valid reset windows")
        origin_start_frame = eligible[0]

        def make(begin, end):
            return MultiPhaseResetBlockDataset(
                sources,
                int(frame_ids[begin]),
                int(frame_ids[end - 1]),
                origin_start_frame,
                args.window,
                args.window_stride,
            )
    else:
        def make(begin, end):
            return ResetBlockDataset(
                *arrays, frame_ids, segment_ids, reset_after, sequence_ids,
                begin, end, args.window)

    datasets = (make(0, train_end), make(train_end, val_end), make(val_end, count))
    loaders = []
    for index, dataset in enumerate(datasets):
        if not args.balance_sequences:
            loader = DataLoader(dataset, batch_size=args.batch_size,
                                shuffle=(index == 0), num_workers=0)
        elif index == 0:
            loader = DataLoader(
                dataset, batch_size=args.batch_size,
                sampler=EqualSequenceSampler(dataset.sequence_ids, args.seed),
                num_workers=0)
        else:
            subset = Subset(
                dataset, equal_sequence_subset(dataset.sequence_ids, args.seed))
            loader = DataLoader(subset, batch_size=args.batch_size,
                                shuffle=False, num_workers=0)
        loaders.append(loader)
    loaders = tuple(loaders)
    if min(len(dataset) for dataset in datasets) == 0:
        raise RuntimeError(f"empty split: {[len(dataset) for dataset in datasets]}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.initial_checkpoint, map_location=device)
    model = GateMLP(
        x.shape[1], args.hidden, args.layers,
        args.gate_range, args.gate_out_dim).to(device)
    model.load_state_dict(checkpoint["model"])

    raw_identity_val = evaluate(model, loaders[1], device, args, gate_override="identity")
    raw_identity_test = evaluate(model, loaders[2], device, args, gate_override="identity")
    if args.loss_normalization == "identity-val-rms" and not args.fixed_loss_scales:
        args.rot_loss_scale_sq = max(raw_identity_val["rot_loss"], 1e-12)
        args.pos_loss_scale_sq = max(raw_identity_val["pos_loss"], 1e-12)
        args.vel_loss_scale_sq = max(raw_identity_val["vel_loss"], 1e-12)

    identity_val = evaluate(model, loaders[1], device, args, gate_override="identity")
    identity_test = evaluate(model, loaders[2], device, args, gate_override="identity")
    initial_val = evaluate(model, loaders[1], device, args)
    initial_test = evaluate(model, loaders[2], device, args)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_loss = np.inf
    best_path = args.out_dir / "best_gate_mlp.pt"
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        windows = 0
        for batch in loaders[0]:
            batch = tuple(value.to(device) for value in batch)
            loss = losses(model, batch, args)[0]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            count_batch = batch[0].shape[0]
            total += float(loss.detach().cpu()) * count_batch
            windows += count_batch
        scheduler.step()
        val = evaluate(model, loaders[1], device, args)
        row = {
            "epoch": epoch,
            "train_loss": total / max(windows, 1),
            "lr": scheduler.get_last_lr()[0],
            **{f"val_{key}": value for key, value in val.items() if not isinstance(value, list)},
        }
        print(json.dumps(row))
        history.append(row)
        if epoch in save_epochs:
            torch.save(
                {"model": model.state_dict(), "epoch": epoch},
                args.out_dir / f"epoch_{epoch:03d}_gate_mlp.pt",
            )
        if val["loss"] < best_loss:
            best_loss = val["loss"]
            torch.save({"model": model.state_dict(), "epoch": epoch}, best_path)

    best = torch.load(best_path, map_location=device)
    model.load_state_dict(best["model"])
    summary = {
        "objective": (
            f"{args.window}-frame first-order rollout; endpoint relative pose "
            "from preceding GT reset anchor"
        ),
        "gate_schedule": (
            "one feature-conditioned 18-D gate per frame; shared MLP; "
            f"{args.window} gates may differ"
        ),
        "gate_action_frame": args.gate_action_frame,
        "gate_mode": args.gate_mode,
        "out_dim": args.gate_out_dim,
        "approximation": (
            "future features, correspondences, map, H and K remain those "
            "recorded by the ungated reset teacher"
        ),
        "dataset": str(args.dataset),
        "samples": count,
        "teacher_phase_datasets": [str(path) for path in args.phase_datasets],
        "teacher_phase_row_counts": phase_row_counts,
        "window_stride": args.window_stride,
        "independent_window_initialization": bool(args.phase_datasets),
        "best_epoch": int(best["epoch"]),
        "saved_epochs": sorted(save_epochs),
        "windows": {name: len(dataset) for name, dataset in zip(("train", "val", "test"), datasets)},
        "window_sequence_counts": {
            split: {
                str(int(value)): int(np.sum(dataset.sequence_ids == value))
                for value in np.unique(dataset.sequence_ids)
            }
            for split, dataset in zip(("train", "val", "test"), datasets)
        },
        "loss_normalization": {
            "mode": args.loss_normalization,
            "rot_loss_scale_sq": args.rot_loss_scale_sq,
            "pos_loss_scale_sq": args.pos_loss_scale_sq,
            "vel_loss_scale_sq": args.vel_loss_scale_sq,
            "rot_vector_rms_scale_rad": float(np.sqrt(args.rot_loss_scale_sq)),
            "pos_vector_rms_scale_m": float(np.sqrt(args.pos_loss_scale_sq)),
            "vel_vector_rms_scale_mps": float(np.sqrt(args.vel_loss_scale_sq)),
            "raw_identity_val": raw_identity_val,
            "raw_identity_test": raw_identity_test,
        },
        "identity_val": identity_val,
        "identity_test": identity_test,
        "initial_val": initial_val,
        "initial_test": initial_test,
        "val": evaluate(model, loaders[1], device, args),
        "test": evaluate(model, loaders[2], device, args),
        "args": {
            key: (
                str(value) if isinstance(value, Path) else
                [str(item) if isinstance(item, Path) else item for item in value]
                if isinstance(value, (list, tuple)) else value
            )
            for key, value in vars(args).items()
        },
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out_dir / "history.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in history))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
