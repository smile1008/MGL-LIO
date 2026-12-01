#!/usr/bin/env python3
"""Fine-tune an SI-LIO gate MLP with a first-order SE(3) window rollout.

The rollout starts with zero error, transports the previous posterior error
through the recorded LiDAR-frame transition Phi, applies SI-LIO's right
boxplus correction, and compares all relative poses in a 20-frame window.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from silio_mlp_train_gate import GateMLP


def skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack((z, -v[..., 2], v[..., 1],
                        v[..., 2], z, -v[..., 0],
                        -v[..., 1], v[..., 0], z), dim=-1).reshape(*v.shape[:-1], 3, 3)


def so3_exp(w):
    theta2 = torch.sum(w * w, dim=-1, keepdim=True)
    theta = torch.sqrt(torch.clamp(theta2, min=1e-16))
    small = theta2 < 1e-8
    safe_theta2 = torch.clamp(theta2, min=1e-16)
    a = torch.where(small, 1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0,
                    torch.sin(theta) / torch.clamp(theta, min=1e-8))
    b = torch.where(small, 0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0,
                    (1.0 - torch.cos(theta)) / safe_theta2)
    W = skew(w)
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand(*w.shape[:-1], 3, 3)
    return eye + a[..., None] * W + b[..., None] * (W @ W)


def so3_log(R):
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = torch.clamp((trace - 1.0) * 0.5, -1.0, 1.0)
    vee = torch.stack((R[..., 2, 1] - R[..., 1, 2],
                       R[..., 0, 2] - R[..., 2, 0],
                       R[..., 1, 0] - R[..., 0, 1]), dim=-1)
    sin_theta = 0.5 * torch.linalg.vector_norm(vee, dim=-1)
    theta = torch.atan2(sin_theta, cos_theta)
    scale = torch.where(sin_theta < 1e-4,
                        0.5 + theta * theta / 12.0,
                        theta / (2.0 * torch.clamp(sin_theta, min=1e-8)))
    return scale[..., None] * vee


def so3_left_jacobian(w):
    theta2 = torch.sum(w * w, dim=-1, keepdim=True)
    theta = torch.sqrt(torch.clamp(theta2, min=1e-16))
    small = theta2 < 1e-8
    safe_theta2 = torch.clamp(theta2, min=1e-16)
    b = torch.where(small, 0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0,
                    (1.0 - torch.cos(theta)) / safe_theta2)
    c = torch.where(small, 1.0 / 6.0 - theta2 / 120.0 + theta2 * theta2 / 5040.0,
                    (theta - torch.sin(theta)) /
                    torch.clamp(theta2 * theta, min=1e-16))
    W = skew(w)
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand(*w.shape[:-1], 3, 3)
    return eye + b[..., None] * W + c[..., None] * (W @ W)


def quat_to_rot(q):
    q = q / torch.clamp(torch.linalg.vector_norm(q, dim=-1, keepdim=True), min=1e-12)
    x, y, z, w = q.unbind(-1)
    return torch.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w),
        2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w),
        2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y),
    ), dim=-1).reshape(*q.shape[:-1], 3, 3)


class WindowDataset(Dataset):
    def __init__(self, x, dx, phi, measurement_transition, prior, gt,
                 frame_ids, segment_ids, begin, end, window, stride):
        self.x = torch.from_numpy(x)
        self.dx = torch.from_numpy(dx)
        self.phi = torch.from_numpy(phi)
        self.measurement_transition = torch.from_numpy(measurement_transition)
        self.prior = torch.from_numpy(prior)
        self.gt = torch.from_numpy(gt)
        candidates = np.arange(begin, end - window + 1, stride, dtype=np.int64)
        self.starts = np.asarray(
            [
                s for s in candidates
                if np.all(np.diff(frame_ids[s:s + window]) == 1)
                and np.all(segment_ids[s:s + window] == segment_ids[s])
            ],
            dtype=np.int64,
        )
        self.window = window

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        s = int(self.starts[index]); e = s + self.window
        return (self.x[s:e], self.dx[s:e], self.phi[s:e],
                self.measurement_transition[s:e], self.prior[s:e], self.gt[s:e])


def rollout(gate, dx, phi, measurement_transition, prior, gt):
    """Propagate IMU and measurement feedback in SI-LIO's invariant tangent."""
    batch, window, _ = dx.shape
    R_prior = quat_to_rot(prior[..., :4])
    R_gt = quat_to_rot(gt[..., :4])
    vectors_prior = prior[..., 4:19]
    vectors_gt = gt[..., 4:19]
    # Phi belongs to the extended-group left perturbation convention:
    # X_actual = Exp(error_left) X_nominal.
    error_left = torch.zeros(batch, 18, dtype=dx.dtype, device=dx.device)
    pred_R, pred_p = [], []
    for k in range(window):
        if k:
            error_left = torch.bmm(phi[:, k], error_left.unsqueeze(-1)).squeeze(-1)
        prior_error = error_left
        correction = gate[:, k] * dx[:, k]
        nominal_post_R = R_prior[:, k] @ so3_exp(correction[:, :3])
        nominal_post_vectors = vectors_prior[:, k] + correction[:, 3:18]

        # Zero-prior-error correction mismatch, expressed as a left group log.
        correction_error_R = nominal_post_R @ R_gt[:, k].transpose(-1, -2)
        correction_error_rot = so3_log(correction_error_R)
        correction_error_V = so3_left_jacobian(correction_error_rot)
        group_columns = (nominal_post_vectors.reshape(batch, 5, 3) -
                         (correction_error_R[:, None] @
                          vectors_gt[:, k].reshape(batch, 5, 3).unsqueeze(-1)).squeeze(-1))
        correction_error_rho = torch.linalg.solve(
            correction_error_V[:, None].expand(-1, 5, -1, -1), group_columns.unsqueeze(-1)
        ).squeeze(-1).reshape(batch, 15)
        correction_error = torch.cat((correction_error_rot, correction_error_rho), dim=-1)

        # The LiDAR update feeds back prior error through I-KH. The gate's
        # zero-error correction mismatch is then added in the posterior tangent.
        error_left = (torch.bmm(measurement_transition[:, k],
                                prior_error.unsqueeze(-1)).squeeze(-1) +
                      correction_error)

        # Recover the predicted posterior state from Exp(error_left) X_gt for
        # the exact relative-pose loss.
        left_R = so3_exp(error_left[:, :3])
        left_V = so3_left_jacobian(error_left[:, :3])
        post_R = left_R @ R_gt[:, k]
        left_rho = error_left[:, 3:18].reshape(batch, 5, 3)
        translated = (left_V[:, None] @ left_rho.unsqueeze(-1)).squeeze(-1).reshape(batch, 15)
        rotated_gt = (left_R[:, None] @
                      vectors_gt[:, k].reshape(batch, 5, 3).unsqueeze(-1)).squeeze(-1).reshape(batch, 15)
        post_vectors = rotated_gt + translated
        pred_R.append(post_R)
        pred_p.append(post_vectors[:, :3])
    return torch.stack(pred_R, dim=1), torch.stack(pred_p, dim=1), error_left


def pose_errors(pred_R, pred_p, gt):
    gt_R = quat_to_rot(gt[..., :4]); gt_p = gt[..., 4:7]
    pred_R0_t = pred_R[:, 0].transpose(-1, -2)
    gt_R0_t = gt_R[:, 0].transpose(-1, -2)
    rel_pred_R = pred_R0_t[:, None] @ pred_R
    rel_gt_R = gt_R0_t[:, None] @ gt_R
    rel_pred_p = (pred_R0_t[:, None] @ (pred_p - pred_p[:, :1]).unsqueeze(-1)).squeeze(-1)
    rel_gt_p = (gt_R0_t[:, None] @ (gt_p - gt_p[:, :1]).unsqueeze(-1)).squeeze(-1)
    traj_rot = so3_log(rel_gt_R.transpose(-1, -2) @ rel_pred_R)
    traj_pos = rel_pred_p - rel_gt_p

    step_pred_R = pred_R[:, :-1].transpose(-1, -2) @ pred_R[:, 1:]
    step_gt_R = gt_R[:, :-1].transpose(-1, -2) @ gt_R[:, 1:]
    step_rot = so3_log(step_gt_R.transpose(-1, -2) @ step_pred_R)
    step_pred_p = (pred_R[:, :-1].transpose(-1, -2) @
                   (pred_p[:, 1:] - pred_p[:, :-1]).unsqueeze(-1)).squeeze(-1)
    step_gt_p = (gt_R[:, :-1].transpose(-1, -2) @
                 (gt_p[:, 1:] - gt_p[:, :-1]).unsqueeze(-1)).squeeze(-1)
    return traj_rot[:, 1:], traj_pos[:, 1:], step_rot, step_pred_p - step_gt_p


def compute_loss(model, reference, batch, args):
    xb, dx, phi, measurement_transition, prior, gt = batch
    B, W, D = xb.shape
    gate = model(xb.reshape(B * W, D)).reshape(B, W, 18)
    with torch.no_grad():
        ref_gate = reference(xb.reshape(B * W, D)).reshape(B, W, 18)
    pred_R, pred_p, _ = rollout(gate, dx, phi, measurement_transition, prior, gt)
    tr, tp, sr, sp = pose_errors(pred_R, pred_p, gt)
    per_pose = args.rot_weight * torch.sum(tr * tr, -1) + args.pos_weight * torch.sum(tp * tp, -1)
    trajectory = per_pose.mean()
    endpoint = per_pose[:, -1].mean()
    step = (args.rot_weight * torch.sum(sr * sr, -1) +
            args.pos_weight * torch.sum(sp * sp, -1)).mean()
    preserve = torch.mean((gate - ref_gate) ** 2)
    total = trajectory + args.endpoint_weight * endpoint + args.step_weight * step + args.gate_preserve_weight * preserve
    return total, trajectory, endpoint, step, preserve, gate


@torch.no_grad()
def evaluate(model, reference, loader, device, args):
    model.eval(); sums = np.zeros(5); n = 0; gate_sum = np.zeros(18); frames = 0
    for batch in loader:
        batch = tuple(v.to(device) for v in batch)
        values = compute_loss(model, reference, batch, args)
        B, W = batch[0].shape[:2]
        for i in range(5): sums[i] += float(values[i].cpu()) * B
        g = values[5].cpu().numpy().reshape(-1, 18)
        gate_sum += g.sum(0); frames += len(g); n += B
    names = ("loss", "trajectory", "endpoint", "step", "gate_preserve")
    result = {name: float(sums[i] / max(n, 1)) for i, name in enumerate(names)}
    result.update(windows=int(n), gate_mean=(gate_sum / max(frames, 1)).tolist())
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--initial-checkpoint", type=Path, required=True)
    p.add_argument("--normalization", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--window", type=int, default=20)
    p.add_argument("--train-stride", type=int, default=5)
    p.add_argument("--eval-stride", type=int, default=10)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--gate-range", type=float, default=0.5)
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--rot-weight", type=float, default=3.0)
    p.add_argument("--pos-weight", type=float, default=10.0)
    p.add_argument("--endpoint-weight", type=float, default=2.0)
    p.add_argument("--step-weight", type=float, default=0.2)
    p.add_argument("--gate-preserve-weight", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed); args.out_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(args.dataset, allow_pickle=True)
    required = ("X", "dx_post", "phi_from_prev", "measurement_transition",
                "x_prior_state", "x_gt_state", "frame_ids")
    missing = [k for k in required if k not in d]
    if missing: raise RuntimeError(f"dataset is missing {missing}")
    norm = np.load(args.normalization)
    x = (d["X"].astype(np.float32) - norm["x_mean"].astype(np.float32)) / norm["x_std"].astype(np.float32)
    arrays = [x, d["dx_post"].astype(np.float32), d["phi_from_prev"].astype(np.float32),
              d["measurement_transition"].astype(np.float32),
              d["x_prior_state"].astype(np.float32), d["x_gt_state"].astype(np.float32)]
    ids = d["frame_ids"].astype(np.int64)
    if "segment_ids" in d:
        segment_ids = d["segment_ids"].astype(np.int64)
    else:
        segment_ids = np.zeros_like(ids)
    count = len(x); te = int(count * args.train_ratio); ve = te + int(count * args.val_ratio)
    def make(begin, end, stride): return WindowDataset(*arrays, ids, segment_ids, begin, end, args.window, stride)
    train, val, test = make(0, te, args.train_stride), make(te, ve, args.eval_stride), make(ve, count, args.eval_stride)
    loaders = [DataLoader(z, batch_size=args.batch_size, shuffle=(i == 0), num_workers=0) for i, z in enumerate((train, val, test))]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.initial_checkpoint, map_location=device)
    model = GateMLP(x.shape[1], args.hidden, args.layers, args.gate_range, 18).to(device); model.load_state_dict(ckpt["model"])
    reference = GateMLP(x.shape[1], args.hidden, args.layers, args.gate_range, 18).to(device); reference.load_state_dict(ckpt["model"]); reference.eval()
    for v in reference.parameters(): v.requires_grad_(False)
    reference_val = evaluate(reference, reference, loaders[1], device, args)
    reference_test = evaluate(reference, reference, loaders[2], device, args)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best_loss = np.inf; best_path = args.out_dir / "best_gate_mlp.pt"; history = []
    for epoch in range(1, args.epochs + 1):
        model.train(); total = 0.0; n = 0
        for batch in loaders[0]:
            batch = tuple(v.to(device) for v in batch); loss = compute_loss(model, reference, batch, args)[0]
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            total += float(loss.detach().cpu()) * batch[0].shape[0]; n += batch[0].shape[0]
        scheduler.step(); vm = evaluate(model, reference, loaders[1], device, args)
        row = {"epoch": epoch, "train_loss": total / max(n, 1), "lr": scheduler.get_last_lr()[0],
               **{f"val_{k}": v for k, v in vm.items() if not isinstance(v, list)}}
        print(json.dumps(row)); history.append(row)
        if vm["loss"] < best_loss:
            best_loss = vm["loss"]; torch.save({"model": model.state_dict(), "epoch": epoch}, best_path)
    best = torch.load(best_path, map_location=device); model.load_state_dict(best["model"])
    summary = {"objective": "first-order Phi transport plus exact SE3 relative trajectory rollout",
               "dataset": str(args.dataset), "samples": count, "best_epoch": int(best["epoch"]),
               "windows": {"train": len(train), "val": len(val), "test": len(test)},
               "reference_val": reference_val, "reference_test": reference_test,
               "val": evaluate(model, reference, loaders[1], device, args),
               "test": evaluate(model, reference, loaders[2], device, args),
               "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out_dir / "history.jsonl").write_text("".join(json.dumps(r) + "\n" for r in history))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
