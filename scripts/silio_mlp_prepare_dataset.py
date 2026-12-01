#!/usr/bin/env python3
"""Convert SI-LIO JSONL training samples into fixed-size NumPy arrays.

The SI-LIO teacher logger writes one JSON object per LiDAR update.
This script extracts fixed-dimensional features for the first MLP prototype:

  input X:
    - x_prior: quat_xyzw, pos, vel, bg, ba, grav
    - P_prior upper triangle and log diagonal
    - HTH_per_feature upper triangle
    - HTh_per_feature
    - residual statistics and log/effective point count
    - dx_post = boxminus(x_post, x_prior)
    - Kh_original

  targets:
    - dx_gt = boxminus(x_gt, x_prior)
    - dx_post baseline update

The network can then learn gate_18 such that gate * dx_post approaches dx_gt.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np


STATE_BLOCKS = ("rot", "pos", "vel", "bg", "ba", "grav")


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12 or not np.isfinite(n):
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / n


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def quat_log(q_xyzw: np.ndarray) -> np.ndarray:
    q = quat_normalize(q_xyzw)
    if q[3] < 0.0:
        q = -q
    v = q[:3]
    w = float(np.clip(q[3], -1.0, 1.0))
    nv = float(np.linalg.norm(v))
    if nv < 1e-12:
        return 2.0 * v
    angle = 2.0 * math.atan2(nv, w)
    return angle * v / nv


def state_quat(s: Dict) -> np.ndarray:
    if "quat_xyzw" in s:
        return quat_normalize(np.asarray(s["quat_xyzw"], dtype=np.float64))
    # Fallback if old logs only contain row-major rotation matrix.
    R = np.asarray(s["rot"], dtype=np.float64).reshape(3, 3)
    tr = float(np.trace(R))
    if tr > 0.0:
        r = math.sqrt(1.0 + tr)
        w = 0.5 * r
        r = 0.5 / r
        x = (R[2, 1] - R[1, 2]) * r
        y = (R[0, 2] - R[2, 0]) * r
        z = (R[1, 0] - R[0, 1]) * r
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            r = math.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 1e-12))
            x = 0.5 * r
            r = 0.5 / r
            y = (R[0, 1] + R[1, 0]) * r
            z = (R[0, 2] + R[2, 0]) * r
            w = (R[2, 1] - R[1, 2]) * r
        elif i == 1:
            r = math.sqrt(max(1.0 - R[0, 0] + R[1, 1] - R[2, 2], 1e-12))
            y = 0.5 * r
            r = 0.5 / r
            x = (R[0, 1] + R[1, 0]) * r
            z = (R[1, 2] + R[2, 1]) * r
            w = (R[0, 2] - R[2, 0]) * r
        else:
            r = math.sqrt(max(1.0 - R[0, 0] - R[1, 1] + R[2, 2], 1e-12))
            z = 0.5 * r
            r = 0.5 / r
            x = (R[0, 2] + R[2, 0]) * r
            y = (R[1, 2] + R[2, 1]) * r
            w = (R[1, 0] - R[0, 1]) * r
    return quat_normalize(np.array([x, y, z, w], dtype=np.float64))


def quat_from_rot(R: np.ndarray) -> np.ndarray:
    tr = float(np.trace(R))
    if tr > 0.0:
        r = math.sqrt(1.0 + tr)
        w = 0.5 * r
        r = 0.5 / r
        x = (R[2, 1] - R[1, 2]) * r
        y = (R[0, 2] - R[2, 0]) * r
        z = (R[1, 0] - R[0, 1]) * r
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            r = math.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 1e-12))
            x = 0.5 * r
            r = 0.5 / r
            y = (R[0, 1] + R[1, 0]) * r
            z = (R[0, 2] + R[2, 0]) * r
            w = (R[2, 1] - R[1, 2]) * r
        elif i == 1:
            r = math.sqrt(max(1.0 - R[0, 0] + R[1, 1] - R[2, 2], 1e-12))
            y = 0.5 * r
            r = 0.5 / r
            x = (R[0, 1] + R[1, 0]) * r
            z = (R[1, 2] + R[2, 1]) * r
            w = (R[0, 2] - R[2, 0]) * r
        else:
            r = math.sqrt(max(1.0 - R[0, 0] - R[1, 1] + R[2, 2], 1e-12))
            z = 0.5 * r
            r = 0.5 / r
            x = (R[0, 2] + R[2, 0]) * r
            y = (R[1, 2] + R[2, 1]) * r
            w = (R[1, 0] - R[0, 1]) * r
    return quat_normalize(np.array([x, y, z, w], dtype=np.float64))


def quat_to_rot_np(q_xyzw: np.ndarray) -> np.ndarray:
    q = quat_normalize(q_xyzw)
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def load_tum(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.loadtxt(path, dtype=np.float64)
    if data.ndim == 1:
        data = data[None]
    return data[:, 0], data[:, 1:4], data[:, 4:8]


def match_positions(src_t: np.ndarray, src_p: np.ndarray,
                    dst_t: np.ndarray, dst_p: np.ndarray,
                    max_dt: float) -> Tuple[np.ndarray, np.ndarray]:
    src, dst = [], []
    j = 0
    for i, t in enumerate(src_t):
        while j + 1 < len(dst_t) and abs(dst_t[j + 1] - t) <= abs(dst_t[j] - t):
            j += 1
        if abs(dst_t[j] - t) <= max_dt:
            src.append(src_p[i])
            dst.append(dst_p[j])
    if len(src) < 3:
        raise RuntimeError("not enough matched poses for SE3 alignment")
    return np.asarray(src), np.asarray(dst)


def solve_se3_align(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    cov = dst_c.T @ src_c / len(src)
    U, _, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    t = dst_mean - R @ src_mean
    return R, t


def transform_state_world(s: Dict, R_align: np.ndarray, t_align: np.ndarray) -> Dict:
    out = copy.deepcopy(s)
    R_s = quat_to_rot_np(state_quat(s))
    R_new = R_align @ R_s
    out["rot"] = R_new.reshape(-1).tolist()
    out["quat_xyzw"] = quat_from_rot(R_new).tolist()
    for key in ("pos", "vel", "grav"):
        if key in out:
            v = np.asarray(out[key], dtype=np.float64)
            out[key] = (R_align @ v + (t_align if key == "pos" else 0.0)).tolist()
    return out


def boxminus(x1: Dict, x2: Dict) -> np.ndarray:
    """Match SI-LIO's 18D boxminus: log(R2^T R1), pos/vel/bias/gravity diffs."""
    q1 = state_quat(x1)
    q2 = state_quat(x2)
    dq = quat_mul(quat_conj(q2), q1)
    out = np.zeros(18, dtype=np.float64)
    out[0:3] = quat_log(dq)
    out[3:6] = np.asarray(x1["pos"], dtype=np.float64) - np.asarray(x2["pos"], dtype=np.float64)
    out[6:9] = np.asarray(x1["vel"], dtype=np.float64) - np.asarray(x2["vel"], dtype=np.float64)
    out[9:12] = np.asarray(x1["bg"], dtype=np.float64) - np.asarray(x2["bg"], dtype=np.float64)
    out[12:15] = np.asarray(x1["ba"], dtype=np.float64) - np.asarray(x2["ba"], dtype=np.float64)
    out[15:18] = np.asarray(x1["grav"], dtype=np.float64) - np.asarray(x2["grav"], dtype=np.float64)
    return out


def mat_data(obj: Dict, rows: int, cols: int) -> np.ndarray:
    data = np.asarray(obj.get("data", []), dtype=np.float64)
    if data.size != rows * cols:
        raise ValueError(f"matrix has {data.size} values, expected {rows * cols}")
    return data.reshape(rows, cols)


def upper_tri(m: np.ndarray) -> np.ndarray:
    idx = np.triu_indices(m.shape[0])
    return m[idx]


def state_features(s: Dict) -> np.ndarray:
    parts = [
        state_quat(s),
        np.asarray(s["pos"], dtype=np.float64),
        np.asarray(s["vel"], dtype=np.float64),
        np.asarray(s["bg"], dtype=np.float64),
        np.asarray(s["ba"], dtype=np.float64),
        np.asarray(s["grav"], dtype=np.float64),
    ]
    return np.concatenate(parts)


def sample_to_arrays(sample: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    x_prior = sample["x_prior"]
    x_post = sample["x_post"]
    x_gt = sample["gt"]["x_gt"]

    P = mat_data(sample["P_prior"], 18, 18)
    P = 0.5 * (P + P.T)
    p_diag = np.clip(np.diag(P), 1e-18, np.inf)

    HTH_pf = mat_data(sample["HTH"]["matrix_per_feature"], 18, 18)
    HTH_pf = 0.5 * (HTH_pf + HTH_pf.T)
    HTh_pf = np.asarray(sample["HTh_per_feature"], dtype=np.float64)

    rs = sample["residual_stats"]
    residual = np.array(
        [
            rs["mean"],
            rs["std"],
            rs["abs_mean"],
            rs["rmse"],
            rs["min"],
            rs["max"],
        ],
        dtype=np.float64,
    )
    m = int(sample["effective_feature_num"])
    dx_post = boxminus(x_post, x_prior)
    dx_gt = boxminus(x_gt, x_prior)
    kh = np.asarray(sample["Kh_original"], dtype=np.float64)

    feat = np.concatenate(
        [
            state_features(x_prior),          # 19
            upper_tri(P),                     # 171
            np.log(p_diag),                   # 18
            np.array([np.trace(P)], dtype=np.float64),
            upper_tri(HTH_pf),                # 171
            HTh_pf,                           # 18
            residual,                         # 6
            np.array([math.log1p(max(m, 0)), float(m)], dtype=np.float64),
            dx_post,                          # 18
            kh,                               # 18
        ]
    )
    return feat, dx_post, dx_gt, float(sample["timestamp"]), m


def build_feature_names() -> List[str]:
    names: List[str] = []
    names += [f"x_prior_quat_{c}" for c in "xyzw"]
    for block in ("pos", "vel", "bg", "ba", "grav"):
        names += [f"x_prior_{block}_{c}" for c in "xyz"]
    for r, c in zip(*np.triu_indices(18)):
        names.append(f"P_prior_ut_{r}_{c}")
    names += [f"log_P_prior_diag_{i}" for i in range(18)]
    names.append("P_prior_trace")
    for r, c in zip(*np.triu_indices(18)):
        names.append(f"HTH_per_feature_ut_{r}_{c}")
    names += [f"HTh_per_feature_{i}" for i in range(18)]
    names += ["h_mean", "h_std", "h_abs_mean", "h_rmse", "h_min", "h_max"]
    names += ["log1p_effective_feature_num", "effective_feature_num"]
    names += [f"dx_post_{i}" for i in range(18)]
    names += [f"Kh_original_{i}" for i in range(18)]
    return names


def iter_samples(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"invalid JSON at line {line_no}") from exc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-gt", action="store_true", default=True)
    parser.add_argument("--max-samples", type=int, default=-1)
    parser.add_argument("--align-gt-to-est-tum", type=Path, default=None)
    parser.add_argument("--align-max-time-diff", type=float, default=0.05)
    parser.add_argument(
        "--allow-missing-transition-metadata",
        action="store_true",
        help=(
            "Allow legacy/current JSON logs without Phi_from_prev by storing an "
            "identity placeholder. Phi_from_prev is passthrough metadata and is "
            "not used to construct the 442-D or 436-D single-frame features."
        ),
    )
    args = parser.parse_args()

    gt_to_est_R = None
    gt_to_est_t = None

    X: List[np.ndarray] = []
    dx_post: List[np.ndarray] = []
    dx_gt: List[np.ndarray] = []
    timestamps: List[float] = []
    effective_points: List[int] = []
    phi_from_prev: List[np.ndarray] = []
    x_prior_state: List[np.ndarray] = []
    x_gt_state: List[np.ndarray] = []
    frame_ids: List[int] = []
    segment_ids: List[int] = []
    reset_after_frame: List[bool] = []
    measurement_transition: List[np.ndarray] = []
    skipped = 0
    segment_id = 0

    raw_samples = list(iter_samples(args.jsonl))
    if args.align_gt_to_est_tum is not None:
        sample_times, sample_pos = [], []
        for sample in raw_samples:
            if args.require_gt and not sample.get("gt", {}).get("valid", False):
                continue
            sample_times.append(float(sample["timestamp"]))
            sample_pos.append(np.asarray(sample["gt"]["x_gt"]["pos"], dtype=np.float64))
        gt_times = np.asarray(sample_times, dtype=np.float64)
        gt_pos = np.asarray(sample_pos, dtype=np.float64)
        est_times, est_pos, _ = load_tum(args.align_gt_to_est_tum)
        src, dst = match_positions(gt_times, gt_pos, est_times, est_pos, args.align_max_time_diff)
        gt_to_est_R, gt_to_est_t = solve_se3_align(src, dst)
        print("gt_to_est_R=", gt_to_est_R.reshape(-1).tolist())
        print("gt_to_est_t=", gt_to_est_t.tolist())

    for sample in raw_samples:
        if args.require_gt and not sample.get("gt", {}).get("valid", False):
            skipped += 1
            continue
        if gt_to_est_R is not None:
            sample = copy.deepcopy(sample)
            sample["gt"]["x_gt"] = transform_state_world(
                sample["gt"]["x_gt"], gt_to_est_R, gt_to_est_t)
            if "teacher_forcing" in sample and "x_forced" in sample["teacher_forcing"]:
                sample["teacher_forcing"]["x_forced"] = transform_state_world(
                    sample["teacher_forcing"]["x_forced"], gt_to_est_R, gt_to_est_t)
        feat, post, gt, t, m = sample_to_arrays(sample)
        if not (np.all(np.isfinite(feat)) and np.all(np.isfinite(post)) and np.all(np.isfinite(gt))):
            skipped += 1
            continue
        X.append(feat.astype(np.float32))
        dx_post.append(post.astype(np.float32))
        dx_gt.append(gt.astype(np.float32))
        timestamps.append(t)
        effective_points.append(m)
        if "Phi_from_prev" in sample:
            phi = mat_data(sample["Phi_from_prev"], 18, 18)
        elif args.allow_missing_transition_metadata:
            phi = np.eye(18, dtype=np.float64)
        else:
            raise KeyError(
                "Phi_from_prev (pass --allow-missing-transition-metadata only "
                "when preparing single-frame features that do not consume Phi)"
            )
        phi_from_prev.append(phi.astype(np.float32))
        x_prior_state.append(state_features(sample["x_prior"]).astype(np.float32))
        x_gt_state.append(state_features(sample["gt"]["x_gt"]).astype(np.float32))
        frame_ids.append(int(sample["frame_id"]))
        applied = bool(sample.get("teacher_forcing", {}).get("applied", False))
        segment_ids.append(segment_id)
        reset_after_frame.append(applied)
        P = mat_data(sample["P_prior"], 18, 18)
        P = 0.5 * (P + P.T)
        HTH = mat_data(sample["HTH"]["matrix"], 18, 18)
        HTH = 0.5 * (HTH + HTH.T)
        identity = np.eye(18, dtype=np.float64)
        try:
            P_inv = np.linalg.solve(P, identity)
            # I-KH in the same information-form update used by SI-LIO.
            A_meas = np.linalg.solve(HTH / float(sample["R"]) + P_inv, P_inv)
        except np.linalg.LinAlgError:
            skipped += 1
            X.pop(); dx_post.pop(); dx_gt.pop(); timestamps.pop(); effective_points.pop()
            phi_from_prev.pop(); x_prior_state.pop(); x_gt_state.pop(); frame_ids.pop()
            segment_ids.pop(); reset_after_frame.pop()
            continue
        measurement_transition.append(A_meas.astype(np.float32))
        if applied:
            segment_id += 1
        if args.max_samples > 0 and len(X) >= args.max_samples:
            break

    if not X:
        raise RuntimeError("no valid samples extracted")

    X_arr = np.vstack(X).astype(np.float32)
    dx_post_arr = np.vstack(dx_post).astype(np.float32)
    dx_gt_arr = np.vstack(dx_gt).astype(np.float32)
    timestamps_arr = np.asarray(timestamps, dtype=np.float64)
    effective_points_arr = np.asarray(effective_points, dtype=np.int32)
    feature_names = np.asarray(build_feature_names(), dtype=object)
    if X_arr.shape[1] != len(feature_names):
        raise RuntimeError(f"feature dimension mismatch: {X_arr.shape[1]} vs {len(feature_names)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        X=X_arr,
        dx_post=dx_post_arr,
        dx_gt=dx_gt_arr,
        timestamps=timestamps_arr,
        effective_points=effective_points_arr,
        phi_from_prev=np.stack(phi_from_prev).astype(np.float32),
        x_prior_state=np.vstack(x_prior_state).astype(np.float32),
        x_gt_state=np.vstack(x_gt_state).astype(np.float32),
        frame_ids=np.asarray(frame_ids, dtype=np.int64),
        segment_ids=np.asarray(segment_ids, dtype=np.int64),
        reset_after_frame=np.asarray(reset_after_frame, dtype=np.bool_),
        measurement_transition=np.stack(measurement_transition).astype(np.float32),
        feature_names=feature_names,
        source_jsonl=str(args.jsonl),
        skipped=np.asarray([skipped], dtype=np.int64),
    )
    print(f"saved {args.out}")
    print(f"samples={X_arr.shape[0]} features={X_arr.shape[1]} skipped={skipped}")
    print(f"baseline_dx_rmse={np.sqrt(np.mean((dx_post_arr - dx_gt_arr) ** 2, axis=0))}")


if __name__ == "__main__":
    main()
