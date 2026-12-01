#!/usr/bin/env python3
"""Build the canonical 436-D SI-LIO gate dataset directly from teacher JSONL.

This is the direct equivalent of the historical two-stage pipeline

    JSONL -> raw 442-D NPZ -> no-absolute-pose P-whitened 436-D NPZ

but it never writes the 442-D intermediate file.  The in-memory float32
rounding point is intentionally retained so that arrays match the historical
two-stage implementation, not merely its mathematical formula.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Dict, List

import numpy as np

import silio_mlp_make_no_abs_pose_pwhiten as pwhiten
import silio_mlp_prepare_dataset as raw


RAW_NAMES = raw.build_feature_names()
RAW_COL = {name: i for i, name in enumerate(RAW_NAMES)}
TRI = np.triu_indices(18)


def raw_row_to_436(raw_row_f32: np.ndarray, dx_post_f32: np.ndarray,
                   body_tangent: bool = False) -> np.ndarray:
    """Apply the historical 442->436 transform without materializing an NPZ."""
    row = np.asarray(raw_row_f32, dtype=np.float64)

    p_indices = [RAW_COL[name] for name in pwhiten.upper_tri_names("P_prior_ut")]
    hth_indices = [
        RAW_COL[name] for name in pwhiten.upper_tri_names("HTH_per_feature_ut")
    ]
    hth_vec_indices = [RAW_COL[f"HTh_per_feature_{i}"] for i in range(18)]

    P = np.zeros((18, 18), dtype=np.float64)
    HTH = np.zeros((18, 18), dtype=np.float64)
    P[TRI] = row[p_indices]
    HTH[TRI] = row[hth_indices]
    P = P + P.T
    HTH = HTH + HTH.T
    diag = np.arange(18)
    P[diag, diag] *= 0.5
    HTH[diag, diag] *= 0.5

    if body_tangent:
        J_batch, R_batch = pwhiten.body_action_left_jacobian(
            row.reshape(1, -1), RAW_COL
        )
        J = J_batch[0]
        R = R_batch[0]
        Rt = R.T
        M = np.linalg.inv(J)
        P = M @ P @ M.T
        P = 0.5 * (P + P.T)
        HTH = J.T @ HTH @ J
        HTH = 0.5 * (HTH + HTH.T)
        HTh = J.T @ row[hth_vec_indices]
    else:
        HTh = row[hth_vec_indices]

    p_diag = np.clip(np.diag(P), 1e-18, None)
    sqrt_p = np.sqrt(p_diag)
    HTH_w = HTH * sqrt_p[:, None] * sqrt_p[None, :]
    HTh_w = HTh * sqrt_p

    parts: List[np.ndarray] = []
    if body_tangent:
        vel = np.asarray([row[RAW_COL[f"x_prior_vel_{c}"]] for c in "xyz"])
        grav = np.asarray([row[RAW_COL[f"x_prior_grav_{c}"]] for c in "xyz"])
        parts.append(Rt @ vel)
        for name in [
            *(f"x_prior_bg_{c}" for c in "xyz"),
            *(f"x_prior_ba_{c}" for c in "xyz"),
        ]:
            parts.append(row[[RAW_COL[name]]])
        parts.append(Rt @ grav)
    else:
        for name in [
            *(f"x_prior_vel_{c}" for c in "xyz"),
            *(f"x_prior_bg_{c}" for c in "xyz"),
            *(f"x_prior_ba_{c}" for c in "xyz"),
            *(f"x_prior_grav_{c}" for c in "xyz"),
        ]:
            parts.append(row[[RAW_COL[name]]])
    parts.extend(
        [
            P[TRI],
            np.log(p_diag),
            np.asarray([np.trace(P)], dtype=np.float64),
            HTH_w[TRI],
            HTh_w,
        ]
    )
    for name in [
        "h_mean",
        "h_std",
        "h_abs_mean",
        "h_rmse",
        "h_min",
        "h_max",
        "log1p_effective_feature_num",
        "effective_feature_num",
    ]:
        parts.append(row[[RAW_COL[name]]])
    feature_post = np.asarray(dx_post_f32, dtype=np.float64).copy()
    feature_kh = row[[RAW_COL[f"Kh_original_{i}"] for i in range(18)]]
    if body_tangent:
        for begin in (3, 6, 15):
            feature_post[begin:begin + 3] = Rt @ feature_post[begin:begin + 3]
        feature_kh = M @ feature_kh
    parts.append(feature_post)
    parts.append(feature_kh)
    parts.append(np.asarray([3.0 if body_tangent else 1.0], dtype=np.float64))

    output = np.concatenate(parts).astype(np.float32)
    if output.shape != (436,):
        raise RuntimeError(f"direct feature dimension is {output.shape}, expected (436,)")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=-1)
    parser.add_argument(
        "--body-tangent", action="store_true",
        help="Build the 436D prior-body input/action representation without a raw 442D file.",
    )
    parser.add_argument("--align-gt-to-est-tum", type=Path, default=None)
    parser.add_argument("--align-max-time-diff", type=float, default=0.05)
    parser.add_argument(
        "--allow-missing-transition-metadata",
        action="store_true",
        help="Store identity Phi for legacy JSONL that lacks Phi_from_prev.",
    )
    parser.add_argument(
        "--drop-first-valid-after-frame-gap",
        action="store_true",
        help=(
            "Drop the first valid sample after a discontinuity in frame_id. "
            "This prevents its transition metadata from spanning an interval "
            "with missing GT; it is needed for FusionPortable GT gaps."
        ),
    )
    args = parser.parse_args()

    # Alignment needs one preliminary pass.  The normal NCLT path streams the
    # 1.7 GB JSONL instead of retaining tens of thousands of parsed dicts.
    samples = None
    gt_to_est_R = None
    gt_to_est_t = None
    if args.align_gt_to_est_tum is not None:
        samples = list(raw.iter_samples(args.jsonl))
        gt_times = []
        gt_positions = []
        for sample in samples:
            if not sample.get("gt", {}).get("valid", False):
                continue
            gt_times.append(float(sample["timestamp"]))
            gt_positions.append(
                np.asarray(sample["gt"]["x_gt"]["pos"], dtype=np.float64)
            )
        est_times, est_positions, _ = raw.load_tum(args.align_gt_to_est_tum)
        src, dst = raw.match_positions(
            np.asarray(gt_times),
            np.asarray(gt_positions),
            est_times,
            est_positions,
            args.align_max_time_diff,
        )
        gt_to_est_R, gt_to_est_t = raw.solve_se3_align(src, dst)
        print("gt_to_est_R=", gt_to_est_R.reshape(-1).tolist())
        print("gt_to_est_t=", gt_to_est_t.tolist())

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
    skipped_after_frame_gap = 0
    segment_id = 0
    previous_valid_frame_id = None

    sample_iter = samples if samples is not None else raw.iter_samples(args.jsonl)
    for sample in sample_iter:
        if not sample.get("gt", {}).get("valid", False):
            skipped += 1
            continue
        current_frame_id = int(sample["frame_id"])
        follows_frame_gap = (
            previous_valid_frame_id is not None
            and current_frame_id != previous_valid_frame_id + 1
        )
        previous_valid_frame_id = current_frame_id
        if args.drop_first_valid_after_frame_gap and follows_frame_gap:
            skipped += 1
            skipped_after_frame_gap += 1
            continue
        if gt_to_est_R is not None:
            sample = copy.deepcopy(sample)
            sample["gt"]["x_gt"] = raw.transform_state_world(
                sample["gt"]["x_gt"], gt_to_est_R, gt_to_est_t
            )
            teacher = sample.get("teacher_forcing", {})
            if "x_forced" in teacher:
                teacher["x_forced"] = raw.transform_state_world(
                    teacher["x_forced"], gt_to_est_R, gt_to_est_t
                )

        feature_442, post, target, timestamp, points = raw.sample_to_arrays(sample)
        feature_442_f32 = feature_442.astype(np.float32)
        post_f32 = post.astype(np.float32)
        target_f32 = target.astype(np.float32)
        feature_436 = raw_row_to_436(
            feature_442_f32, post_f32, body_tangent=args.body_tangent
        )
        if not (
            np.all(np.isfinite(feature_436))
            and np.all(np.isfinite(post_f32))
            and np.all(np.isfinite(target_f32))
        ):
            skipped += 1
            continue

        if "Phi_from_prev" in sample:
            phi = raw.mat_data(sample["Phi_from_prev"], 18, 18)
        elif args.allow_missing_transition_metadata:
            phi = np.eye(18, dtype=np.float64)
        else:
            raise KeyError(
                "Phi_from_prev is missing; pass --allow-missing-transition-metadata "
                "only for single-frame training that does not consume Phi"
            )

        P = raw.mat_data(sample["P_prior"], 18, 18)
        P = 0.5 * (P + P.T)
        HTH = raw.mat_data(sample["HTH"]["matrix"], 18, 18)
        HTH = 0.5 * (HTH + HTH.T)
        identity = np.eye(18, dtype=np.float64)
        try:
            P_inv = np.linalg.solve(P, identity)
            A_meas = np.linalg.solve(
                HTH / float(sample["R"]) + P_inv, P_inv
            )
        except np.linalg.LinAlgError:
            skipped += 1
            continue

        applied = bool(sample.get("teacher_forcing", {}).get("applied", False))
        X.append(feature_436)
        dx_post.append(post_f32)
        dx_gt.append(target_f32)
        timestamps.append(timestamp)
        effective_points.append(points)
        phi_from_prev.append(phi.astype(np.float32))
        x_prior_state.append(raw.state_features(sample["x_prior"]).astype(np.float32))
        x_gt_state.append(raw.state_features(sample["gt"]["x_gt"]).astype(np.float32))
        frame_ids.append(current_frame_id)
        segment_ids.append(segment_id)
        reset_after_frame.append(applied)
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
    feature_names = np.asarray(pwhiten.build_names(), dtype=object)
    if X_arr.shape[1] != len(feature_names):
        raise RuntimeError(
            f"feature dimension mismatch: {X_arr.shape[1]} vs {len(feature_names)}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        X=X_arr,
        feature_names=feature_names,
        feature_mode=np.asarray([
            "no_abs_pose_pwhiten_body_tangent_436" if args.body_tangent
            else "no_abs_pose_pwhiten_436"
        ], dtype=object),
        dx_post=dx_post_arr,
        dx_gt=dx_gt_arr,
        timestamps=np.asarray(timestamps, dtype=np.float64),
        effective_points=np.asarray(effective_points, dtype=np.int32),
        phi_from_prev=np.stack(phi_from_prev).astype(np.float32),
        x_prior_state=np.vstack(x_prior_state).astype(np.float32),
        x_gt_state=np.vstack(x_gt_state).astype(np.float32),
        frame_ids=np.asarray(frame_ids, dtype=np.int64),
        segment_ids=np.asarray(segment_ids, dtype=np.int64),
        reset_after_frame=np.asarray(reset_after_frame, dtype=np.bool_),
        measurement_transition=np.stack(measurement_transition).astype(np.float32),
        source_jsonl=str(args.jsonl),
        skipped=np.asarray([skipped], dtype=np.int64),
    )
    print(f"saved {args.out}")
    print(f"samples={X_arr.shape[0]} features={X_arr.shape[1]} skipped={skipped}")
    print(f"skipped_after_frame_gap={skipped_after_frame_gap}")
    print(
        "baseline_dx_rmse="
        f"{np.sqrt(np.mean((dx_post_arr - dx_gt_arr) ** 2, axis=0))}"
    )


if __name__ == "__main__":
    main()
