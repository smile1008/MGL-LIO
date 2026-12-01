#!/usr/bin/env python3
"""Convert the 442-D SI-LIO MLP dataset to no-absolute-pose P-whitened features.

This mirrors SI-LIO's C++ online feature builder for feature_dim == 436:
  vel/bg/ba/grav, P, log diag(P), trace(P), P-whitened HTH/HTh,
  residual stats, effective point count, dx_post, Kh, marker.

With --local-state it creates a 437-D variant:
  body-frame vel / bg / ba / body-frame grav, then the same 424 non-state
  features as 436-D, followed by two marker values. This keeps the strong
  P-whitened geometry features but removes world-frame velocity/gravity
  orientation cues.

With --body-tangent it keeps 436 dimensions but consistently expresses the
state, covariance, measurement normal equations and update vectors in the
same prior-body action coordinates used by state18_body_input_action.  This
is deliberately stronger than --local-state: H^T H and H^T h are transformed
rather than retained in the SI-LIO left-invariant/world coordinate basis.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np


def upper_tri_names(prefix: str, n: int = 18) -> List[str]:
    return [f"{prefix}_{r}_{c}" for r, c in zip(*np.triu_indices(n))]


def build_names(include_update_norm: bool = False, local_state: bool = False) -> List[str]:
    names: List[str] = []
    prefix = "body" if local_state else "x_prior"
    for block in ("vel", "bg", "ba", "grav"):
        if local_state and block in ("vel", "grav"):
            names += [f"{prefix}_{block}_{c}" for c in "xyz"]
        else:
            names += [f"x_prior_{block}_{c}" for c in "xyz"]
    names += upper_tri_names("P_prior_ut")
    names += [f"log_P_prior_diag_{i}" for i in range(18)]
    names.append("P_prior_trace")
    names += upper_tri_names("Pwhiten_HTH_per_feature_ut")
    names += [f"Pwhiten_HTh_per_feature_{i}" for i in range(18)]
    names += ["h_mean", "h_std", "h_abs_mean", "h_rmse", "h_min", "h_max"]
    names += ["log1p_effective_feature_num", "effective_feature_num"]
    names += [f"dx_post_{i}" for i in range(18)]
    names += [f"Kh_original_{i}" for i in range(18)]
    names.append("feature_version_marker")
    if local_state:
        names.append("local_state_marker")
    if include_update_norm:
        names += [f"dx_post_over_sqrtP_{i}" for i in range(18)]
        names += [f"Kh_original_over_sqrtP_{i}" for i in range(18)]
    return names


def quat_to_rot(qx: np.ndarray, qy: np.ndarray, qz: np.ndarray, qw: np.ndarray) -> np.ndarray:
    """Return rotation matrices for quaternions [x,y,z,w]."""
    n = qx.shape[0]
    q = np.stack([qx, qy, qz, qw], axis=1).astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True).clip(1e-18, None)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((n, 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def skew_batch(v: np.ndarray) -> np.ndarray:
    out = np.zeros((len(v), 3, 3), dtype=np.float64)
    out[:, 0, 1] = -v[:, 2]
    out[:, 0, 2] = v[:, 1]
    out[:, 1, 0] = v[:, 2]
    out[:, 1, 2] = -v[:, 0]
    out[:, 2, 0] = -v[:, 1]
    out[:, 2, 1] = v[:, 0]
    return out


def body_action_left_jacobian(X: np.ndarray, col: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return J: body-action tangent -> SI-LIO left tangent, and R_WB.

    The deployed gate uses right-local rotation, body-frame position/velocity/
    gravity increments, and sensor-axis bias increments.  SI-LIO's P and H are
    stored in its extended-group left tangent.  At the prior state, the first-
    order coordinate relation is xi_left = J z_body_action.
    """
    q_cols = [col[f"x_prior_quat_{c}"] for c in ("x", "y", "z", "w")]
    R = quat_to_rot(*(X[:, i] for i in q_cols))
    n = len(X)
    J = np.zeros((n, 18, 18), dtype=np.float64)
    J[:, 0:3, 0:3] = R
    block_names = ("pos", "vel", "bg", "ba", "grav")
    for block, name in enumerate(block_names, start=1):
        y = np.column_stack([X[:, col[f"x_prior_{name}_{c}"]] for c in "xyz"])
        J[:, 3 * block:3 * block + 3, 0:3] = np.einsum(
            "nij,njk->nik", skew_batch(y), R
        )
        if name in ("bg", "ba"):
            J[:, 3 * block:3 * block + 3, 3 * block:3 * block + 3] = np.eye(3)
        else:
            J[:, 3 * block:3 * block + 3, 3 * block:3 * block + 3] = R
    return J, R


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="442-D raw npz from silio_mlp_prepare_dataset.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-update-norm", action="store_true", help="Create 472-D variant instead of 436-D")
    parser.add_argument("--local-state", action="store_true", help="Create 437-D local vel/grav variant")
    parser.add_argument(
        "--body-tangent",
        action="store_true",
        help="Create a 436-D fully body-action-tangent feature set",
    )
    args = parser.parse_args()
    if sum(bool(value) for value in (args.include_update_norm, args.local_state, args.body_tangent)) > 1:
        raise ValueError("--include-update-norm, --local-state and --body-tangent are separate variants")

    data = np.load(args.input, allow_pickle=True)
    X = data["X"].astype(np.float64)
    raw_names = [str(x) for x in data["feature_names"]]
    col = {name: i for i, name in enumerate(raw_names)}

    n = X.shape[0]
    P_ut_idx = [col[name] for name in upper_tri_names("P_prior_ut")]
    HTH_ut_idx = [col[name] for name in upper_tri_names("HTH_per_feature_ut")]
    HTh_idx = [col[f"HTh_per_feature_{i}"] for i in range(18)]

    P_ut = X[:, P_ut_idx]
    HTH_ut = X[:, HTH_ut_idx]
    HTh = X[:, HTh_idx]

    tri = np.triu_indices(18)
    P = np.zeros((n, 18, 18), dtype=np.float64)
    HTH = np.zeros((n, 18, 18), dtype=np.float64)
    P[:, tri[0], tri[1]] = P_ut
    HTH[:, tri[0], tri[1]] = HTH_ut
    P = P + np.swapaxes(P, 1, 2)
    HTH = HTH + np.swapaxes(HTH, 1, 2)
    diag_i = np.arange(18)
    P[:, diag_i, diag_i] *= 0.5
    HTH[:, diag_i, diag_i] *= 0.5

    J = None
    Rwb = None
    if args.body_tangent:
        J, Rwb = body_action_left_jacobian(X, col)
        # Solve J M = I rather than forming a symbolic inverse, then express
        # P, H^T H and H^T h in z_body_action coordinates.
        M = np.linalg.inv(J)
        P = np.einsum("nij,njk,nlk->nil", M, P, M)
        HTH = np.einsum("nji,njk,nkl->nil", J, HTH, J)
        HTh = np.einsum("nji,nj->ni", J, HTh)
        P = 0.5 * (P + np.swapaxes(P, 1, 2))
        HTH = 0.5 * (HTH + np.swapaxes(HTH, 1, 2))

    P_diag = np.clip(np.diagonal(P, axis1=1, axis2=2), 1e-18, None)
    S_diag = np.sqrt(P_diag)
    HTH_w = HTH * S_diag[:, :, None] * S_diag[:, None, :]
    HTh_w = HTh * S_diag

    parts = []
    if args.local_state or args.body_tangent:
        q_cols = [col[f"x_prior_quat_{c}"] for c in ("x", "y", "z", "w")]
        if Rwb is None:
            Rwb = quat_to_rot(*(X[:, i] for i in q_cols))
        vel_w = np.column_stack([X[:, col[f"x_prior_vel_{c}"]] for c in "xyz"])
        grav_w = np.column_stack([X[:, col[f"x_prior_grav_{c}"]] for c in "xyz"])
        vel_b = np.einsum("nij,nj->ni", np.swapaxes(Rwb, 1, 2), vel_w)
        grav_b = np.einsum("nij,nj->ni", np.swapaxes(Rwb, 1, 2), grav_w)
        parts.append(vel_b)
        for name in [
            *(f"x_prior_bg_{c}" for c in "xyz"),
            *(f"x_prior_ba_{c}" for c in "xyz"),
        ]:
            parts.append(X[:, [col[name]]])
        parts.append(grav_b)
    else:
        for name in [
            *(f"x_prior_vel_{c}" for c in "xyz"),
            *(f"x_prior_bg_{c}" for c in "xyz"),
            *(f"x_prior_ba_{c}" for c in "xyz"),
            *(f"x_prior_grav_{c}" for c in "xyz"),
        ]:
            parts.append(X[:, [col[name]]])
    parts.append(P[:, tri[0], tri[1]])
    parts.append(np.log(P_diag))
    parts.append(np.trace(P, axis1=1, axis2=2)[:, None])
    parts.append(HTH_w[:, tri[0], tri[1]])
    parts.append(HTh_w)
    for name in ["h_mean", "h_std", "h_abs_mean", "h_rmse", "h_min", "h_max",
                 "log1p_effective_feature_num", "effective_feature_num"]:
        parts.append(X[:, [col[name]]])
    dx_post = data["dx_post"].astype(np.float64)
    kh = np.column_stack([X[:, col[f"Kh_original_{i}"]] for i in range(18)])
    if args.body_tangent:
        dx_post = dx_post.copy()
        for begin in (3, 6, 15):
            dx_post[:, begin:begin + 3] = np.einsum(
                "nij,nj->ni", np.swapaxes(Rwb, 1, 2), dx_post[:, begin:begin + 3]
            )
        kh = np.einsum("nij,nj->ni", M, kh)
    parts.append(dx_post)
    parts.append(kh)
    parts.append(np.ones((n, 1), dtype=np.float64))
    if args.local_state:
        parts.append(np.full((n, 1), 2.0, dtype=np.float64))
    elif args.body_tangent:
        # The semantic marker is changed without adding a dimension.  Online
        # selection is keyed by the exported gate_mode.
        parts[-1][:] = 3.0
    if args.include_update_norm:
        parts.append(dx_post / S_diag)
        parts.append(kh / S_diag)

    X_out = np.hstack(parts).astype(np.float32)
    feature_names = np.asarray(build_names(args.include_update_norm, args.local_state), dtype=object)
    if X_out.shape[1] != len(feature_names):
        raise RuntimeError(f"dimension mismatch: {X_out.shape[1]} vs {len(feature_names)}")

    passthrough = {
        key: data[key]
        for key in data.files
        if key not in ("X", "feature_names")
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        X=X_out,
        feature_names=feature_names,
        feature_mode=np.asarray(["no_abs_pose_pwhiten_local_437" if args.local_state else
                                 ("no_abs_pose_pwhiten_body_tangent_436" if args.body_tangent else
                                 ("no_abs_pose_pwhiten_update_norm_472" if args.include_update_norm else
                                  "no_abs_pose_pwhiten_436"))], dtype=object),
        **passthrough,
    )
    print(f"saved {args.out}")
    print(f"samples={X_out.shape[0]} features={X_out.shape[1]}")


if __name__ == "__main__":
    main()
