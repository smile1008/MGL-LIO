#!/usr/bin/env python3
"""Export a trained SI-LIO GateMLP checkpoint to a simple text format for C++."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from silio_mlp_train_gate import GateMLP, parse_gate_ranges


def write_array(f, name: str, arr: np.ndarray) -> None:
    arr = np.asarray(arr, dtype=np.float64)
    f.write(f"{name} {arr.ndim}")
    for d in arr.shape:
        f.write(f" {d}")
    f.write("\n")
    flat = arr.reshape(-1)
    for i, v in enumerate(flat):
        if i:
            f.write(" ")
        f.write(f"{float(v):.17g}")
    f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--in-dim", type=int, default=442)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--gate-range", type=float, default=0.5)
    parser.add_argument("--gate-ranges", type=str, default="",
                        help=("Optional per-output gate ranges. Either comma-separated values, "
                              "or block syntax rot=0.5,pos=0.5,vel=0.25,bg=0.1,ba=0.1,grav=0.1."))
    parser.add_argument(
        "--gate-mode",
        choices=("state18", "state18_body_action", "state18_body_input_action", "block6", "pose6", "residual_scalar", "geometry12"),
        default="state18",
    )
    args = parser.parse_args()

    if args.gate_mode == "geometry12":
        out_dim = 12
    elif args.gate_mode in ("block6", "pose6"):
        out_dim = 6
    elif args.gate_mode == "residual_scalar":
        out_dim = 1
    else:
        out_dim = 18
    gate_ranges = parse_gate_ranges(args.gate_ranges, out_dim)
    gate_range_for_model = gate_ranges if gate_ranges is not None else args.gate_range
    model = GateMLP(args.in_dim, args.hidden, args.layers, gate_range_for_model, out_dim=out_dim)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()
    norm = np.load(args.normalization)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        f.write("SILIO_GATE_MLP_V1\n")
        f.write(f"in_dim {args.in_dim}\n")
        f.write(f"hidden {args.hidden}\n")
        f.write(f"layers {args.layers}\n")
        f.write(f"out_dim {out_dim}\n")
        f.write(f"gate_mode {args.gate_mode}\n")
        f.write(f"gate_range {args.gate_range:.17g}\n")
        if gate_ranges is not None:
            write_array(f, "gate_range_vector", gate_ranges.reshape(-1))
        write_array(f, "x_mean", norm["x_mean"].reshape(-1))
        write_array(f, "x_std", norm["x_std"].reshape(-1))
        state = model.state_dict()
        linear_index = 0
        layernorm_index = 0
        for module in model.net:
            if isinstance(module, torch.nn.Linear):
                write_array(f, f"linear_{linear_index}_weight", module.weight.detach().cpu().numpy())
                write_array(f, f"linear_{linear_index}_bias", module.bias.detach().cpu().numpy())
                linear_index += 1
            elif isinstance(module, torch.nn.LayerNorm):
                write_array(f, f"layernorm_{layernorm_index}_weight", module.weight.detach().cpu().numpy())
                write_array(f, f"layernorm_{layernorm_index}_bias", module.bias.detach().cpu().numpy())
                layernorm_index += 1
        f.write("END\n")
    print(f"exported {args.out}")


if __name__ == "__main__":
    main()
