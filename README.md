# MGL-LIO: Model-Guided Learning for LiDAR-Inertial Odometry

This repository provides the complete ROS package source and training scripts for an 18-dimensional MLP Gate built on single-iteration SI-LIO. The current deployed model file declares 436 input dimensions, including a retained legacy feature-mode indicator with a constant value of 1.0.

## Source code and provenance

| Path | Purpose |
| --- | --- |
| `SI-LIO/` | Complete ROS 1 `inva_fast_lio` package: single-iteration filtering, online Gate inference, teacher data collection, configurations, and launch files |
| `scripts/silio_mlp_prepare_436_direct.py` | Convert teacher JSONL records into 436-dimensional training data |
| `scripts/silio_mlp_train_gate.py` | Train a single-frame, 18-dimensional Gate and search the edge regularization weight |
| `scripts/silio_mlp_train_gate_w5_relative_endpoint.py` | Fine-tune with a multi-frame relative endpoint loss; `--window` selects the window length |
| `scripts/silio_mlp_export_gate.py` | Export a PyTorch checkpoint as the text model read by C++ online inference |
| Other files in `scripts/` | Data preparation and SO(3) utilities directly required by the scripts above |

This implementation is based on [SI-LIO](https://github.com/USTC-AIR-Lab/SI-LIO). The original ROS package's `README.md` and `package.xml` are retained in `SI-LIO/`; see [NOTICE.md](NOTICE.md) for provenance and license-status information.

## Requirements

- ROS 1/catkin and dependencies such as `Eigen3`, `PCL`, `Sophus`, and `livox_ros_driver`. `SI-LIO/CMakeLists.txt` currently links Sophus from `/usr/local/lib/libSophus.so`, matching the original experimental environment; adjust this path if your installation differs.
- Python 3, NumPy, and PyTorch. Install the basic training dependencies with `python3 -m pip install -r requirements-training.txt`.
- Training requires ground truth (GT) consistent with SI-LIO's timestamps and coordinate frame. Verify LiDAR/IMU topics, extrinsics, timestamps, GT conversion, and evaluation protocol for each dataset. The NCLT example configuration cannot be used unchanged for HRMC or AgriLiRa4D.

## Install SI-LIO + Gate

Set `CATKIN_WS` to the absolute path of your catkin workspace.

```bash
CATKIN_WS=/absolute/path/to/catkin_ws
mkdir -p "$CATKIN_WS/src"
git clone https://github.com/smile1008/MGL-LIO.git "$CATKIN_WS/src/MGL-LIO"
cd "$CATKIN_WS"
catkin_make
source devel/setup.bash
rospack find inva_fast_lio
```

The ROS package name is `inva_fast_lio`. Install the appropriate LiDAR driver and message packages before building. The filter update loop in `SI-LIO/include/esekfom.hpp` is fixed to a single update.

## Training and inference

1. Convert the dataset's LiDAR, IMU, and GT data to the format expected by SI-LIO, and verify time synchronization and extrinsics. The following launch file demonstrates the NCLT interface only. Explicitly set the teacher's `training_gt_path`:

   ```bash
   roslaunch inva_fast_lio mapping_nclt_minimal_teacher.launch \
     training_gt_path:=/path/to/groundtruth_tum.txt \
     training_data_path:=/path/to/teacher.jsonl
   ```

   Replay the corresponding bag in another terminal. The teacher JSONL contains filter states, update increments, and GT supervision required for network input. Check GT coverage, timestamps, and sample counts before training.

2. Build the 436-dimensional dataset and train a single-frame Gate:

   ```bash
   python3 scripts/silio_mlp_prepare_436_direct.py \
     --jsonl /path/to/teacher.jsonl --out /path/to/dataset_436.npz
   python3 scripts/silio_mlp_train_gate.py \
     --dataset /path/to/dataset_436.npz --out-dir /path/to/train_run \
     --gate-mode state18 --rot-weight 3 --pos-weight 11 \
     --vel-weight 0 --bias-weight 0 --gravity-weight 0 \
     --loss-normalization identity-val-rms \
     --weight-placement outside-square --gate-edge-weight 0.0001
   ```

   `0.0001` is only an example command value, not a universally optimal edge value across datasets.

3. Optional: initialize multi-frame relative-endpoint-loss training from a single-frame checkpoint. The script reads state, IMU-transition, and measurement-transition fields directly from the dataset.

   ```bash
   python3 scripts/silio_mlp_train_gate_w5_relative_endpoint.py \
     --dataset /path/to/dataset_436.npz \
     --initial-checkpoint /path/to/train_run/best_gate_mlp.pt \
     --normalization /path/to/train_run/normalization.npz \
     --out-dir /path/to/window_run --window 20 \
     --gate-mode state18 --rot-weight 3 --pos-weight 11
   ```

4. Export and run the online Gate. C++ reads a text model with 436 inputs and 18 outputs:

   ```bash
   python3 scripts/silio_mlp_export_gate.py \
     --checkpoint /path/to/train_run/best_gate_mlp.pt \
     --normalization /path/to/train_run/normalization.npz \
     --out /path/to/gate_mlp_export.txt \
     --in-dim 436 --gate-mode state18
   roslaunch inva_fast_lio mapping_nclt_minimal_mlp.launch \
     mlp_gate_model_path:=/path/to/gate_mlp_export.txt
   ```

   Then replay the corresponding bag. Both single-frame and multi-frame models use 436-dimensional online features. The model must match its training-time feature definition, normalization, output dimension, and configuration.
