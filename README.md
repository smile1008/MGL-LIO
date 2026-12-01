# MGL-LIO: Model-Guided Learning for LiDAR-Inertial Odometry

本目录整理了在单迭代 SI-LIO 上使用 18 维 MLP Gate 的实现与训练代码。它是**源码发布包**：不包含训练好的权重、导出的模型、数据集、轨迹或实验日志。`Gate` 与论文中的 MGL-LIO 指同一方法。

## 源码组成与来源

| 路径 | 作用 |
| --- | --- |
| `patches/si_lio_mgl_gate.patch` | 针对指定上游 SI-LIO 提交的修改，包含 Gate 在线推理、teacher 采样、单迭代滤波接口和必要的辅助改动 |
| `si_lio_additions/include/` | GT 轨迹读取和训练样本记录头文件 |
| `si_lio_additions/config/`、`si_lio_additions/launch/` | NCLT 示例配置、teacher 与 Gate 启动文件 |
| `scripts/silio_mlp_prepare_436_direct.py` | 将 teacher JSONL 转成 436 维训练数据 |
| `scripts/silio_mlp_train_gate.py` | 单帧 18 维 Gate 训练与 edge 正则化搜索 |
| `scripts/silio_mlp_train_gate_w5_relative_endpoint.py` | 多帧相对终点损失微调；`--window` 可选择窗口长度 |
| `scripts/silio_mlp_export_gate.py` | 将 PyTorch checkpoint 导出为 C++ 在线推理读取的文本模型 |
| 其余 `scripts/` | 上述脚本直接依赖的数据准备与 SO(3) 工具代码 |

上游项目：[USTC-AIS-Lab/SI-LIO](https://github.com/USTC-AIS-Lab/SI-LIO)，基准提交 `f04e746016903fbe93f973f4f8dfea3f85b33697`。本目录没有复制上游仓库的完整源码；参见 [NOTICE.md](NOTICE.md)。

## 环境

- ROS 1/catkin 环境，以及上游 SI-LIO 要求的 `Eigen3`、`PCL`、`Sophus`、`livox_ros_driver` 等依赖。具体版本以固定的上游提交为准。
- Python 3、NumPy、PyTorch。使用 `python3 -m pip install -r requirements-training.txt` 安装训练脚本的基本依赖。
- 训练需要与 SI-LIO 时间、坐标系一致的 GT。不同数据集的 LiDAR/IMU topic、外参、时间戳、GT 转换和评估协议必须分别核实；这里的 NCLT 配置不能直接用于 HRMC 或 AgriLiRa4D。

## 安装 SI-LIO + Gate

以下命令假设当前目录是本发布包的根目录。请将 `CATKIN_WS` 改成自己的 catkin 工作空间绝对路径；只在**干净的上游仓库**上应用补丁。

```bash
CATKIN_WS=/absolute/path/to/catkin_ws
mkdir -p "$CATKIN_WS/src"
git clone https://github.com/USTC-AIS-Lab/SI-LIO.git "$CATKIN_WS/src/SI-LIO"
git -C "$CATKIN_WS/src/SI-LIO" checkout f04e746016903fbe93f973f4f8dfea3f85b33697
git -C "$CATKIN_WS/src/SI-LIO" apply --check "$PWD/patches/si_lio_mgl_gate.patch"
git -C "$CATKIN_WS/src/SI-LIO" apply "$PWD/patches/si_lio_mgl_gate.patch"
cp -a si_lio_additions/. "$CATKIN_WS/src/SI-LIO/"
cd "$CATKIN_WS"
catkin_make
source devel/setup.bash
```

上游 ROS 包名为 `inva_fast_lio`。安装对应的 LiDAR 驱动及消息包之后再构建。该实现的滤波更新循环在 `include/esekfom.hpp` 中固定为**单次更新**；示例 launch 中的 `max_iteration=3` 不代表在线实际执行三次迭代。

## 训练与推理流程

1. 将数据集的 LiDAR、IMU 和 GT 转换到上游 SI-LIO 所需格式，并核对时间同步与外参。以下 launch 只展示 NCLT 接口；teacher 的 `training_gt_path` 必须明确指定：

   ```bash
   roslaunch inva_fast_lio mapping_nclt_minimal_teacher.launch \
     training_gt_path:=/path/to/groundtruth_tum.txt \
     training_data_path:=/path/to/teacher.jsonl
   ```

   在另一个终端回放对应 bag。teacher JSONL 会包含网络输入所需的滤波状态、更新量及 GT 监督信息。请在训练前检查 GT 有效覆盖、时间戳和样本数量。

2. 生成 436 维数据集并训练单帧 Gate：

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

   这里的 `0.0001` 只是命令示例，不是跨数据集通用最优 edge；必须在训练/验证数据上选择，不能在测试序列上选参。数据划分可用脚本的 `--train-sequence-ids`、`--val-sequence-ids`、`--test-sequence-ids` 显式指定。

3. 可选：以单帧 checkpoint 初始化多帧相对终点损失训练。该脚本直接读取数据集中的状态、IMU 转移和量测转移字段；旧 teacher JSONL 若缺这些字段，不应伪装成等价数据。

   ```bash
   python3 scripts/silio_mlp_train_gate_w5_relative_endpoint.py \
     --dataset /path/to/dataset_436.npz \
     --initial-checkpoint /path/to/train_run/best_gate_mlp.pt \
     --normalization /path/to/train_run/normalization.npz \
     --out-dir /path/to/window_run --window 20 \
     --gate-mode state18 --rot-weight 3 --pos-weight 11
   ```

4. 导出并运行在线 Gate。C++ 读取的是**436 输入、18 输出的文本模型**，不能直接把 `.pt` 文件作为 `mlp_gate_model_path`：

   ```bash
   python3 scripts/silio_mlp_export_gate.py \
     --checkpoint /path/to/train_run/best_gate_mlp.pt \
     --normalization /path/to/train_run/normalization.npz \
     --out /path/to/gate_mlp_export.txt \
     --in-dim 436 --gate-mode state18
   roslaunch inva_fast_lio mapping_nclt_minimal_mlp.launch \
     mlp_gate_model_path:=/path/to/gate_mlp_export.txt
   ```

   然后回放对应的 bag。单帧与多帧模型都沿用 436 维在线特征，模型必须与其训练时的特征定义、归一化、输出维数和配置匹配。

## 发布范围与复现边界

- `436` 维是当前 C++ 输入的实际维数，包含特征模式标记；不要与其它实验版本的 `442` 维输入混用。
- 代码可用于重新训练与运行，但本仓库不提供论文表格的现成权重、原始数据或一键复现实验脚本。复现具体精度还需要对应数据划分、传感器配置、GT 变换、选模与评估协议。
- `.gitignore` 阻止常见权重、导出模型、数据集和结果文件进入仓库。提交前仍须检查 `git status` 与 `git ls-files`，避免误传个人数据。
