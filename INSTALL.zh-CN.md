# 安装

## 前置条件

| 需求 | 已测试版本 |
|---|---|
| Ubuntu | 24.04 |
| [ROS 2](https://docs.ros.org/en/jazzy/Installation.html) | Jazzy |
| 具备足够显存的 NVIDIA GPU（24GB+）+ CUDA | CUDA 12.x |
| Python | 3.10+（pyenv 或系统 Python） |

## ROS2

安装 ROS2 请参考 https://docs.ros.org/en/jazzy/Installation.html 。

## PyTorch

确保 [`./requirements.txt`](./requirements.txt) 中的 `cu` 后缀与你的 CUDA 版本匹配（已使用 `cu128` 测试）。

## 工作区设置

```bash
source /opt/ros/${ROS_DISTRO}/setup.bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone git@github.com:MIT-SPARK/DAAAM.git daaam
bash daaam/install/install.sh
```

该脚本会克隆全部 17 个仓库，安装系统依赖和 rosdep 依赖，写入 `colcon_defaults.yaml`，构建 C++ 工作区，并为 Python 包运行 `pip install -r requirements.txt && pip install -e .`。

## 手动分步安装

```bash
source /opt/ros/${ROS_DISTRO}/setup.bash

# 系统依赖
sudo apt install python3-vcstool python3-tk libgoogle-glog-dev \
  nlohmann-json3-dev glpk-utils libglpk-dev ros-dev-tools

# 克隆工作区仓库
cd ~/ros2_ws/src
vcs import . < daaam/install/packages.yaml --workers 1 --skip-existing

# Rosdep
rosdep install --from-paths . --ignore-src -r -y

# Colcon 默认配置（只需写入一次）
cat > ~/ros2_ws/colcon_defaults.yaml <<'YAML'
---
build:
  symlink-install: true
  packages-skip: [khronos_msgs, khronos_ros, khronos_eval, hydra_multi_ros, spark_fast_lio, ouroboros_ros, ouroboros_msgs]
  cmake-args:
    - --no-warn-unused-cli
    - -DCMAKE_BUILD_TYPE=RelWithDebInfo
    - -DCONFIG_UTILS_ENABLE_ROS=OFF
    - -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    - -DGTSAM_USE_SYSTEM_EIGEN=ON
YAML

# 构建（gtsam 很占内存；在小于 16 GB 内存的机器上使用 -j2）
cd ~/ros2_ws
colcon build --continue-on-error

# Python 依赖 + 可编辑安装
cd ~/ros2_ws/src/daaam
pip install -r requirements.txt
pip install -e .
```

## 工作区仓库映射

所有仓库都并列放在 `~/ros2_ws/src/` 下。除 `daaam` 和 `daaam_ros` 外，其余都是 `hydra` 依赖。如果你按照上面的说明操作，它们会自动安装。

| 路径 | 仓库 | 分支 | 说明 |
|---|---|---|---|
| `daaam` | `MIT-SPARK/DAAAM` | `main` | 核心库（本仓库） |
| `daaam_ros` | [`MIT-SPARK/DAAAM-ROS`](https://github.com/MIT-SPARK/DAAAM-ROS) | `main` | ROS 2 接口 |
| `hydra` | `MIT-SPARK/Hydra` | `project/daaam` | 3D 动态场景图 |
| `hydra_ros` | `MIT-SPARK/Hydra-ROS` | `project/daaam` | Hydra ROS 2 封装 |
| `spark_dsg` | `MIT-SPARK/Spark-DSG` | `project/daaam` | 场景图数据结构 |
| `khronos` | `MIT-SPARK/Khronos` | `main` | 时空推理 |
| `config_utilities` | `MIT-SPARK/config_utilities` | `main` | SPARK 配置辅助工具 |
| `ianvs` | `MIT-SPARK/Ianvs` | `main` | SPARK 工具 |
| `kimera_pgmo` | `MIT-SPARK/Kimera-PGMO` | `ros2` | 网格优化 |
| `kimera_rpgo` | `MIT-SPARK/Kimera-RPGO` | `develop` | 鲁棒 PGO |
| `pose_graph_tools` | `MIT-SPARK/pose_graph_tools` | `ros2` | 位姿图消息 |
| `semantic_inference` | `MIT-SPARK/semantic_inference` | `main` | 语义分割 |
| `spatial_hash` | `MIT-SPARK/Spatial-Hash` | `main` | 空间索引 |
| `teaser_plusplus` | `MIT-SPARK/TEASER-plusplus` | `master` | 配准 |
| `gtsam` | `borglab/gtsam` | `release/4.2` | 因子图 |
| `small_gicp` | `koide3/small_gicp` | `master` | 快速 ICP |
| `vision_opencv` | `ros-perception/vision_opencv` | `rolling` | ROS 2 的 cv_bridge |

## 可选：TensorRT 加速

FastSAM 和 BotSort ReID 模型可以导出为 TensorRT `.engine` 文件，用于实时推理。Engine 文件与 GPU 和 TensorRT 版本绑定；切换 GPU 或更新 TensorRT 后必须重新构建。

### 前置条件

PyTorch CUDA 版本和 TensorRT CUDA 版本**必须匹配**。如果 PyTorch 安装的是 `cu128`，TensorRT 必须使用与你的 GPU 正在运行的 CUDA 相同的版本。

**警告：** 如果你使用的 CUDA 版本不是 12.X，或者不打算使用 TRT 加速，请调整 [requirements.txt](./requirements.txt) 中 `tensorrt-cuXX` 的版本。

此外，[DAAAM-ROS](https://github.com/MIT-SPARK/DAAAM-ROS/tree/main/launch) 中所有 launch 文件的默认值都设置为 `.engine` 文件。如果你打算使用标准 `.pt` 模型，请相应修改 launch 文件。

### 导出 FastSAM TRT 模型

```bash
python scripts/export_fastsam_trt.py --model_name FastSAM-x
```

### 导出 BotSort ReID（vanilla CLIP）TRT 模型

```bash
python scripts/export_vanilla_clip_engine.py
```

### 配置

在 launch 文件和/或 `config/pipeline_config.yaml` 中设置 engine 路径：

```yaml
segmentation:
  model_name: "fastsam/FastSAM-x-640x480.engine"
  imgsz: [480, 640]

tracking:
  reid_weights: "checkpoints/reid_weights/clip_general.engine"
```

使用 `.pt` 文件时（不使用 TensorRT），代码会根据文件扩展名自动检测后端；无需其他修改。

## 可选：用于分配优化的 GLPK

`min_frames_max_size` assignment worker 使用 CVXPY 求解混合整数规划。它需要 GLPK 求解器：

```bash
# Ubuntu/Debian
sudo apt install glpk-utils libglpk-dev
pip install cvxopt   # 为 CVXPY 提供 cp.GLPK_MI
```

如果运行时 `GLPK_MI` 不可用，该 worker 会回退到 `cp.SCIPY`（`scipy.optimize.milp`）。注意，scipy >= 1.15.0 附带的 HiGHS 1.8 在该问题结构上明显退化，求解时间会比 scipy 1.14.x 慢 5-7 倍。如果无法使用 GLPK，请固定 `scipy<1.15`。
