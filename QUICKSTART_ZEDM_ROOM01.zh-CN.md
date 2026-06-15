# ZED-M room01 数据快速开始

本文面向这组数据：

```bash
/home/user/datasets/zedm_daaam_room01
```

结论先说清楚：这组数据结构完整，能被 DAAAM 的 `ImageSequenceDataset` 直接读取，也已经验证可以跑通 DAAAM + Hydra 的短序列 smoke test。它适合用来验证流程，但如果目标是得到稳定、高质量的 room-level DSG 和后续语义查询结果，建议重采一版，因为当前 pose 中有几处明显跳变。

## 1. 数据体检结论

### 完整性

| 项目 | 当前结果 | 评价 |
| --- | --- | --- |
| 数据大小 | 约 1.4 GiB | OK |
| RGB | 900 张，`rgb/000000.png` 到 `rgb/000899.png` | OK |
| Depth | 900 个，`depth/000000.npy` 到 `depth/000899.npy` | OK |
| Pose | `pose/poses.txt` 900 行，`pose/poses_7d.txt` 900 行 | OK |
| 分辨率 | RGB/depth 均为 640 x 480 | OK |
| 相机内参 | `fx=489.25, fy=489.25, cx=318.88, cy=237.56` | OK |
| 深度单位 | `camera_info.json` notes 中写明 meter | OK，运行时用 `--depth-scale 1.0` |
| 位姿约定 | notes 中写明 `world_T_left_camera` | OK |
| 缺帧 | RGB 缺 0，depth 缺 0 | OK |

当前目录结构已经符合 DAAAM image sequence loader：

```text
zedm_daaam_room01/
  rgb/*.png
  depth/*.npy
  pose/poses.txt
  pose/poses_7d.txt
  camera_info.json
```

### 质量风险

深度总体可用，但不是每帧都理想：

| 指标 | 当前结果 | 影响 |
| --- | --- | --- |
| depth 有效率 | median 78.26%，mean 78.03% | 可跑 |
| depth 有效率低于 60% | 39/900 帧 | 部分帧建图质量会下降 |
| RGB 过曝帧 | 36/900 帧亮区超过 20% | 可能影响分割和描述 |
| RGB 偏暗帧 | 23/900 帧暗区超过 10% | 可能影响分割和描述 |
| 模糊/低纹理帧 | 36/900 帧 Laplacian variance 低于 20 | 可能影响分割、tracking |
| 位姿总路径 | 约 11.27 m | 可跑 |
| 相邻位姿跳变 | 5 处超过 25 cm，最大 90.6 cm | 主要风险，会影响 Hydra map/DSG |

pose 跳变位置：

```text
162 -> 163: 0.906 m
379 -> 380: 0.318 m
809 -> 810: 0.374 m
813 -> 814: 0.289 m
852 -> 853: 0.310 m
```

判断：当前数据可以先跑 DAAAM 流程；如果要做可靠实验、论文图、稳定语义查询或评估指标，建议重采。

## 2. 环境

所有命令默认从 DAAAM 仓库根目录执行：

```bash
cd /home/user/Code/DAAAM
source ~/ros2_ws/.venv/bin/activate
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
source ~/.config/daaam/daaam.env
```

设置路径变量：

```bash
export ZEDM_DATA=/home/user/datasets/zedm_daaam_room01
export HYDRA_CONFIG=/home/user/ros2_ws/install/daaam_ros/share/daaam_ros/config/hydra_config/coda_dataset_khronos.yaml
export LABELSPACE_YAML=/home/user/ros2_ws/install/daaam_ros/share/daaam_ros/config/labels_pseudo.yaml
export LABELSPACE_CSV=/home/user/ros2_ws/install/daaam_ros/share/daaam_ros/config/labels_pseudo.csv
```

确认 Python、OpenCV、Hydra Python 可用：

```bash
which python
python --version
python -c "import cv2, hydra_python; print('python/cv2/hydra OK')"
```

`hydra_python` import 时可能会打印几行 `Cannot register already existent type` 的红色日志；只要最后看到 `python/cv2/hydra OK`，这不是阻塞问题。

如果这里报 `libhydra.so` 找不到，通常是没有先 source ROS workspace：

```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
```

## 3. 快速检查数据

检查文件数量：

```bash
find "$ZEDM_DATA/rgb" -maxdepth 1 -type f -name '*.png' | wc -l
find "$ZEDM_DATA/depth" -maxdepth 1 -type f -name '*.npy' | wc -l
wc -l "$ZEDM_DATA/pose/poses.txt" "$ZEDM_DATA/pose/poses_7d.txt"
```

期望都是 900。

检查 DAAAM loader 能读：

```bash
python scripts/run_pipeline.py "$ZEDM_DATA" \
  --dataset-type ImageSequenceDataset \
  --depth-scale 1.0 \
  --fps 30 \
  --max-frames 1 \
  --dry-run \
  --output-dir /tmp/daaam_zedm_room01_dry_run
```

成功时会看到：

```text
Loaded 900 frames from dataset
Dry run complete
```

注意：当前 `ImageSequenceDataset` 不读取真实时间戳文件，而是按 `idx / fps` 生成时间戳，所以 `--fps 30` 应该改成实际采集帧率。

## 4. 10 帧 smoke test

这条命令用于确认 DAAAM、FastSAM、ReID、Hydra 都能跑起来。它刻意关闭频繁 grounding，只做短流程验证。

```bash
python scripts/run_pipeline.py "$ZEDM_DATA" \
  --config config/pipeline_config.yaml \
  --dataset-type ImageSequenceDataset \
  --dataset-name zedm_room01 \
  --depth-scale 1.0 \
  --fps 30 \
  --max-frames 10 \
  --hydra-config-path "$HYDRA_CONFIG" \
  --labelspace-path "$LABELSPACE_YAML" \
  --labelspace-colors "$LABELSPACE_CSV" \
  --depth-lb 0.05 \
  --depth-ub 20.0 \
  --query-interval-frames 999999 \
  --config-overrides workers.assignment_config.min_obs_per_track=999999 \
  --no-wait-workers \
  --no-progress
```

当前已验证这条命令可以完成：

```text
Frames processed: 10/900
Tracks created: 9
Results saved to: /home/user/Code/DAAAM/output/zedm_room01/out_20260611_172012
```

Hydra 产物里有可读 DSG：

```text
output/zedm_room01/out_20260611_172012/hydra_output/backend/dsg.json
```

这次 10 帧 smoke 的 `backend/dsg.json` 有 60 个节点、44 条边。

## 5. 跑完整 900 帧

先用“建图优先”模式跑完整序列。这个模式适合检查轨迹、mesh、Hydra DSG，不会频繁触发 DAM grounding。

```bash
python scripts/run_pipeline.py "$ZEDM_DATA" \
  --config config/pipeline_config.yaml \
  --dataset-type ImageSequenceDataset \
  --dataset-name zedm_room01 \
  --depth-scale 1.0 \
  --fps 30 \
  --max-frames 900 \
  --hydra-config-path "$HYDRA_CONFIG" \
  --labelspace-path "$LABELSPACE_YAML" \
  --labelspace-colors "$LABELSPACE_CSV" \
  --depth-lb 0.05 \
  --depth-ub 20.0 \
  --query-interval-frames 999999 \
  --config-overrides workers.assignment_config.min_obs_per_track=999999 \
  --no-wait-workers
```

如果要尝试 DAM grounding，去掉上面两项：

```text
--query-interval-frames 999999
--config-overrides workers.assignment_config.min_obs_per_track=999999
```

也可以显式设为更正常的节奏：

```bash
python scripts/run_pipeline.py "$ZEDM_DATA" \
  --config config/pipeline_config.yaml \
  --dataset-type ImageSequenceDataset \
  --dataset-name zedm_room01 \
  --depth-scale 1.0 \
  --fps 30 \
  --max-frames 900 \
  --hydra-config-path "$HYDRA_CONFIG" \
  --labelspace-path "$LABELSPACE_YAML" \
  --labelspace-colors "$LABELSPACE_CSV" \
  --depth-lb 0.05 \
  --depth-ub 20.0 \
  --query-interval-frames 90
```

`config/pipeline_config.yaml` 已经把 `num_grounding_workers` 设为 1，比默认 dataclass 的 4 个 worker 更适合本机调试。

## 6. 找输出目录

`--dataset-name zedm_room01` 会让 standalone runner 写到：

```bash
export RUN_DIR=$(ls -td output/zedm_room01/out_* | head -1)
echo "$RUN_DIR"
```

主要产物：

```text
$RUN_DIR/final_stats.json
$RUN_DIR/processing_stats.json
$RUN_DIR/cv_pipeline_config.yaml
$RUN_DIR/hydra_output/backend/dsg.json
$RUN_DIR/hydra_output/backend/dsg_with_mesh.json
$RUN_DIR/hydra_output/backend/mesh.ply
$RUN_DIR/hydra_output/frontend/dsg.json
$RUN_DIR/out_*/corrections.yaml
$RUN_DIR/out_*/clip_features.pkl
```

注意：当前 standalone 路径下，顶层 `final_stats.json` 里的 `dsg_nodes` 可能显示 0，因为 DSG 由 Hydra 保存。判断图是否生成，应查看：

```bash
python - <<'PY'
import json
from pathlib import Path
run_dir = Path(__import__("os").environ["RUN_DIR"])
p = run_dir / "hydra_output/backend/dsg.json"
data = json.loads(p.read_text())
print(p)
print("nodes:", len(data.get("nodes", [])))
print("edges:", len(data.get("edges", [])))
PY
```

## 7. 可视化

先做无 GUI 加载测试：

```bash
python scripts/run_static_visualizer.py \
  --dsg "$RUN_DIR/hydra_output/backend/dsg.json" \
  --color-map config/labels_pseudo.csv \
  --no-spawn
```

当前已验证 raw Hydra DSG 可以被可视化器读取。10 帧 smoke 中，可视化器能加载 60 个节点、44 条边。

打开 Rerun viewer：

```bash
python scripts/run_static_visualizer.py \
  --dsg "$RUN_DIR/hydra_output/backend/dsg.json" \
  --color-map config/labels_pseudo.csv \
  --spawn
```

## 8. 当前查询链路限制

CODa 的查询流程见 [QUICKSTART.zh-CN.md](QUICKSTART.zh-CN.md)，它使用的是已经后处理好的：

```text
clustered_dsg_with_summaries.json
```

ZED-M standalone 目前会生成 Hydra 的：

```text
hydra_output/backend/dsg.json
```

以及 DAAAM 的：

```text
out_*/corrections.yaml
out_*/clip_features.pkl
```

但现有 `scripts/demo_query.py` 还默认依赖 CODa `seq-id` 和后处理后的 `clustered_dsg_with_summaries.json`。所以这组 ZED-M 数据当前可以跑建图、tracking、segmentation 和 Hydra DSG 可视化，但还不是一条“直接 demo_query”的完整查询链路。要让 ZED-M 进入查询链路，需要后续补一个 bridge：把 Hydra DSG、DAAAM corrections/CLIP features、区域聚类和 region summaries 合并成 query demo 期望的 DSG。

## 9. 采集程序优化建议

建议重采或补采前，优先优化采集程序。当前数据最大问题不是目录格式，而是 pose 中出现了 relocalization/reset 式跳变；这个问题应该在程序里检测、记录或切分，而不是依赖事后人工猜测。

采集程序建议：

- 写出真实 `timestamps.txt`，每行一个 frame timestamp；同时在 `camera_info.json` 里记录实际 fps、时间戳单位和时间源。
- 对 RGB、depth、pose 使用同一个 frame id 原子写入；任一模态缺失时跳过整帧或写入 manifest 标记，不要留下错位编号。
- 保存 `manifest.jsonl`，每帧记录 `frame_id`、`timestamp`、RGB 路径、depth 路径、pose 是否有效、ZED tracking state、depth valid ratio、曝光/增益等关键状态。
- 在采集时实时计算相邻 pose delta；30 Hz 下建议 p95 小于 5 cm，单帧超过 15-20 cm 时打 warning，超过 25 cm 时自动切分为新 sequence 或标记 `pose_reset=true`。
- 记录 ZED positional tracking 的状态、置信度、relocalization/reset 事件；如果 SDK 报 tracking lost/relocalized，应在 manifest 中保留事件边界。
- 保留 pose 坐标系约定，例如 `world_T_left_camera`，并记录 image frame、depth frame、camera optical frame 的关系；如果有 extrinsics，也写入 `camera_info.json`。
- 明确 depth 单位并保持统一；当前是米，所以 DAAAM 用 `--depth-scale 1.0`。如果程序以后导出毫米，必须在 metadata 中写明并让运行命令改为 `--depth-scale 1000`。
- 采集时生成 depth 质量统计：每帧 valid ratio、min/median/p95/max depth、NaN/0 比例；低于阈值的帧写入 manifest，方便后处理剔除。
- 采集时生成 RGB 质量统计：mean brightness、dark ratio、saturation ratio、Laplacian sharpness；这些是程序质检字段，不是人工采集动作。
- 保留原始 ZED `.svo` 或 ROS bag，并在导出 image sequence 时保存导出脚本版本、SDK 版本、相机序列号和配置参数。
- 采集结束后自动运行完整性检查，确认 RGB/depth/pose/timestamp 行数一致、分辨率一致、pose 矩阵合法、四元数归一、无大跳变；失败时直接输出 `quality_report.json`。

建议交付格式可以继续用当前 image sequence：

```text
dataset_name/
  rgb/000000.png
  depth/000000.npy
  pose/poses.txt
  pose/poses_7d.txt
  timestamps.txt
  camera_info.json
```

也可以给 ROS bag，推荐 topic 至少包括：

```text
/cam0/rgb_image
/cam0/depth_image
/cam0/camera_info
/tf
/tf_static
```

## 10. 常见问题

### `No module named cv2`

没有进入 ROS venv：

```bash
source ~/ros2_ws/.venv/bin/activate
```

### `libhydra.so: cannot open shared object file`

没有加载 ROS install：

```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
```

### FastSAM 路径报 `checkpoints/checkpoints`

`--sam-model` 不要写 `checkpoints/fastsam/...`。如果手动传，应该写：

```text
fastsam/FastSAM-x-640x480.engine
```

不过本文命令使用 `config/pipeline_config.yaml`，通常不需要手动传 `--sam-model`。

### Hydra import 出现重复注册红色日志

类似 `Cannot register already existent type 'cosine'` 的日志在当前环境里会出现，但 import 和 pipeline 仍能成功。判断是否失败看命令退出码，以及是否继续打印 `Hydra pipeline initialized successfully` 或 `python/cv2/hydra OK`。

### 输出目录没有出现在 `--output-dir`

standalone runner 在传了 `--dataset-name zedm_room01` 时会使用 ROS 风格目录：

```text
output/zedm_room01/out_YYYYMMDD_HHMMSS
```

这属于当前 runner 的行为。
