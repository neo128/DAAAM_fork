# DAAAM 快速开始

这个 quickstart 面向当前工作站环境，目标是用已有 CODa 数据把主要功能跑起来：数据检查、ROS bag、DAAAM + Hydra pipeline、后处理、查询和可视化。更完整的参数说明见 [RUNNING.zh-CN.md](RUNNING.zh-CN.md)。

## 0. 环境

所有命令默认从仓库根目录执行：

```bash
cd /home/user/Code/DAAAM
```

先使用 ROS workspace 的 Python 3.12 venv，再加载 ROS Jazzy 和 workspace：

```bash
source ~/ros2_ws/.venv/bin/activate
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
source ~/.config/daaam/daaam.env
```

确认没有被 conda base 的 Python 3.13 抢走：

```bash
which python3
python3 --version
python3 -c "import rclpy, pydantic; print('ROS Python OK')"
```

期望 `python3` 指向 `~/ros2_ws/.venv/bin/python3`，版本是 Python 3.12。

设置数据和 bag 路径：

```bash
export CODA_ROOT_DIR=/home/user/Code/coda-devkit/data
export CODA_BAG=${CODA_ROOT_DIR}/rosbags/coda_0_with_depth_full_20260610_192234.bag
```

如果还没有 TF QoS override 文件，创建一次：

```bash
cat > ~/.tf_overrides.yaml <<'YAML'
/tf_static: {depth: 1, durability: transient_local}
YAML

export ROS_STATIC_TRANSFORM_BROADCASTER_QOS_OVERRIDES=~/.tf_overrides.yaml
```

## 1. 快速健康检查

检查 CODa 数据、估计深度和已有 bag：

```bash
find "$CODA_ROOT_DIR/2d_rect/cam0/0" -maxdepth 1 -type f | wc -l
find "$CODA_ROOT_DIR/2d_rect/cam1/0" -maxdepth 1 -type f | wc -l
find "$CODA_ROOT_DIR/3d_raw_estimated/cam0/0" -maxdepth 1 -type f | wc -l
ros2 bag info "$CODA_BAG"
```

当前已验证的数据状态：

- `cam0`、`cam1`、`3d_raw_estimated/cam0` 都有 8213 帧。
- 已有完整 bag：`$CODA_BAG`，约 11.8 GiB，包含 `/cam0/rgb_image`、`/cam0/depth_image`、`/cam0/camera_info`、`/tf`、`/tf_static`。

检查 standalone loader 能读 CODa：

```bash
python scripts/run_pipeline.py "$CODA_ROOT_DIR" \
  --dataset-type CodaDataset \
  --sequence 0 \
  --camera-id cam0 \
  --depth-source 3d_raw_estimated \
  --max-frames 1 \
  --dry-run \
  --output-dir /tmp/daaam_coda_dry_run
```

成功时会看到 `Loaded 8213 frames from dataset` 和 `Dry run complete`。

## 2. 创建一个 1 帧 smoke bag

这一步验证 dataloader 能读 CODa、读取深度并写 ROS bag：

```bash
ros2 launch daaam_ros dataloader_coda_with_depth.launch.yaml \
  sequence:=0 \
  dataset_path:=${CODA_ROOT_DIR} \
  bag_path:=/tmp/daaam_coda_loader_smoke.bag \
  depth_source:=3d_raw_estimated \
  start_frame:=0 \
  end_frame:=1 \
  enable_visualizer:=false
```

启动成功后会生成带时间戳的 bag 目录。检查最新生成的 smoke bag：

```bash
export SMOKE_BAG=$(ls -td /tmp/daaam_coda_loader_smoke_*.bag | head -1)
ros2 bag info "$SMOKE_BAG"
```

期望有 1 条 `/cam0/rgb_image`、1 条 `/cam0/depth_image`、1 条 `/cam0/camera_info`、1 条 `/tf` 和 1 条 `/tf_static`。

## 3. 启动 DAAAM + Hydra

打开终端 1，启动 pipeline：

```bash
cd /home/user/Code/DAAAM
source ~/ros2_ws/.venv/bin/activate
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
source ~/.config/daaam/daaam.env

ros2 launch daaam_ros coda_daaam_hydra.launch.yaml \
  scene:=coda_sequence_0 \
  exit_after_clock:=true
```

看到这些信息后，说明主要模型和 pipeline 已经起来：

- `Initialized FastSAM ... on cuda`
- `Initialized BotSort tracker`
- `Pipeline orchestrator started successfully`
- Hydra 显示 `Waiting for CameraInfo on /cam0/camera_info`

注意：`sam_model` 默认写成 `fastsam/FastSAM-x-640x480.engine`。不要手动传 `checkpoints/fastsam/...`，否则会被内部路径逻辑拼成 `checkpoints/checkpoints/...`。

## 4. 播放 bag

打开终端 2，播放完整 bag：

```bash
cd /home/user/Code/DAAAM
source ~/ros2_ws/.venv/bin/activate
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash

ros2 bag play "$CODA_BAG" --clock -p --qos-profile-overrides-path ~/.tf_overrides.yaml
```

等终端 1 的模型加载完成后，在终端 2 按空格开始播放。完整序列会跑较久。

如果只是做快速 smoke test，可以不暂停并限制播放时间：

```bash
timeout 20s ros2 bag play "$CODA_BAG" --clock --qos-profile-overrides-path ~/.tf_overrides.yaml
```

当前 smoke test 已验证 20 秒播放能让 DAAAM 处理到 144 帧，并输出一个运行目录。

## 5. 找到输出目录

pipeline 输出位于：

```bash
ls -td output/coda/out_* | head -1
```

一次成功运行至少会写出：

- `dsg.json`
- `corrections.yaml`
- `background_objects.yaml`
- `pipeline_config.yaml`
- `performance_statistics.csv`

把最新目录设为变量：

```bash
export RUN_DIR=$(ls -td output/coda/out_* | head -1)
echo "$RUN_DIR"
```

## 6. 后处理、聚类和区域摘要

如果需要从新运行的 `dsg.json` 生成可查询的最终 DSG，按顺序运行：

```bash
python scripts/postprocess_scene_graph.py \
  --data-dir "$RUN_DIR" \
  --sentence-model-name sentence-transformers/sentence-t5-xl
```

```bash
ros2 launch daaam_ros cluster_places.launch.yaml \
  data_dir:="$RUN_DIR"
```

```bash
python scripts/summarize_regions.py \
  --data-dir "$RUN_DIR" \
  --openai-api-key ${OPENAI_API_KEY:-$DAAAM_API_KEY} \
  --base-url ${OPENAI_BASE_URL:-$DAAAM_BASE_URL} \
  --model-name ${DAAAM_MODEL_NAME:-gpt-5-nano} \
  --n-samples 20
```

如果只是想马上体验查询和可视化，也可以直接使用当前已经处理好的输出：

```bash
export READY_RUN=/home/user/Code/DAAAM/output/coda/out_20260610_215014
```

该目录已经包含 `clustered_dsg_with_summaries.json`。

## 7. 查询场景图

```bash
python scripts/demo_query.py \
  --dsg-path "${READY_RUN:-$RUN_DIR}/clustered_dsg_with_summaries.json" \
  --seq-id 0 \
  --openai-api-key ${OPENAI_API_KEY:-$DAAAM_API_KEY} \
  --base-url ${OPENAI_BASE_URL:-$DAAAM_BASE_URL} \
  --model-name ${DAAAM_MODEL_NAME:-gpt-5-mini}
```

成功后会进入 REPL：

```text
Scene graph loaded (... nodes). Model: ...
Type your question (empty line or Ctrl+C to quit).
>
```

可以输入类似：

```text
What objects are near the door?
```

## 8. 可视化场景图

不打开 GUI，只验证可视化数据能加载：

```bash
python scripts/run_static_visualizer.py \
  --dsg "${READY_RUN:-$RUN_DIR}/clustered_dsg_with_summaries.json" \
  --color-map config/labels_pseudo.csv \
  --no-spawn
```

打开 Rerun 原生 viewer：

```bash
python scripts/run_static_visualizer.py \
  --dsg "${READY_RUN:-$RUN_DIR}/clustered_dsg_with_summaries.json" \
  --color-map config/labels_pseudo.csv \
  --spawn
```

导出一个可分享的 Rerun `.rrd` 文件：

```bash
python scripts/run_static_visualizer.py \
  --dsg "${READY_RUN:-$RUN_DIR}/clustered_dsg_with_summaries.json" \
  --color-map config/labels_pseudo.csv \
  --final-preset coda \
  --save-rrd "${READY_RUN:-$RUN_DIR}/coda_final_dsg.rrd"
```

`--final-preset coda` 会隐藏密集节点标签、降低层间 Z 偏移、抽稀 interlayer edges、按 region 单独记录 traversability，并写入 `world/dsg/summary` 摘要面板。验证并打开：

```bash
rerun rrd verify "${READY_RUN:-$RUN_DIR}/coda_final_dsg.rrd"
rerun "${READY_RUN:-$RUN_DIR}/coda_final_dsg.rrd"
```

导出动态构图版 `.rrd`，适合演示“mesh -> rooms -> regions -> objects -> final DSG”的逐步构建过程：

```bash
python scripts/run_static_visualizer.py \
  --dsg "${READY_RUN:-$RUN_DIR}/clustered_dsg_with_summaries.json" \
  --color-map config/labels_pseudo.csv \
  --final-preset coda \
  --dynamic-composition \
  --dynamic-bins 24 \
  --save-rrd "${READY_RUN:-$RUN_DIR}/coda_dynamic_dsg.rrd"
```

打开后在 Rerun 的 `composition_step` 时间轴上播放：

```bash
rerun rrd verify "${READY_RUN:-$RUN_DIR}/coda_dynamic_dsg.rrd"
rerun "${READY_RUN:-$RUN_DIR}/coda_dynamic_dsg.rrd"
```

导出传感器时间轴版 `.rrd`，适合按真实相对观测时间播放地图增长。mesh 会按顶点 `first_seen_timestamp` 切成 face chunks 并沿 `sensor_time` 累积出现；rooms 作为静态上下文，objects、background objects、traversability nodes/edges 也会沿同一时间轴累积出现：

```bash
python scripts/run_static_visualizer.py \
  --dsg "${READY_RUN:-$RUN_DIR}/clustered_dsg_with_summaries.json" \
  --color-map config/labels_pseudo.csv \
  --final-preset coda \
  --sensor-timeline \
  --sensor-bins 48 \
  --save-rrd "${READY_RUN:-$RUN_DIR}/coda_sensor_timeline_dsg.rrd"
```

打开后在 Rerun 的 `sensor_time` 时间轴上播放：

```bash
rerun rrd verify "${READY_RUN:-$RUN_DIR}/coda_sensor_timeline_dsg.rrd"
rerun "${READY_RUN:-$RUN_DIR}/coda_sensor_timeline_dsg.rrd"
```

## 常见问题

### `No module named rclpy._rclpy_pybind11`

通常是 conda base 的 Python 3.13 抢了 `python3`。重新按这个顺序加载：

```bash
source ~/ros2_ws/.venv/bin/activate
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
```

然后确认：

```bash
which python3
python3 --version
python3 -c "import rclpy, pydantic"
```

### `FastSAM checkpoint not found: ... checkpoints/checkpoints/...`

不要把 `sam_model` 传成 `checkpoints/fastsam/...`。使用默认值 `fastsam/FastSAM-x-640x480.engine`，或传相对于 `checkpoints/` 的路径。

### bag 播放后 pipeline 一直等 `CameraInfo`

确认播放命令带了：

```bash
--clock --qos-profile-overrides-path ~/.tf_overrides.yaml
```

如果用了 `-p`，需要在 bag 播放终端按空格开始。

### 查询时看到部分对象缺少 `description`

当前已处理数据中有少量对象缺少 `description` 字段，会打印告警，但查询 demo 仍能启动并进入 REPL。
