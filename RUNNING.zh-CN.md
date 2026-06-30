# 运行 DAAAM

本指南覆盖完整的 CODa 数据集工作流：下载数据、创建 ROS bag、运行 pipeline、后处理和可视化。

## 1. 下载 CODa 数据集

克隆 [CODa-devkit](https://github.com/ut-amrl/coda-devkit) 并下载一个序列：

```bash
git clone git@github.com:ut-amrl/coda-devkit.git
cd coda-devkit

# 下载序列 0（约 15 GB）
python scripts/download_split.py -d /path/to/CODa -t sequence -se 0
```

也可以使用预定义 split（`tiny`、`small`、`medium`、`full`）；详见 devkit README。

为方便使用，设置数据集根目录：

```bash
export CODA_ROOT_DIR=/path/to/CODa
```

在这台工作站上，已验证的 CODa 根目录是：

```bash
export CODA_ROOT_DIR=/home/user/Code/coda-devkit/data
```

下载后的预期目录结构：

```
CODa/
├── 2d_rect/          # 校正后的相机图像
│   ├── cam0/
│   │   └── <seq>/    # 编号帧：000000.png, 000001.png, ...
│   └── cam1/
├── 3d_raw/           # 不要使用；该深度位于不同参考坐标系，无法用于本 pipeline
│   ├── cam0/
│   └── cam0_undist/
├── calibrations/     # 每个序列的相机内参与外参
│   └── <seq>/
├── poses/
│   └── dense_global/ # 全局位姿估计（用于 TF）
└── timestamps/       # 每个序列的时间戳文件
```

## 1.5 深度估计（可选）

对于 CODa 数据集，可以通过 `cam0` 和 `cam1` 之间的双目视差来估计深度。
在我们的实验中，我们使用 [FoundationStereo](https://github.com/NVlabs/FoundationStereo) 预先估计深度。
下面提供使用该模型运行深度估计的说明。
脚本位置：[run_coda_depth_estimation.py](https://github.com/nicogorlo/FoundationStereo/blob/master/scripts/run_coda_depth_estimation.py)

```bash
cd /home/user/Code/FoundationStereo
pip install -r requirements.txt --no-build-isolation --no-deps
pip install xformers==0.0.33 --index-url https://download.pytorch.org/whl/cu128
python scripts/run_coda_depth_estimation.py \
  --dataset_folder $CODA_ROOT_DIR \
  --sequence_id 0
```

关键参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--dataset_folder` | *（必需）* | CODa 数据集根路径 |
| `--sequence_id` | *（必需）* | CODa 序列编号 |
| `--save_format` | `png` | 输出格式（`png` 或 `npz`） |
| `--depth_skip` | `1` | 每 N 帧处理一次 |
| `--batch_size` | `1` | 并行校正 batch 大小 |

这会将深度图写入 `CODa/3d_raw_estimated/`（或配置的输出目录）。下一步中，dataloader 会通过 `depth_source:=3d_raw_estimated` 读取该目录。

## 3. 创建 ROS Bag

dataloader 节点读取原始 CODa 文件，并将其发布为 ROS topic；也可以选择录制为 bag（推荐选项）：

```bash
source ~/ros2_ws/.venv/bin/activate
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash

ros2 launch daaam_ros dataloader_coda_with_depth.launch.yaml \
  sequence:=0 \
  dataset_path:=${CODA_ROOT_DIR} \
  bag_path:=${CODA_ROOT_DIR}/coda_0_with_depth.bag \
  depth_source:=3d_raw_estimated
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `sequence` | `0` | CODa 序列编号 |
| `dataset_path` | `/path/to/coda/data/` | CODa 数据集根目录 |
| `bag_path` | 自动生成 | 输出 `.bag` 路径 |
| `depth_source` | `3d_raw_estimated` | 深度源目录名称 |
| `framerate` | `1000.0` | 播放速率（Hz） |
| `start_frame` | `0` | 第一帧索引 |
| `end_frame` | `-1` | 最后一帧索引（`-1` 表示全部） |
| `stride` | `1` | 帧步长 |

发布的 topic：

| Topic | 类型 |
|---|---|
| `/coda/cam0/rgb_image` | `sensor_msgs/Image` |
| `/coda/cam0/depth_image` | `sensor_msgs/Image` |
| `/coda/cam0/camera_info` | `sensor_msgs/CameraInfo` |
| `/tf` | 位姿变换 |

默认情况下，图像会被调整为 640×480（裁剪缩放，并保持宽高比）。

### TF Override

CODa bag 使用 `TRANSIENT_LOCAL` durability 发布 `/tf_static`，这可能会被在 bag 启动后才启动的节点错过。在 `~/.tf_overrides.yaml` 创建 QoS override 文件：

```yaml
/tf_static: {depth: 1, durability: transient_local}
```

然后在启动前设置环境变量：

```bash
export ROS_STATIC_TRANSFORM_BROADCASTER_QOS_OVERRIDES=~/.tf_overrides.yaml
```

## 4. 使用 ROS 2 运行

同时启动 DAAAM + Hydra，然后在第二个终端播放 bag：

```bash
# 终端 1：启动 pipeline
source ~/ros2_ws/.venv/bin/activate
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
ros2 launch daaam_ros coda_daaam_hydra.launch.yaml scene:=coda_sequence_0

# 终端 2：播放 bag
source ~/ros2_ws/.venv/bin/activate
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
ros2 bag play /path/to/CODa/coda_0_with_depth.bag --clock -p --qos-profile-overrides-path ~/.tf_overrides.yaml
```

所有内容加载完成后，在 bag 上按空格键开始播放。
注意！传入 `--clock` 和 `--qos-profile-overrides-path ~/.tf_overrides.yaml` 很重要。

关键 launch 参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `scene` | `coda_sequence_0` | 场景标识符（用于输出目录命名） |
| `depth_scale` | `1000.0` | 深度图缩放因子（mm → m） |
| `sam_model` | `fastsam/FastSAM-x-640x480.engine` | SAM 模型路径（`.engine` 或 `.pt`） |
| `sam_imgsz` | `480,640` | SAM 输入分辨率 `H,W` |
| `grounding_worker` | `dam_multi_image` | Grounding 后端 |
| `assignment_worker` | `min_frames_max_size` | 帧选择策略 |
| `num_grounding_workers` | `1` | 并行 grounding worker 数量 |
| `query_interval_frames` | `120` | 两次 grounding 查询之间的帧数 |
| `min_obs_per_track` | `8` | track 在 grounding 前所需的最少观测数 |
| `depth_lb` | `0.05` | 最小有效深度（m） |
| `depth_ub` | `20.0` | 最大有效深度（m） |
| `exit_after_clock` | `true` | bag 结束时关闭 |

## 5. 不使用 ROS 2 运行

!WARNING! 这种方式可能比较脆弱，并不是运行该 pipeline 的首选方式，因为 hydra Python bindings 的维护活跃度较低。如果遇到错误，请尝试使用 ROS2 [DAAAM-ROS](https://github.com/MIT-SPARK/DAAAM-ROS) 接口。

独立 pipeline 脚本可以直接读取图像序列或 rosbag：

```bash
python scripts/run_pipeline.py /path/to/dataset \
  --hydra-config coda_dataset_khronos \
  --dataset-type ImageSequenceDataset \
  --target-fps 10 \
  --output-dir output/my_run
```

关键 CLI 参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `data_path` | *（必需）* | 数据集路径（文件夹或 rosbag） |
| `--config` | `config/pipeline_config.yaml` | Pipeline 配置文件 |
| `--config-overrides` | | Key=value override（例如 `workers.num_grounding_workers=8`） |
| `--dataset-type` | `ImageSequenceDataset` | 数据集加载器类 |
| `--hydra-config-path` | `coda_dataset_khronos.yaml` | Hydra 集成配置 |
| `--sam-model` | `fastsam/FastSAM-s.pt` | SAM 模型路径 |
| `--sentence-embedding-model` | `sentence-transformers/sentence-t5-large` | 后处理使用的 embedding 模型 |
| `--target-fps` | | 目标处理帧率 |
| `--max-frames` | | 最大处理帧数 |
| `--depth-scale` | `1.0` | 深度缩放因子 |
| `--depth-lb` / `--depth-ub` | `0.25` / `5.0` | 有效深度范围（m） |
| `--num-grounding-workers` | `4` | 并行 grounding worker 数量 |
| `--grounding-worker` | `dam_multi_image` | Grounding 后端 |
| `--assignment-worker` | `min_frames_max_size` | 帧选择策略 |
| `--output-dir` | 自动生成 | 输出目录 |
| `--save-images` | `false` | 保存分割可视化帧 |
| `--dry-run` | `false` | 加载配置/数据集但不运行 |

## 6. 后处理

### Sentence Embeddings

对于显存较小的 GPU，在运行 DAAAM pipeline 时直接加载 sentence embedding 模型（例如 T5-xl）可能会比较困难。因此默认情况下，我们在运行结束后再计算 sentence embedding 向量。如果 ROS2 launch 文件中设置了 `sentence_embedding_model`，则可以跳过此步骤。

pipeline 结束后，为下游任务（例如 NaVQA）更新带有 sentence embeddings 的 DSG：

```bash
python scripts/postprocess_scene_graph.py \
  --data-dir output/my_run \
  --sentence-model-name sentence-transformers/sentence-t5-xl
```

从 `--data-dir` 读取 `dsg.json`、`corrections.yaml` 和 `background_objects.yaml`。写出 `dsg_updated.json`，并为所有 object node 添加 sentence embeddings。

### Cluster Places

目前，将 places 聚类为具有语义意义的区域是在后处理阶段运行的。未来该步骤会集成到 pipeline 流程中。
要对 places 进行聚类，运行：

```bash
ros2 launch daaam_ros cluster_places.launch.yaml data_dir:=/path/to/output/data/dir/
```

这会读取 `dsg_updated.json` 文件，并保存 `clustered_dsg.json`。

### Region Summaries

为 room/region node 生成基于 LLM 的自然语言摘要：

```bash
python scripts/summarize_regions.py \
  --data-dir output/my_run \
  --openai-api-key $OPENAI_API_KEY \
  --model-name gpt-5-nano \
  --n-samples 20
```

使用 farthest-first sampling 确保每个 region 内的语义多样性。写出 `region_summaries.yaml` 和 `clustered_dsg_with_summaries.json`。

## 7. 可视化

使用基于 Rerun 的静态可视化工具查看最终场景图（需要 rerun-sdk）：

```bash
python scripts/run_static_visualizer.py \
  --dsg output/my_run/dsg_updated.json \
  --color-map config/labels_pseudo.csv \
  --spawn
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--dsg` | | DSG JSON 文件路径 |
| `--color-map` | `config/labels_pseudo.csv` | 标签颜色映射 |
| `--gt-dsgs` | | 用于比较的 ground truth DSG |
| `--log-object-meshes` | `false` | 记录单个 object mesh |
| `--spawn` / `--no-spawn` | `--spawn` | 自动打开 Rerun viewer |
| `--save-rrd` | | 将可视化结果保存为单个 Rerun `.rrd` 文件 |
| `--final-preset` | `none` | 最终展示 preset；`coda` 会隐藏密集标签、抽稀 interlayer edges、按 region 分组并写入摘要面板 |
| `--show-node-labels` / `--hide-node-labels` | `--show-node-labels` | 控制节点标签显示 |
| `--summary-panel` | `false` | 在 Rerun 中写入 `world/dsg/summary` markdown 摘要 |
| `--dynamic-composition` | `false` | 在 `composition_step` 时间轴上按 mesh、rooms、regions、objects、final DSG 分阶段记录 |
| `--dynamic-bins` | `24` | 动态构图时 object/background nodes 的时间分桶数量 |
| `--sensor-timeline` | `false` | 在 `sensor_time` 时间轴上按真实相对观测时间累积绘制地图；mesh 也会按顶点 first-seen 时间分块增长 |
| `--sensor-bins` | `60` | 传感器时间轴的等间隔时间分桶数量 |
| `--z-offset-objects` | `0.0` | object layer 的 Z 偏移 |
| `--z-offset-places` | `10.0` | places layer 的 Z 偏移 |
| `--z-offset-rooms` | `20.0` | rooms layer 的 Z 偏移 |

导出 CODa 最终结果为单个 `.rrd` 文件：

```bash
python scripts/run_static_visualizer.py \
  --dsg output/coda/out_20260610_215014/clustered_dsg_with_summaries.json \
  --color-map config/labels_pseudo.csv \
  --final-preset coda \
  --save-rrd output/coda/out_20260610_215014/coda_final_dsg.rrd
```

验证并打开：

```bash
rerun rrd verify output/coda/out_20260610_215014/coda_final_dsg.rrd
rerun output/coda/out_20260610_215014/coda_final_dsg.rrd
```

导出动态构图版 `.rrd`：

```bash
python scripts/run_static_visualizer.py \
  --dsg output/coda/out_20260610_215014/clustered_dsg_with_summaries.json \
  --color-map config/labels_pseudo.csv \
  --final-preset coda \
  --dynamic-composition \
  --dynamic-bins 24 \
  --save-rrd output/coda/out_20260610_215014/coda_dynamic_dsg.rrd
```

打开后使用 Rerun 的 `composition_step` 时间轴播放构图过程：

```bash
rerun rrd verify output/coda/out_20260610_215014/coda_dynamic_dsg.rrd
rerun output/coda/out_20260610_215014/coda_dynamic_dsg.rrd
```

导出传感器时间轴版 `.rrd`。该模式会按顶点 `first_seen_timestamp` 将 mesh 切成 face chunks，避免第一帧直接显示完整最终 mesh：

```bash
python scripts/run_static_visualizer.py \
  --dsg output/coda/out_20260610_215014/clustered_dsg_with_summaries.json \
  --color-map config/labels_pseudo.csv \
  --final-preset coda \
  --sensor-timeline \
  --sensor-bins 48 \
  --save-rrd output/coda/out_20260610_215014/coda_sensor_timeline_dsg.rrd
```

打开后使用 Rerun 的 `sensor_time` 时间轴播放真实相对观测时间下的地图增长：

```bash
rerun rrd verify output/coda/out_20260610_215014/coda_sensor_timeline_dsg.rrd
rerun output/coda/out_20260610_215014/coda_sensor_timeline_dsg.rrd
```

## 8. Pipeline 输出

pipeline 会将结果写入输出目录（默认：`output/out_<timestamp>/`）：

| 文件 | 说明 |
|---|---|
| `dsg.json` | 最终动态场景图（Hydra 格式） |
| `corrections.yaml` | 包含时间历史的全部语义修正 |
| `background_objects.yaml` | 背景 object layer（经过深度过滤、但不在 Hydra DSG 中的 objects） |
| `keyframe_annotations.yaml` | 每个 keyframe 的 annotation 数据 |
| `pipeline_config.yaml` | 所使用 pipeline 配置的快照 |
| `performance_statistics.csv` | 每帧 timing 统计 |
| `grounding_images/` | 保存的 grounding 可视化（如果 `save_grounding_images: true`） |
| `logs/` | Pipeline 日志文件 |

## 9. Agentic Scene Understanding

使用 agentic scene understanding pipeline 交互式查询场景图。需要已完成的 DSG（来自 §8）和 OpenAI API key。

```bash
cd scripts

python demo_query.py \
  --dsg-path /path/to/output/dsg_updated.json \
  --seq-id 0 \
  --model-name gpt-5-mini
```

这会启动一个 REPL，你可以在其中用自由形式提问场景相关问题（例如 "What objects are near the door?"）。agent 会通过对场景图进行 tool-calling 来回答。
