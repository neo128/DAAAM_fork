# ZED-M data 数据快速开始

本文面向这组数据：



## FoundationStereo-深度估计

对于数据集，可以通过 `cam0` 和 `cam1` 之间的双目视差来估计深度。
使用 [FoundationStereo](https://github.com/NVlabs/FoundationStereo) 预先估计深度。
下面提供使用该模型运行深度估计的说明。
脚本位置：[run_coda_depth_estimation.py](https://github.com/nicogorlo/FoundationStereo/blob/master/scripts/run_coda_depth_estimation.py)




```bash
cd /home/user/Code/FoundationStereo
pip install -r requirements.txt --no-build-isolation --no-deps
pip install xformers==0.0.33 --index-url https://download.pytorch.org/whl/cu128


conda activate foundation_stereo
export ZEDM_DATA_root=/home/user/datasets/zedm_daaam_ui/zed260616-124558

python scripts/run_coda_depth_estimation.py \
  --dataset_folder "$ZEDM_DATA_root" \
  --sequence_id 000000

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


结论先说清楚：这组数据结构完整，能被 DAAAM 的 `ImageSequenceDataset` 直接读取，也已经验证可以跑通 DAAAM + Hydra 的短序列 smoke test。它适合用来验证流程，但如果目标是得到稳定、高质量的 room-level DSG 和后续语义查询结果，建议重采一版，因为当前 pose 中有几处明显跳变。

## Hydra

 Hydra 主要是 **3D 几何建图 + 动态场景图 DSG 后端**。它不是负责“看图起名字”的模型，语义名字是 DAM grounding 做的；Hydra 负责把 RGB-D、位姿、mask/track 这些东西融合成一个空间图。

在这个项目里可以这样分工：

```text
FoundationStereo / ZED depth  -> 提供深度
FastSAM                  -> 分割 mask
BotSort / ReID           -> 跟踪物体
DAM-3B                   -> 给物体生成文字描述
Hydra                    -> 把这些结果融合成 3D 场景图 DSG
```

Hydra 的核心作用：

1. **融合多帧 RGB-D 几何**
   用相机位姿 + 深度，把每帧局部点云/mesh 累积成全局 3D map。

2. **生成 3D object nodes**
   DAAAM 给 Hydra 提供物体 mask、track、semantic id 后，Hydra 会把多帧观测聚合成 3D object 节点，比如一个显示器、键盘、椅子的 3D bbox/mesh。

3. **维护 Dynamic Scene Graph**
   输出 `objects / places / rooms / buildings / traversability` 等层级结构。你这次结果里主要有：
   ```text
   layer 2: objects
   layer 3 partition 2: traversability
   ```

4. **输出可视化/评估产物**
   例如：
   - [backend/dsg.json](/home/user/Code/DAAAM/output/zed260616_124558_foundation_depth5/out_20260616_132728/hydra_output/backend/dsg.json)：Hydra 核心 DSG
   - [backend/mesh.ply](/home/user/Code/DAAAM/output/zed260616_124558_foundation_depth5/out_20260616_132728/hydra_output/backend/mesh.ply)：3D mesh
   - `layer_*_statistics.csv`：各图层节点变化
   - `timing_stats.csv`：Hydra 各模块耗时

5. **给 DAAAM final DSG 提供空间骨架**
   DAAAM 最终的 `out_*/dsg.json` 是在 Hydra DSG 基础上，再加 DAM 语义 correction 和 background objects。

对应代码入口大致是：

- Hydra 封装：[integration.py](/home/user/Code/DAAAM/src/daaam/hydra/integration.py)
- DAAAM/Hydra 双 pipeline runner：[runner.py](/home/user/Code/DAAAM/src/daaam/hydra/runner.py)

一句话总结：**Hydra 在项目里负责“把一堆 2D 观测变成可用的 3D 空间场景图”；DAM 负责物体叫什么，Hydra 负责物体在三维世界里是什么节点、在哪里、怎么组成地图。**



## 交互式问答

先准备环境：

```bash
cd /home/user/Code/DAAAM

source /home/user/ros2_ws/.venv/bin/activate
source /opt/ros/jazzy/setup.bash
source /home/user/ros2_ws/install/setup.bash
source /home/user/.config/daaam/daaam.env

export PYTHONPATH=src:.
```

我已经帮你生成好了 query-ready DSG：

```bash
/home/user/Code/DAAAM/output/zed260616_124558_foundation_depth5/out_20260616_132728/zed_query_dsg.json
```

启动交互式问答：

```bash
python scripts/demo_query.py \
  --dsg-path /home/user/Code/DAAAM/output/zed260616_124558_foundation_depth5/out_20260616_132728/zed_query_dsg.json \
  --start-time 0.0 \
  --openai-api-key "${OPENAI_API_KEY:-$DAAAM_API_KEY}" \
  --base-url "${OPENAI_BASE_URL:-$DAAAM_BASE_URL}" \
  --model-name "${DAAAM_MODEL_NAME:-qwen3.7-plus}"
```

进入后可以问：

```text
Find monitors in the scene.
```

或：

```text
What objects are visible in the scene?
```

非交互式跑一个问题：

```bash
printf 'Find monitors in the scene.\n\n' | python scripts/demo_query.py \
  --dsg-path /home/user/Code/DAAAM/output/zed260616_124558_foundation_depth5/out_20260616_132728/zed_query_dsg.json \
  --start-time 0.0 \
  --openai-api-key "${OPENAI_API_KEY:-$DAAAM_API_KEY}" \
  --base-url "${OPENAI_BASE_URL:-$DAAAM_BASE_URL}" \
  --model-name "${DAAAM_MODEL_NAME:-qwen3.7-plus}"
```

如果要重新生成 `zed_query_dsg.json`：

```bash
python scripts/prepare_zed_query_dsg.py \
  --run-dir /home/user/Code/DAAAM/output/zed260616_124558_foundation_depth5/out_20260616_132728 \
  --dsg-file out_20260616_132730/dsg.json \
  --corrections-file out_20260616_132730/corrections.yaml \
  --output-file zed_query_dsg.json \
  --sentence-model-name sentence-transformers/sentence-t5-large
```

### 交互式问答举例

下面用你的问题 **“给出所有显示器坐标及位置”** 举一个完整执行流。这里的“坐标”指 DSG 里 object node 的 `position=[x,y,z]`，单位米，坐标系是这次重建/轨迹使用的世界坐标系。

**输入问题**
你在交互式问答里输入：

```text
给出所有显示器坐标及位置
```

程序入口是 [scripts/demo_query.py](/home/user/Code/DAAAM/scripts/demo_query.py:205)，它会把这句话传给：

```python
agent.answer_query(TextResponse, question)
```

**第 1 步：加载地图和工具**
启动时已经加载：

```text
zed_query_dsg.json
```

这个文件里不只保存 DSG 节点，还保存了物体描述和语义向量。问答工具注册在 [registry.py](/home/user/Code/DAAAM/src/daaam/scene_understanding/tools/registry.py:69)，这类问题最核心会用：

```text
get_matching_subjects
```

它的作用是：根据文字描述，在 DSG 物体中做语义相似度检索。

**第 2 步：大模型理解问题**
大模型看到中文问题后，大概率会把目标理解成：

```text
Find all computer monitors / display screens in the scene.
```

然后它不会自己遍历 JSON，而是发起工具调用。典型工具调用类似：

```json
{
  "name": "get_matching_subjects",
  "arguments": {
    "description": "computer monitor or display screen",
    "sort_by": "relevance"
  }
}
```

这个调用逻辑在 [services.py](/home/user/Code/DAAAM/src/daaam/scene_understanding/services.py:121)：模型先返回 `function_call`，程序再执行本地工具。

**第 3 步：工具做本地语义检索**
`get_matching_subjects` 的核心在 [get_matching_subjects.py](/home/user/Code/DAAAM/src/daaam/scene_understanding/tools/get_matching_subjects.py:104)：

1. 把 query 文本 `"computer monitor or display screen"` 编成向量。
2. 取出 DSG 里每个物体的预计算向量。
3. 做点积相似度：

```python
scores = self._object_embeddings @ query_embedding
```

4. 按相似度排序。
5. 返回默认 top-k，当前配置是 20 条：[config.py](/home/user/Code/DAAAM/src/daaam/scene_understanding/config.py:45)。

每个返回对象格式大概是：

```json
{
  "id": "o(7998392938210000898)",
  "name": "A flat-panel computer monitor with a thin black bezel...",
  "position": [-0.182, -0.074, 1.985],
  "first_observed": 0.0,
  "last_observed": 3.4667,
  "is_background": true,
  "semantic_score": 0.83
}
```

**第 4 步：模型整理最终答案**
工具返回一批候选后，大模型会筛掉明显不是显示器的项，比如 “television” 或 “desk with monitor stand” 这类边界项，然后组织成自然语言答案。

基于我直接从你当前 `zed_query_dsg.json` 抽到的 monitor/screen 候选，答案会长得类似这样：

```text
场景中检测到多个显示器候选，坐标如下，单位为米：

1. 显示器，位置 [-0.182, -0.074, 1.985]
2. 显示器，位置 [-0.447, -0.017, 1.146]
3. 显示器，位置 [2.004, -0.111, 0.821]
4. 显示器，位置 [2.087, -0.069, 0.681]
5. 显示器，位置 [1.795, 0.232, 0.407]
6. 显示器，位置 [3.557, 0.185, -0.409]
7. 显示器，位置 [4.291, 0.545, -0.884]
8. 显示器，位置 [3.000, 0.154, -2.244]
9. 显示器，位置 [2.900, 0.144, -1.296]
10. 显示器，位置 [1.008, 0.005, -2.298]
...
```

**一个关键限制**
你问的是“所有显示器”，但当前交互工具默认是 **top-20 语义匹配**，不是严格 SQL 式全量过滤。你的 DSG 里我用字符串粗筛能看到约 25 个包含 `monitor/display/screen` 的候选，其中有些可能是重复观测、电视、桌面描述或误检。

所以交互式问答的真实逻辑是：

```text
中文问题
 -> 大模型转成语义检索意图
 -> 调用 get_matching_subjects
 -> 本地 DSG 向量相似度检索
 -> 返回 top-k 候选及坐标
 -> 大模型筛选/汇总成人话答案
```

如果你想要“严格列出所有 description 里含 monitor 的节点”，那最好写一个专门脚本直接遍历 DSG；如果你想要“自然语言问答”，就用现在这个交互工具。
