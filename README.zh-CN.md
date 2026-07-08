# DAAAM + UQ：带不确定性量化的实时时空语义记忆

> 本仓库在 [MIT-SPARK/DAAAM](https://github.com/MIT-SPARK/DAAAM)（CVPR 2026，*Describe Anything, Anywhere, at Any Moment*）基础上，实现并集成了 **UQ-DAAAM**（*Remember with Confidence: Uncertainty Quantification for Spatio-temporal Memory with Probabilistic Guarantees*）的对象级语义不确定性量化与主动精化能力。

<p align="center">
  <img src="assets/Title_Figure_compressed.drawio.png" alt="DAAAM Overview"/>
</p>

以基础模型优先的实时机器人建图：SAM/FastSAM 分割 + BotSort 跟踪 + VLM(DAM) grounding 输入到 [Hydra](https://github.com/MIT-SPARK/Hydra)，在线构建 3D 动态场景图（DSG）。**本 fork 进一步为每个对象赋予显式的语义不确定性分数，并在固定查询预算内主动为"不确定"的对象补采高质量视角、融合多视角描述**，从而让 4D 记忆更可靠、下游问答更准确。

---

## 目录

- [相比上游 MIT-SPARK/DAAAM 的新增功能](#相比上游-mit-sparkdaaam-的新增功能)
- [整体数据流](#整体数据流)
- [新增功能详解](#新增功能详解)
- [端到端验证结果](#端到端验证结果)
- [快速开始](#快速开始)
- [新增文件结构](#新增文件结构)
- [配置说明](#配置说明)
- [引用](#引用)

---

## 相比上游 MIT-SPARK/DAAAM 的新增功能

上游 DAAAM 把 VLM 描述当作"可信预言机"，给每个对象分配**单一**代表视角、存一条描述，无法判断某条记忆是否可靠。本 fork 新增以下能力（对应 UQ-DAAAM 论文四大模块）：

| 新增能力 | 说明 | 主要代码 |
|---|---|---|
| **① 多视角帧分配** | 将分配 BLP 的约束由"每对象 1 帧"松弛为"每对象 r 帧"（默认 r=3），并透出视角质量 `q_ij` 与可行候选视角 | [`assignment/workers/min_frames*.py`](src/daaam/assignment/workers/) |
| **② 对象级语义不确定性** | 计算 `u = log det S`（多视角 caption 嵌入的加权 Gram 矩阵对数行列式），并用 DAM 逐 token log 概率得到非相干性权重 γ | [`uncertainty/metrics.py`](src/daaam/uncertainty/metrics.py) |
| **③ 预算内主动视角精化** | 对 `u > τ` 的不确定对象，按 `q_ij` 选 top-B 候选视角重查 VLM，用 **Schur 补闭式一步更新** 在线降低不确定性（无需重解 BLP） | [`uncertainty/refiner.py`](src/daaam/uncertainty/refiner.py) |
| **④ 多视角描述融合** | 用约束式 LLM 聚合：按采集阶段排序、冲突时优先精化视角、仅初始视角分歧时保留"white or gray"式歧义、禁止臆造 | [`uncertainty/fusion.py`](src/daaam/uncertainty/fusion.py) |
| **⑤ 不确定性入图** | 将 `uncertainty` / `fused_caption` 写入 DSG 对象节点 metadata，供检索与问答使用 | [`scene_graph/services.py`](src/daaam/scene_graph/services.py) |
| **⑥ 离线精化脚本** | 读取运行产物做完整"UQ→真实重采样→融合→写回"，产出 `dsg_uq.json` | [`scripts/uq_refine_scene_graph.py`](scripts/uq_refine_scene_graph.py) |
| **⑦ 校准与统计** | 阈值 τ 按不确定性分布分位数校准；输出 `object_views.json` / `uq_stats.yaml`（标记数、URR、平均 Δu） | [`uncertainty/calibration.py`](src/daaam/uncertainty/calibration.py) |
| **⑧ Docker 打包** | 提供 base/runtime Dockerfile、compose 与 API 服务骨架 | [`docker/`](docker/) |

一句话：**上游负责"物体是什么、在哪里、如何组成地图"；本 fork 额外回答"这条描述有多可信、要不要再看几眼、多视角看法如何融为一句话"。**

---

## 整体数据流

```mermaid
flowchart LR
    Seg[FastSAM 分割] --> Trk[BotSort 跟踪]
    Trk --> BLP["分配 BLP<br/>sum(y_ij)==r 多视角"]
    BLP -->|"每对象 r 个(帧,mask) + q_ij"| G["DAM Grounding<br/>多 caption + 逐token logprob"]
    G --> UQ["UQ 核心<br/>Z=RΓ, S=ZᵀZ+λI, u=logdet S"]
    UQ -->|"u > τ"| R["主动精化<br/>按 q_ij 选 top-B + Schur 在线更新"]
    R --> F["LLM 融合<br/>阶段感知 / 保留歧义 / 禁臆造"]
    UQ -->|"u ≤ τ"| F
    F --> DSG["写回 DSG 节点<br/>uncertainty / fused_caption"]
    G --> Hydra["Hydra 建图<br/>几何 + 层级 DSG"]
    Hydra --> DSG
```

---

## 新增功能详解

### ① 多视角帧分配
分配阶段的二进制线性规划（BLP）目标 `∑ q_ij·y_ij` 不变（仍偏好高质量视角），但把"每个对象恰好选 1 帧"改为"每个对象选 `r_j = min(r, 可见帧数)` 帧"，贪心回退也改为多覆盖。每个 `(帧, 对象)` 的视角质量启发式 `q_ij`（居中度 + 尺寸）与"可行但未选中"的候选视角一并透出，供后续精化排序与持久化。

### ② 对象级语义不确定性
对每个对象的多视角 caption：
- 用句向量编码并 L2 归一化得 `r_ij`；
- 由 DAM 逐 token log 概率算非相干性权重 `γ_ij = exp(α(1−p_ij))`（`p=exp(平均logprob)`；`α=0` 退化为 1）；
- 构造加权证据 `Z = R·diag(γ)`、散度矩阵 `S = ZᵀZ + λI`；
- 不确定性 `u = log det S`（`numpy.linalg.slogdet`）。

`u` 越大表示跨视角越不一致或单视角越不可信。

### ③ 预算内主动视角精化
对 `u > τ` 的对象，按 `q_ij` 排序取 top-B 候选视角（默认 B=2），重查 VLM 得到新 caption，并用**闭式 Schur 补一步更新**在线调整不确定性（Sherman–Morrison 增量更新逆矩阵，避免重算）：

```
b = Zᵀz_new,  η = bᵀS⁻¹b,  s = γ_new² + λ − η,  Δu = log(s)
```

当 `u ≤ τ` / 预算耗尽 / 无候选视角时停止（论文算法 1）。在线路径在关机时做评分+融合；完整"真实重采样"由离线脚本执行。

### ④ 多视角描述融合
用 `qwen3.7-plus`（或任意 OpenAI 兼容网关模型）做结构化融合，输出 `{fused_caption, facts_used, facts_omitted}`：初始视角在前、精化视角在后；冲突时采信精化视角；仅初始视角分歧时保留歧义；只使用至少一条源 caption 出现过的信息。提示词见 [`config/prompt_templates/caption_fusion_system.txt`](config/prompt_templates/caption_fusion_system.txt)。

---

## 端到端验证结果

在真实全栈环境（ROS2 Jazzy + Hydra/Khronos/spark_dsg + DAM-3B + RTX 4090）用 **CODa + ZED 双数据集**验证：

| 指标 | CODa（300 帧） | ZED（300 帧） |
|---|---|---|
| 多视角对象 / 平均视角数 | 93 / **3.06**（全部 ≥2） | 8 / **4.0**（全部 ≥2） |
| 真实逐 token logprob 覆盖 | **285/285**，γ∈[1.0, 1.23] | **32/32** |
| 候选视角 | 全非空，均值 33.9 | 非空 |
| 被标记对象（u>τ） | 19 | 2 |
| DSG 节点写回 uncertainty/fused | 23/24 | Hydra 自持 DSG |
| 分配/UQ 开销 | 全程约 140ms（<1%） | — |

**离线真实重采样（CODa）**：被标记 19 个对象 → 全部精化，**URR=100%，平均 Δu=−2.29**，`u` 从 −8.36 降到 −8.82，产出 `dsg_uq.json`。

**融合定性**：对「air vent / signboard / 精化=dark-framed window」冲突，正确输出 *"a dark-framed window with tinted glass"* 并丢弃初始误判——与论文定性例一致。

---

## 快速开始

> 完整环境（ROS2 + Hydra + 模型）搭建见 [INSTALL.zh-CN.md](INSTALL.zh-CN.md) 与 [QUICKSTART.zh-CN.md](QUICKSTART.zh-CN.md)。以下命令在已配置好的 ROS2 venv 中执行。

### 1) 带 UQ 的在线建图（CODa，全栈 Hydra）

```bash
python scripts/run_pipeline.py /path/to/coda-devkit/data \
  --config config/pipeline_config_coda.yaml \
  --dataset-type CodaDataset --sequence 0 --camera-id cam0 \
  --depth-source 3d_raw_estimated --max-frames 300 \
  --hydra-config-path <daaam_ros>/config/hydra_config/coda_dataset_khronos.yaml \
  --zmq-url none --output-dir output/uq_coda
```

产物目录含 `dsg.json`、`corrections.yaml`、`object_views.json`、`uq_stats.yaml`；对象节点带 `uncertainty` / `fused_caption`。

### 2) 离线主动精化（真实重采样 + 融合）

```bash
python scripts/uq_refine_scene_graph.py --data-dir output/uq_coda/out_* \
  --enable-acquire --frames-dir /path/to/coda-devkit/data/2d_rect/cam0/0 \
  --fusion-model qwen3.7-plus \
  --sentence-model sentence-transformers/sentence-t5-xl --budget 2 --percentile 20
```

输出 `dsg_uq.json`（写回 fused 描述 + 不确定性）、`object_views_refined.json`、`uq_stats.yaml`。

### 3) 单元测试

```bash
python -m pytest tests/test_uncertainty.py -v   # UQ 核心 12 项
```

---

## 新增文件结构

```
src/daaam/uncertainty/          # UQ 核心库（新增）
├── metrics.py                  # γ 权重、S=ZᵀZ+λI、u=logdet S、Schur 一步更新、RunningUncertainty
├── calibration.py              # 阈值 τ 分位数校准 + 归一化统计
├── refiner.py                  # 预算内主动视角精化（可注入 view_query_fn）
└── fusion.py                   # 阶段感知结构化 LLM 融合

scripts/uq_refine_scene_graph.py           # 离线 UQ→重采样→融合→写回 dsg_uq.json
tests/test_uncertainty.py                  # UQ 核心单测
config/prompt_templates/caption_fusion_system.txt  # 融合系统提示词
docker/                                     # 容器化打包（base/runtime/compose/api）
```

主要改动文件：`assignment/{models,workers/*}.py`、`grounding/{models,workers/dam_grounding}.py`、`query_manager/dam/services.py`（logprob 钩子）、`scene_graph/services.py`（合并/重算/持久化/写回）、`pipeline/{models,orchestrator}.py`、`config.py` 与 `config/pipeline_config_coda.yaml`（新增 `uncertainty:` 配置块）。

---

## 配置说明

在 `config/pipeline_config_coda.yaml` 中新增 `uncertainty:` 配置块（启用后自动下发到分配/grounding 子配置）：

```yaml
uncertainty:
  enable: true
  alpha: 1.0            # 非相干性权重缩放（0 关闭 γ）
  lam: 1.0e-8           # log-det 正则常数 λ
  views_per_object: 3   # 每对象代表视角数 r
  min_views_per_object: 2
  budget_B: 2           # 每对象精化预算（离线采集）
  percentile: 20        # 触发精化的不确定性 top-分位
  threshold_tau: null   # 显式阈值（设置后覆盖 percentile）
  calibration_path: null
  fuse_online: true     # 关机时融合多视角 caption
  fusion_model: "qwen3.7-plus"  # 需在所配置的 OpenAI 兼容网关上可用
  refinement_timeout: 300.0
```

---

## 引用

本 fork 的方法基于以下两篇论文，请一并引用：

**DAAAM（基础系统）**

```bibtex
@article{Gorlo2025DAAAM,
      title={Describe Anything Anywhere At Any Moment},
      author={Nicolas Gorlo and Lukas Schmid and Luca Carlone},
      year={2025},
      eprint={2512.00565},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2512.00565}
}
```

**UQ-DAAAM（本 fork 实现的不确定性量化扩展）**

> Harry Zhang, Nicolas Gorlo, Luca Carlone, *"Remember with Confidence: Uncertainty Quantification for Spatio-temporal Memory with Probabilistic Guarantees"*.

---

- 上游仓库：[MIT-SPARK/DAAAM](https://github.com/MIT-SPARK/DAAAM)（BSD-3-Clause）
- ROS 2 接口：[DAAAM-ROS](https://github.com/MIT-SPARK/DAAAM-ROS)
- 文档：**[安装](INSTALL.zh-CN.md) · [运行](RUNNING.zh-CN.md) · [代码库](CODEBASE.md) · [快速开始](QUICKSTART.zh-CN.md)**

> 上游工作受 ARL DCIST 与 ONR RAPID 项目支持。
