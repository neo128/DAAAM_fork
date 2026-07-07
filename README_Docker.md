# DAAAM Docker 使用教程

本教程介绍如何用 Docker 构建、运行、部署 DAAAM，覆盖三种场景：**部署交付**、**复现实验**、**系统集成（ROS2 + FastAPI）**。所有步骤已在 RTX 4090 / Ubuntu 24.04 / CUDA 12.8 上实测通过。

相关文件都在仓库 [`docker/`](./docker/) 目录下。

---

## 目录

- [1. 架构：三层镜像](#1-架构三层镜像)
- [2. 前置条件](#2-前置条件)
- [3. 构建镜像](#3-构建镜像)
- [4. 快速开始（三种用法）](#4-快速开始三种用法)
- [5. 离线部署到另一台电脑](#5-离线部署到另一台电脑)
- [6. 存储与镜像分层](#6-存储与镜像分层)
- [7. 常见问题与坑](#7-常见问题与坑)

---

## 1. 架构：三层镜像

镜像采用分层继承设计，上层复用下层的所有 layer：

```
daaam:base      CUDA 12.8 + ROS 2 Jazzy + 17 个仓库的 colcon 编译产物
   │            （最慢、最少变动的底座；一般不直接运行）
   ▼
daaam:runtime   + PyTorch(cu128) + 锁定的 Python 依赖 + DAAAM + .pt 权重
   │            （跑 pipeline / 复现 / ROS2 集成 / 交付都用它）
   ▼
daaam:api       + FastAPI 接口层
                （给非 ROS2 系统提供 HTTP 接口，:8000）
```

| 镜像 | 场景 | 直接运行 |
|---|---|---|
| `daaam:base` | 编译底座，依赖版本变更时才重建 | 一般否 |
| `daaam:runtime` | ①ROS2 实时/集成 ②复现实验 ③部署交付 | 是 |
| `daaam:api` | 非 ROS2 系统通过 HTTP 集成 | 是（常驻服务） |

> `daaam:api` 已包含完整 `runtime` 环境，既能起 FastAPI，也能进去跑 `ros2 launch` / `run_pipeline.py`。

---

## 2. 前置条件

| 要求 | 说明 |
|---|---|
| NVIDIA GPU + 驱动 | 显存建议 24GB+ |
| Docker + BuildKit | `docker buildx version` 可查 |
| `nvidia-container-toolkit` | GPU 容器直通的**硬前提** |
| SSH 凭证（仅构建时） | 拉取 `git@github.com:MIT-SPARK/*` 等私有仓库 |

### 安装 nvidia-container-toolkit

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker    # ⚠️ 会瞬断所有运行中的容器

# 验证：能看到 GPU
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi
```

> ⚠️ `systemctl restart docker` 会重启 docker 守护进程，**没有配置 restart 策略的容器不会自动拉起**。生产机操作前请确认。

---

## 3. 构建镜像

> 已有现成镜像（或收到离线包）的话，跳到 [第 4 节](#4-快速开始三种用法) / [第 5 节](#5-离线部署到另一台电脑)。

### 3.1 准备 SSH（构建期拉私有仓库）

```bash
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519    # 需具备 MIT-SPARK/* 等仓库访问权限
ssh -T git@github.com        # 验证认证
```

### 3.2 按顺序构建（顺序不可颠倒）

```bash
cd /path/to/DAAAM
export DOCKER_BUILDKIT=1

# ① base：最慢，clone 17 仓库 + colcon 编译（约 30–60 分钟）
#    内存 <32GB 时加 --build-arg COLCON_JOBS=2，防止 gtsam OOM
docker build -f docker/base.Dockerfile --ssh default --build-arg COLCON_JOBS=8 -t daaam:base .

# ② runtime：装 torch cu128（~2.5G）+ 依赖 + DAAAM
docker build -f docker/runtime.Dockerfile --ssh default -t daaam:runtime .

# ③ api：加 FastAPI 层（很快）
docker build -f docker/api/Dockerfile -t daaam:api .
```

### 3.3 构建后自检

```bash
# 依赖 import（无需 GPU）
docker run --rm daaam:runtime bash -lc \
  'python -c "import torch, daaam, spark_dsg, rclpy; print(torch.__version__)"'

# GPU 直通（需 --gpus）
docker run --rm --gpus all daaam:runtime bash -lc \
  'python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"'
# 期望：True <你的 GPU 名>
```

---

## 4. 快速开始（三种用法）

### 4.0 准备配置

```bash
cd docker
cp .env.example .env
# 编辑 .env：
#   OPENAI_API_KEY / ANTHROPIC_API_KEY / GOOGLE_API_KEY
#   HOST_DATA_DIR        数据集根目录（挂载到 /data/coda）
#   HOST_OUTPUT_DIR      输出目录（挂载到 /data/output）
#   HOST_CHECKPOINTS_DIR 权重目录（见第 7 节的坑）
```

### 4.1 用法 A —— FastAPI（非 ROS2 系统集成）

```bash
cd docker
docker compose up -d api
curl localhost:8000/health          # {"status":"ok","dsg_loaded":null}
```

接口一览（Swagger UI：`http://localhost:8000/docs`）：

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | `/health` | 健康检查 |
| POST | `/pipeline/run` | 异步启动一次离线 pipeline，返回 `job_id` |
| GET | `/pipeline/jobs/{job_id}` | 查询任务状态 + 日志尾部 |
| POST | `/dsg/load` | 加载一个已完成的 DSG 到查询 agent |
| POST | `/query` | 对已加载的 DSG 提自然语言问题 |

示例：

```bash
# 加载 DSG 并提问
curl -X POST localhost:8000/dsg/load -H 'Content-Type: application/json' \
  -d '{"dsg_path":"/data/output/<run>/dsg_updated.json","seq_id":0}'
curl -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question":"What objects are near the door?"}'

# 触发离线 pipeline
curl -X POST localhost:8000/pipeline/run -H 'Content-Type: application/json' \
  -d '{"data_path":"/data/coda/seq0","target_fps":10}'
```

### 4.2 用法 B —— ROS2（实时 / 与外部 ROS2 系统集成）

```bash
cd docker
docker compose run --rm pipeline bash
# 容器内（entrypoint 已 source 好 ROS + workspace + venv）：
ros2 launch daaam_ros coda_daaam_hydra.launch.yaml scene:=coda_sequence_0
```

`pipeline` 服务用 `network_mode: host` + `ipc: host`，直接与宿主机/外部 ROS2 节点共享同一 DDS 域，无需额外接口层。

### 4.3 用法 C —— Standalone pipeline（复现实验）

```bash
docker compose run --rm pipeline bash
# 容器内：
python scripts/run_pipeline.py /data/coda/seq0 \
  --hydra-config coda_dataset_khronos \
  --dataset-type ImageSequenceDataset \
  --target-fps 10 \
  --output-dir /data/output/my_run
```

复现归档：给镜像打不可变 tag 并推 registry：

```bash
docker tag daaam:runtime <registry>/daaam:coda-2026.07.01
docker push <registry>/daaam:coda-2026.07.01
```

---

## 5. 离线部署到另一台电脑

无 registry 时，用 `docker save` 打包，U 盘/scp 搬运。

### 5.1 源机导出

```bash
mkdir -p ~/daaam-deploy
# 只需 api（含完整 runtime）；一起打 runtime 便于两用，共享层不会翻倍
docker save daaam:api daaam:runtime | pigz > ~/daaam-deploy/daaam-images.tar.gz
# 连同配套文件一起拷走
cp docker/docker-compose.yml docker/.env.example docker/README.zh-CN.md ~/daaam-deploy/
cp -r docker/lock ~/daaam-deploy/
```

> 压缩后约 20–30GB。U 盘需 exFAT/NTFS（FAT32 存不下 >4GB 单文件）。

### 5.2 目标机导入并启动

```bash
# 先按第 2 节装好 nvidia-container-toolkit
cd /path/to/daaam-deploy
gunzip -c daaam-images.tar.gz | docker load
docker images daaam                 # 确认 daaam:api / daaam:runtime 已导入

cp .env.example .env                 # 填 API key + 目标机路径
docker compose up -d api             # 或 docker compose run --rm pipeline bash
```

数据集通常很大，不在包内，单独拷到目标机并通过 `.env` 的 `HOST_DATA_DIR` 挂载。

---

## 6. 存储与镜像分层

- **存储位置**：`/var/lib/docker`（overlay2 驱动，层文件在 `/var/lib/docker/overlay2/`）。
- **占用不叠加**：三个镜像显示 29.6GB / 50GB / 50GB，但因分层共享，磁盘**真实占用 ≈ 50GB**（`api` 只比 `runtime` 多约 20MB）。用 `docker system df -v` 查去重后占用。
- **不要随意删 `base`**：它是 `runtime` 的父层，删了会破坏共享缓存。清理用 `docker image prune` 清悬空层即可。

---

## 7. 常见问题与坑

### 7.1 checkpoints 挂载覆盖镜像内置权重 ⚠️
`docker-compose.yml` 默认把宿主 `../checkpoints` 挂载到容器权重目录，会**覆盖镜像里内置的 .pt**。目标机没有该目录时权重会“消失”。二选一：
- **推荐**：把 compose 里 `x-common-volumes` 的 checkpoints 那行注释掉，用镜像内置 .pt；
- 或把 `checkpoints/`（至少 .pt）拷到目标机，`HOST_CHECKPOINTS_DIR` 指向它。

### 7.2 TensorRT `.engine` 跨机不可用 ⚠️
`.engine` 与 GPU 型号/驱动/TRT 版本绑定。跨机默认用 `.pt`（代码按扩展名自动回退）。要 TRT 加速就在 `.env` 设 `BUILD_TRT_ENGINES=1`，首次启动时容器内为当前 GPU 重建。

### 7.3 构建 base 时 gtsam OOM
gtsam 编译吃内存。低内存机器加 `--build-arg COLCON_JOBS=2`。

### 7.4 khronos 找不到 small_gicp（构建期）
多包并行竞态，`base.Dockerfile` 已用**两趟 colcon 构建**解决（第二趟 small_gicp 已安装即可）。

### 7.5 `rclpy` pip 装不上
`rclpy` 由 ROS 2 提供，不在 PyPI。已从 pip 清单移除；运行时由 entrypoint `source /opt/ros/jazzy/setup.bash` + venv `--system-site-packages` 注入，容器内可正常 `import rclpy`。

### 7.6 复现性：daaam 源码
`base` 里 DAAAM 源码是构建时从本地 `COPY` 进去的（可能领先公开远端的未推送提交）。因此**交付镜像内含当时的源码**；若要让第三方“从零重建”，需先把该提交推到远端。

---

## 附录：文件清单

| 文件 | 作用 |
|---|---|
| `docker/base.Dockerfile` | 底座镜像（CUDA+ROS+colcon） |
| `docker/runtime.Dockerfile` | 运行时镜像（torch+依赖+DAAAM） |
| `docker/api/Dockerfile` + `docker/api/app.py` | FastAPI 接口层 |
| `docker/entrypoint.sh` | 容器入口（source ROS/venv、可选建 TRT engine） |
| `docker/docker-compose.yml` | 编排（pipeline + api） |
| `docker/.env.example` | 环境变量模板 |
| `docker/lock/` | 依赖版本锁定清单（17 仓库 + 3 git 依赖 + pip freeze） |
| `.dockerignore` | 精简构建上下文（排除 output/log/.git 等） |
