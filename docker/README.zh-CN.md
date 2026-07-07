# DAAAM Docker 化(部署交付 / 复现实验 / 系统集成)

本目录提供 DAAAM 的容器化方案,采用**三层镜像**,同时服务三个目标:

| 镜像 | 内容 | 服务目标 |
|---|---|---|
| `daaam:base` | CUDA 12.8 + ROS 2 Jazzy + 17 个 **commit 锁定** 仓库的 colcon 全量构建 | 所有目标的公共底座 |
| `daaam:runtime` | + PyTorch(cu128)+ 锁定的 Python 依赖 + DAAAM + `.pt` 权重 + entrypoint | **部署交付**、**复现实验** |
| `daaam:api` | + FastAPI 接口层(`docker/api/app.py`) | **系统集成**(非 ROS2 侧) |

> ROS2 侧集成:`pipeline` 服务用 `network_mode: host` + `ipc: host`,直接与宿主机/外部 ROS2 系统共享 DDS 域,无需额外接口层。

---

## 前置条件(宿主机)

1. NVIDIA GPU + 驱动(已验证:RTX 4090 / driver 580 / CUDA 12.x)。
2. Docker + BuildKit(已具备)。
3. **`nvidia-container-toolkit`(当前宿主机尚未安装 —— GPU 容器直通的硬前提)**:

```bash
# 安装 NVIDIA Container Toolkit(Ubuntu)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# 验证:应能看到 GPU
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi
```

4. **私有仓库 SSH 凭证**:`base`/`runtime` 构建需拉取 `git@github.com:MIT-SPARK/*`、`nicogorlo/*` 等仓库。构建时通过 BuildKit SSH 转发:

```bash
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519   # 需具备对应仓库访问权限的 key
```

---

## 构建(顺序不可颠倒)

```bash
cd /home/user/Code/DAAAM
export DOCKER_BUILDKIT=1

# 1) base:最重、最慢(colcon 构建 17 个仓库,约 30-60 分钟)
#    内存 <32GB 时加 --build-arg COLCON_JOBS=2 以防 gtsam OOM
docker build -f docker/base.Dockerfile --ssh default -t daaam:base .

# 2) runtime:Python 依赖 + DAAAM
docker build -f docker/runtime.Dockerfile --ssh default -t daaam:runtime .

# 3) api:FastAPI 层
docker build -f docker/api/Dockerfile -t daaam:api .
```

---

## 使用

先准备环境变量与挂载路径:

```bash
cp docker/.env.example docker/.env
# 编辑 docker/.env:填入 API keys、数据集路径、checkpoints 路径
```

### A. 系统集成 —— FastAPI

```bash
cd docker && docker compose up -d api
# 健康检查
curl localhost:8000/health
# 加载一个已完成的 DSG,然后提问
curl -X POST localhost:8000/dsg/load -H 'Content-Type: application/json' \
  -d '{"dsg_path":"/data/output/<run>/dsg_updated.json","seq_id":0}'
curl -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question":"What objects are near the door?"}'
# 触发离线 pipeline 运行(异步,返回 job_id)
curl -X POST localhost:8000/pipeline/run -H 'Content-Type: application/json' \
  -d '{"data_path":"/data/coda/seq0","target_fps":10}'
```

接口文档:`http://localhost:8000/docs`(Swagger UI 自动生成)。

### B. 系统集成 —— ROS2

```bash
cd docker && docker compose run --rm pipeline bash
# 容器内(entrypoint 已 source 好 ROS + workspace + venv):
ros2 launch daaam_ros coda_daaam_hydra.launch.yaml scene:=coda_sequence_0
```
因 `network_mode: host`,外部 ROS2 节点可直接订阅/发布同一 DDS 域上的 topic。

### C. 复现实验

- 所有依赖已锁定(见 `docker/lock/`),`daaam:runtime` 构建结果位级稳定。
- 每次实验给镜像打**不可变 tag** 并推 registry 归档:

```bash
docker tag daaam:runtime <registry>/daaam:coda-2026.07.01
docker push <registry>/daaam:coda-2026.07.01
```
- 复现时 `docker pull` 同一 tag,配合挂载对应数据集即可。

### D. 部署交付

- 交付 `daaam:runtime`(或 `daaam:api`)镜像 + `docker-compose.yml` + `.env.example`。
- 交付前提须写明:**目标机需 NVIDIA GPU(24GB+)+ nvidia-container-toolkit**。
- `.engine` 文件与 GPU/TRT 版本绑定,不随镜像交付;目标机 GPU 不同则设 `BUILD_TRT_ENGINES=1` 于首次启动时在容器内重建。

---

## 版本锁定产物(`docker/lock/`)

| 文件 | 说明 |
|---|---|
| `packages.lock.yaml` | 17 个 ROS/C++ 仓库,pin 到确切 commit(快照自本机已构建成功的 `~/ros2_ws/src`) |
| `python-src.lock.yaml` | 3 个 git fork 依赖(boxmot / dam / perception_models)的 commit |
| `requirements.lock.txt` | pip 依赖,git 源已带 commit,torch/tensorrt/transformers 等版本已固定 |
| `pip-freeze.raw.txt` | venv 完整传递依赖快照(449 项),用于精确复现 |

---

## 已知风险 / 注意事项

- **colcon 构建**:`install/install.sh` 用 `--continue-on-error`,本身不保证全部包成功;`base` 镜像沿用该行为,构建后应检查关键包(hydra / spark_dsg / khronos)是否就绪。
- **gtsam 吃内存**:低内存机器务必降低 `COLCON_JOBS`。
- **standalone `run_pipeline.py`**:官方标注 hydra Python bindings 维护较弱,首选 ROS2 路径。
- **Rerun 可视化**:容器内默认 headless,导出 `.rrd` 后在宿主机查看;需 GUI 则额外做 X11 转发。
- **首次构建耗时长**:建议保留 BuildKit 缓存,避免重复全量编译。
