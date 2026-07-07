# syntax=docker/dockerfile:1.7
#
# daaam:runtime — Python deps + DAAAM package on top of daaam:base.
#
# Installs PyTorch(cu128), the pinned git-source deps, DAAAM (+ spark_dsg python
# bindings) into a venv layered on the colcon workspace, then copies the DAAAM
# source and the .pt model weights. TensorRT .engine files are NOT baked in
# (GPU/TRT-version specific) — generate them at first run via entrypoint.
#
# Build:
#   export DOCKER_BUILDKIT=1
#   ssh-add ~/.ssh/id_ed25519
#   docker build -f docker/runtime.Dockerfile --ssh default -t daaam:runtime .

ARG BASE_IMAGE=daaam:base
FROM ${BASE_IMAGE}

ENV DAAAM_SRC=/opt/ros2_ws/src/daaam \
    VENV=/opt/ros2_ws/.venv \
    PIP_NO_CACHE_DIR=1

# --- 1. Python venv that can see the ROS/colcon site-packages --------------
RUN python3 -m venv --system-site-packages ${VENV} \
    && ${VENV}/bin/pip install --upgrade pip wheel setuptools

# --- 2. PyTorch (cu128) first so it is cached independently -----------------
RUN --mount=type=cache,target=/root/.cache/pip \
    ${VENV}/bin/pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
        torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128

# --- 3. Remaining pinned requirements --------------------------------------
COPY docker/lock/requirements.lock.txt /tmp/requirements.lock.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=ssh \
    mkdir -p -m 0700 ~/.ssh && ssh-keyscan github.com >> ~/.ssh/known_hosts 2>/dev/null \
    && ${VENV}/bin/pip install -r /tmp/requirements.lock.txt

# --- 4. spark_dsg python bindings (from the built workspace) + DAAAM --------
COPY . ${DAAAM_SRC}
RUN ${VENV}/bin/pip install -e /opt/ros2_ws/src/spark_dsg \
    && ${VENV}/bin/pip install -e ${DAAAM_SRC}

# --- 5. Entrypoint sources ROS + workspace + venv --------------------------
COPY docker/entrypoint.sh /usr/local/bin/daaam-entrypoint
RUN chmod +x /usr/local/bin/daaam-entrypoint

WORKDIR ${DAAAM_SRC}
# Model weights (.pt) + configs live under checkpoints/ and config/, copied via
# the `COPY . ${DAAAM_SRC}` above. Datasets/outputs are mounted at runtime.
ENV DAAAM_OUTPUT_DIR=/data/output \
    CODA_ROOT_DIR=/data/coda

ENTRYPOINT ["/usr/local/bin/daaam-entrypoint"]
CMD ["bash"]
