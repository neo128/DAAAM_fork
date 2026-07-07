# syntax=docker/dockerfile:1.7
#
# daaam:base — CUDA 12.8 + ROS 2 Jazzy + full colcon workspace (17 pinned repos).
#
# This is the heaviest, slowest-changing layer. It clones the pinned C++/ROS
# workspace and builds it with colcon. Rebuild only when the pinned commits in
# docker/lock/packages.lock.yaml change.
#
# Build (BuildKit + SSH agent required for the private git@ repos):
#   export DOCKER_BUILDKIT=1
#   ssh-add ~/.ssh/id_ed25519           # key with access to MIT-SPARK/* forks
#   docker build -f docker/base.Dockerfile \
#     --ssh default \
#     -t daaam:base .
#
# gtsam is RAM-hungry. On <32GB machines pass --build-arg COLCON_JOBS=2.

ARG CUDA_IMAGE=nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04
FROM ${CUDA_IMAGE}

ARG ROS_DISTRO=jazzy
ENV ROS_DISTRO=${ROS_DISTRO} \
    DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8
ARG COLCON_JOBS=4

# --- 1. Base OS tooling + locale + ROS 2 apt repo --------------------------
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        locales curl gnupg2 lsb-release ca-certificates software-properties-common \
        git openssh-client build-essential cmake ninja-build \
    && locale-gen en_US en_US.UTF-8 \
    && add-apt-repository universe \
    && curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
        -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
        > /etc/apt/sources.list.d/ros2.list

# --- 2. ROS 2 Jazzy + DAAAM system dependencies ----------------------------
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        ros-${ROS_DISTRO}-ros-base \
        ros-dev-tools ros-${ROS_DISTRO}-rmw-cyclonedds-cpp \
        python3-colcon-common-extensions python3-vcstool python3-rosdep \
        python3-pip python3-tk python3-venv \
        libgoogle-glog-dev nlohmann-json3-dev glpk-utils libglpk-dev \
    && rosdep init || true

# --- 3. Bootstrap Python packages needed by colcon/ROS ---------------------
RUN pip install --no-cache-dir --break-system-packages \
        empy catkin_pkg lark pyyaml

# --- 4. Import the PINNED workspace ----------------------------------------
# Requires an SSH agent forwarded via `--ssh default` for the private git@ repos.
# NOTE: the `daaam` repo is dropped from the manifest here — it is a pure-Python
# package (no package.xml, colcon ignores it) whose pinned commit may be a local
# dev commit not present on the public remote. The DAAAM source is instead added
# via `COPY` and `pip install -e` in the runtime stage.
WORKDIR /opt/ros2_ws
COPY docker/lock/packages.lock.yaml /tmp/packages.lock.yaml
RUN --mount=type=ssh \
    mkdir -p src \
    && mkdir -p -m 0700 ~/.ssh \
    && ssh-keyscan github.com >> ~/.ssh/known_hosts 2>/dev/null \
    && python3 -c "import yaml; d=yaml.safe_load(open('/tmp/packages.lock.yaml')); d['repositories'].pop('daaam', None); yaml.safe_dump(d, open('/tmp/packages.import.yaml','w'))" \
    && vcs import src < /tmp/packages.import.yaml --workers 1

# --- 5. rosdep + colcon build (defaults mirror install/install.sh) ---------
RUN cat > /opt/ros2_ws/colcon_defaults.yaml <<'YAML'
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

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update \
    && rosdep update --rosdistro ${ROS_DISTRO} \
    && . /opt/ros/${ROS_DISTRO}/setup.sh \
    && rosdep install --from-paths src --ignore-src -r -y || true

# Two-pass build: some packages (e.g. khronos -> small_gicp) find their deps via
# find_package() without declaring a colcon dependency, which races under
# --parallel-workers. Pass 1 builds/install everything it can; pass 2 (sourcing
# pass-1 install) resolves the stragglers now that their configs are installed.
RUN --mount=type=cache,target=/root/.ccache \
    . /opt/ros/${ROS_DISTRO}/setup.sh \
    && (colcon build --continue-on-error --parallel-workers ${COLCON_JOBS} || true) \
    && . install/setup.sh \
    && colcon build --continue-on-error --parallel-workers ${COLCON_JOBS} \
    && test -d install/khronos  # fail the build if the key package is still missing

# Auto-source ROS + workspace for interactive shells.
RUN echo "source /opt/ros/${ROS_DISTRO}/setup.bash" >> /etc/bash.bashrc \
    && echo "source /opt/ros2_ws/install/setup.bash" >> /etc/bash.bashrc

ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
SHELL ["/bin/bash", "-c"]
CMD ["bash"]
