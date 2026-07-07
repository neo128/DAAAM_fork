#!/usr/bin/env bash
# DAAAM container entrypoint.
# Sources ROS 2, the colcon workspace and the Python venv, optionally (re)builds
# TensorRT engines for the current GPU, then execs the requested command.
set -e

ROS_DISTRO="${ROS_DISTRO:-jazzy}"
source "/opt/ros/${ROS_DISTRO}/setup.bash"
[ -f /opt/ros2_ws/install/setup.bash ] && source /opt/ros2_ws/install/setup.bash
[ -f /opt/ros2_ws/.venv/bin/activate ] && source /opt/ros2_ws/.venv/bin/activate

# CycloneDDS QoS override for CODa bags (/tf_static TRANSIENT_LOCAL), see RUNNING.md.
if [ -n "${TF_QOS_OVERRIDES:-}" ]; then
    export ROS_STATIC_TRANSFORM_BROADCASTER_QOS_OVERRIDES="${TF_QOS_OVERRIDES}"
fi

# Optional: (re)generate GPU/TRT-version-specific engine files on first run.
# Enable by setting BUILD_TRT_ENGINES=1. Requires --gpus at runtime.
if [ "${BUILD_TRT_ENGINES:-0}" = "1" ]; then
    echo "[entrypoint] Exporting TensorRT engines for current GPU..."
    python scripts/export_fastsam_trt.py --model_name FastSAM-x || echo "[entrypoint] FastSAM TRT export failed (continuing)"
    python scripts/export_vanilla_clip_engine.py || echo "[entrypoint] CLIP ReID TRT export failed (continuing)"
fi

exec "$@"
