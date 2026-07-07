# syntax=docker/dockerfile:1.7
#
# daaam:api — FastAPI interface layer on top of daaam:runtime.
# Adds the web-server deps and serves docker/api/app.py.
#
# Build:
#   docker build -f docker/api/Dockerfile -t daaam:api .

ARG RUNTIME_IMAGE=daaam:runtime
FROM ${RUNTIME_IMAGE}

RUN /opt/ros2_ws/.venv/bin/pip install --no-cache-dir \
        "fastapi>=0.115" "uvicorn[standard]>=0.30"

EXPOSE 8000
# entrypoint (from daaam:runtime) sources ROS + venv, then execs this command.
CMD ["uvicorn", "docker.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
