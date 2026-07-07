"""FastAPI interface layer for DAAAM.

Exposes an HTTP API for non-ROS2 systems to (1) launch offline pipeline runs
over a dataset directory and (2) ask natural-language questions against a
completed Dynamic Scene Graph (DSG) via the agentic SceneUnderstandingAgent.

Run inside the daaam:runtime image:
    uvicorn docker.api.app:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health                 - liveness/readiness
    POST /pipeline/run           - start an async pipeline run, returns job id
    GET  /pipeline/jobs/{job_id} - poll job status/log tail
    POST /dsg/load               - load a DSG file into the query agent
    POST /query                  - ask a question against the loaded DSG
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="DAAAM API", version="0.1.0")

# --- In-memory job registry (single-process; swap for Redis/DB if scaling) ---
_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()

# --- Lazily-initialised query agent (heavy: loads embedding models) ----------
_AGENT = None
_AGENT_DSG_PATH: Optional[str] = None
_AGENT_LOCK = threading.Lock()

OUTPUT_ROOT = Path(os.environ.get("DAAAM_OUTPUT_DIR", "/data/output"))


class PipelineRunRequest(BaseModel):
    data_path: str = Field(..., description="Dataset folder or rosbag path (inside container).")
    output_dir: Optional[str] = Field(None, description="Output dir; defaults under DAAAM_OUTPUT_DIR.")
    dataset_type: str = "ImageSequenceDataset"
    hydra_config: str = "coda_dataset_khronos"
    target_fps: Optional[float] = None
    max_frames: Optional[int] = None
    sam_model: Optional[str] = None
    extra_args: list[str] = Field(default_factory=list, description="Raw pass-through CLI args.")


class QueryRequest(BaseModel):
    question: str
    model_name: str = Field(default_factory=lambda: os.environ.get("DAAAM_MODEL_NAME", "gpt-5-mini"))


class LoadDsgRequest(BaseModel):
    dsg_path: str
    seq_id: Optional[int] = None
    model_name: str = Field(default_factory=lambda: os.environ.get("DAAAM_MODEL_NAME", "gpt-5-mini"))


@app.get("/health")
def health():
    return {"status": "ok", "dsg_loaded": _AGENT_DSG_PATH}


def _run_pipeline_job(job_id: str, cmd: list[str], log_path: Path):
    with open(log_path, "w") as log_file:
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, cwd=os.environ.get("DAAAM_SRC", "."))
        with _JOBS_LOCK:
            _JOBS[job_id]["pid"] = proc.pid
        rc = proc.wait()
    with _JOBS_LOCK:
        _JOBS[job_id]["status"] = "succeeded" if rc == 0 else "failed"
        _JOBS[job_id]["returncode"] = rc


@app.post("/pipeline/run")
def pipeline_run(req: PipelineRunRequest):
    if not Path(req.data_path).exists():
        raise HTTPException(status_code=400, detail=f"data_path not found: {req.data_path}")

    job_id = uuid.uuid4().hex[:12]
    output_dir = req.output_dir or str(OUTPUT_ROOT / f"api_{job_id}")
    log_path = OUTPUT_ROOT / f"api_{job_id}.log"
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "scripts/run_pipeline.py", req.data_path,
        "--hydra-config", req.hydra_config,
        "--dataset-type", req.dataset_type,
        "--output-dir", output_dir,
    ]
    if req.target_fps is not None:
        cmd += ["--target-fps", str(req.target_fps)]
    if req.max_frames is not None:
        cmd += ["--max-frames", str(req.max_frames)]
    if req.sam_model:
        cmd += ["--sam-model", req.sam_model]
    cmd += req.extra_args

    with _JOBS_LOCK:
        _JOBS[job_id] = {"status": "running", "cmd": cmd, "output_dir": output_dir, "log": str(log_path)}
    threading.Thread(target=_run_pipeline_job, args=(job_id, cmd, log_path), daemon=True).start()
    return {"job_id": job_id, "status": "running", "output_dir": output_dir}


@app.get("/pipeline/jobs/{job_id}")
def pipeline_job(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job_id")
    log_tail = ""
    log_path = Path(job["log"])
    if log_path.exists():
        log_tail = "".join(log_path.read_text(errors="replace").splitlines(keepends=True)[-40:])
    return {**job, "log_tail": log_tail}


def _ensure_agent(dsg_path: str, model_name: str, seq_id: Optional[int]):
    global _AGENT, _AGENT_DSG_PATH
    import spark_dsg as sdsg
    from daaam.scene_understanding.services import SceneUnderstandingAgent
    from daaam.scene_understanding.config import SceneUnderstandingConfig
    from daaam.utils.logging import ConsoleLogger

    sg = sdsg.DynamicSceneGraph.load(dsg_path)
    config = SceneUnderstandingConfig(
        model_name=model_name,
        api_key=os.environ.get("OPENAI_API_KEY") or os.environ.get("DAAAM_API_KEY"),
        base_url=os.environ.get("OPENAI_BASE_URL") or os.environ.get("DAAAM_BASE_URL"),
    )
    agent = SceneUnderstandingAgent(config, ConsoleLogger())
    agent.update_scene_graph(sg)
    _AGENT = agent
    _AGENT_DSG_PATH = dsg_path


@app.post("/dsg/load")
def dsg_load(req: LoadDsgRequest):
    if not Path(req.dsg_path).exists():
        raise HTTPException(status_code=400, detail=f"dsg_path not found: {req.dsg_path}")
    with _AGENT_LOCK:
        try:
            _ensure_agent(req.dsg_path, req.model_name, req.seq_id)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"failed to load DSG: {exc}") from exc
    return {"status": "loaded", "dsg_path": req.dsg_path}


@app.post("/query")
def query(req: QueryRequest):
    from daaam.scene_understanding.models import TextResponse

    with _AGENT_LOCK:
        if _AGENT is None:
            raise HTTPException(status_code=409, detail="No DSG loaded. POST /dsg/load first.")
        try:
            answer, _, _ = _AGENT.answer_query(TextResponse, req.question)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"query failed: {exc}") from exc
    return {"question": req.question, "answer": answer.answer, "reasoning": answer.reasoning}
