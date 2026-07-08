"""OC-NaVQA downstream evaluation for UQ-DAAAM (paper Sec. 5.1).

Runs the SceneUnderstanding query chain over a query-ready DSG for the OC-NaVQA
questions and reports downstream metrics (descriptive-question accuracy,
position error [m], temporal error [min]). The harness is method-agnostic: run it
on a UQ-DAAAM DSG and on a baseline (no-UQ) DSG and diff the metrics.

It always dumps per-question predictions to CSV so results can additionally be
scored by the external ReMEmbR/remembr protocol for exact paper parity; the
built-in scorer here is a self-contained approximation.

Usage:
  python scripts/uq_ocnavqa_eval.py --dsg-path output/out_XXXX/dsg.json --seq-id 0 \
      --questions data/oc-navqa_data.csv --output output/ocnavqa_uq.csv
"""

import csv
import re
import sys
from pathlib import Path
from typing import Optional

import click
import numpy as np
import pandas as pd
import spark_dsg as sdsg

# reuse demo_query helpers (sibling script)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from demo_query import (  # noqa: E402
	_tool_config_from_output_dir,
	resolve_start_time,
	select_available_tools,
	disable_clip_if_no_object_clip_features,
)

from daaam.utils.evaluation import preprocess_scene_graph  # noqa: E402
from daaam.scene_understanding.services import SceneUnderstandingAgent  # noqa: E402
from daaam.scene_understanding.config import SceneUnderstandingConfig  # noqa: E402
from daaam.scene_understanding.models import (  # noqa: E402
	BinaryResponse, LocationResponse, TimeResponse, TextResponse,
)
from daaam.utils.logging import ConsoleLogger, get_default_logger

logger = get_default_logger()

TYPE_TO_RESPONSE = {
	"binary": BinaryResponse,
	"position": LocationResponse,
	"time": TimeResponse,
	"text": TextResponse,
}


def _norm_yesno(s: str) -> Optional[str]:
	if s is None:
		return None
	s = str(s).strip().lower()
	if s.startswith("y") or s in ("true", "1"):
		return "yes"
	if s.startswith("n") or s in ("false", "0"):
		return "no"
	return None


def _floats(s) -> Optional[list]:
	if s is None:
		return None
	nums = re.findall(r"-?\d+\.?\d*", str(s))
	return [float(x) for x in nums] if nums else None


def _score_binary(pred, gt) -> Optional[float]:
	p, g = _norm_yesno(pred), _norm_yesno(gt)
	if p is None or g is None:
		return None
	return 1.0 if p == g else 0.0


def _score_text(pred, gt) -> Optional[float]:
	if not pred or gt is None or str(gt).strip() == "" or str(gt) == "nan":
		return None
	# token-overlap containment as a lightweight proxy accuracy
	pt = set(re.findall(r"[a-z0-9]+", str(pred).lower()))
	gt_tokens = set(re.findall(r"[a-z0-9]+", str(gt).lower()))
	if not gt_tokens:
		return None
	return len(pt & gt_tokens) / len(gt_tokens)


def _score_position(pred, gt) -> Optional[float]:
	p, g = _floats(pred), _floats(gt)
	if not p or not g or len(p) < 2 or len(g) < 2:
		return None
	n = min(len(p), len(g), 3)
	return float(np.linalg.norm(np.array(p[:n]) - np.array(g[:n])))


def _score_time_min(pred_seconds, gt) -> Optional[float]:
	# pred is TimeResponse.answer in seconds; gt string often "[minutes] ago" or H:MM:SS
	g = _floats(gt)
	if pred_seconds is None or not g:
		return None
	pred_min = abs(float(pred_seconds)) / 60.0
	gt_min = abs(float(g[0]))  # best-effort: first number as minutes
	return abs(pred_min - gt_min)


@click.command()
@click.option("--dsg-path", type=click.Path(exists=True), required=True)
@click.option("--seq-id", type=int, default=0, help="CODA sequence ID")
@click.option("--questions", type=click.Path(exists=True), default="data/oc-navqa_data.csv")
@click.option("--model-name", type=str, default="qwen3.7-plus", envvar="DAAAM_MODEL_NAME")
@click.option("--openai-api-key", type=str, default=None, envvar=["OPENAI_API_KEY", "DAAAM_API_KEY"])
@click.option("--base-url", type=str, default=None, envvar=["OPENAI_BASE_URL", "DAAAM_BASE_URL"])
@click.option("--limit", type=int, default=None, help="Evaluate only the first N questions (debug)")
@click.option("--output", type=str, default="output/ocnavqa_eval.csv")
def main(dsg_path, seq_id, questions, model_name, openai_api_key, base_url, limit, output):
	# --- load + preprocess DSG, build agent (mirrors demo_query) ---
	sg = sdsg.DynamicSceneGraph.load(dsg_path)
	start_time_value = resolve_start_time(seq_id, 0.0)
	bg_yaml = Path(dsg_path).parent / "background_objects.yaml"
	sg = preprocess_scene_graph(sg, start_time_value, bg_yaml if bg_yaml.exists() else None)
	tool_config = _tool_config_from_output_dir(dsg_path)
	disable_clip_if_no_object_clip_features(sg, tool_config)

	config = SceneUnderstandingConfig(
		model_name=model_name, api_key=openai_api_key, base_url=base_url,
		tool_config=tool_config, available_tools=select_available_tools(sg),
	)
	agent = SceneUnderstandingAgent(config, ConsoleLogger())
	agent.update_scene_graph(sg)

	# --- load questions for this sequence ---
	df = pd.read_csv(questions)
	df.columns = [str(c).replace("\r", " ").replace("\n", " ").strip() for c in df.columns]
	qcol = next(c for c in df.columns if c.lower() == "question")
	tcol = next(c for c in df.columns if c.lower().startswith("type"))
	seqcol = next(c for c in df.columns if c.lower().startswith("seq"))
	gt_candidates = [c for c in df.columns if "parsable" in c.lower() or "gt response" in c.lower() or "text answer" in c.lower()]

	df = df[df[seqcol] == seq_id]
	if limit:
		df = df.head(limit)
	logger.info(f"Evaluating {len(df)} questions for seq {seq_id} on {dsg_path}")

	rows = []
	for _, q in df.iterrows():
		question = str(q[qcol])
		qtype = str(q[tcol]).strip().lower()
		qtype = next((k for k in TYPE_TO_RESPONSE if k in qtype), "text")
		resp_fmt = TYPE_TO_RESPONSE[qtype]
		gt = next((q[c] for c in gt_candidates if c in q and str(q[c]) != "nan"), None)

		try:
			answer, _, _ = agent.answer_query(resp_fmt, question)
			pred = answer.answer
		except Exception as e:
			logger.error(f"Query failed: {e}")
			pred = None

		score = pos_err = time_err = None
		if qtype == "binary":
			score = _score_binary(pred, gt)
		elif qtype == "text":
			score = _score_text(pred, gt)
		elif qtype == "position":
			pos_err = _score_position(pred, gt)
		elif qtype == "time":
			time_err = _score_time_min(pred, gt)

		rows.append({"question": question, "type": qtype, "pred": pred, "gt": gt,
					 "accuracy": score, "position_error_m": pos_err, "temporal_error_min": time_err})

	# --- aggregate metrics ---
	def _mean(key, types):
		vals = [r[key] for r in rows if r["type"] in types and r[key] is not None]
		return float(np.mean(vals)) if vals else None

	metrics = {
		"dsg": dsg_path,
		"n_questions": len(rows),
		"accuracy_binary_text": _mean("accuracy", ("binary", "text")),
		"position_error_m": _mean("position_error_m", ("position",)),
		"temporal_error_min": _mean("temporal_error_min", ("time",)),
	}

	out = Path(output)
	out.parent.mkdir(parents=True, exist_ok=True)
	with open(out, "w", newline="") as f:
		w = csv.DictWriter(f, fieldnames=["question", "type", "pred", "gt", "accuracy", "position_error_m", "temporal_error_min"])
		w.writeheader()
		w.writerows(rows)
	logger.info(f"Wrote predictions to {out}")
	logger.info(f"METRICS: {metrics}")


if __name__ == "__main__":
	main()
