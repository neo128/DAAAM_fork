"""Aggregate UQ-DAAAM uncertainty-reduction results across runs.

Reads per-run outputs (``object_views_refined.json`` and/or ``uq_stats.yaml``)
produced by the online pipeline shutdown step or the offline refinement script,
and reports the uncertainty-reduction rate (URR), mean Delta_u, pre/post means,
and flagged/refined counts (paper Sec. 5.2). Aggregates across multiple runs and
writes a per-run + summary CSV, plus an optional per-object pre/post CSV.

Usage:
  python scripts/uq_report.py --data-dir output/out_A --data-dir output/out_B
  python scripts/uq_report.py --glob 'output/out_*' --output-dir output/uq_report
"""

import csv
import glob as _glob
import json
from pathlib import Path
from typing import List, Optional

import click
import numpy as np
import yaml

from daaam.utils.logging import get_default_logger

logger = get_default_logger()


def _per_object_stats(run_dir: Path):
	"""Return (per_object_rows, aggregate) from object_views_refined.json, or None."""
	p = run_dir / "object_views_refined.json"
	if not p.exists():
		return None
	with open(p) as f:
		data = json.load(f)
	tau = data.get("tau")
	objs = data.get("objects", [])
	rows = []
	u_pre, u_post = [], []
	flagged = resolved = refined = 0
	for o in objs:
		up, uq_ = o.get("u_pre"), o.get("u_post")
		if up is None or uq_ is None:
			continue
		rows.append({"semantic_id": o.get("semantic_id"), "u_pre": up, "u_post": uq_,
					 "refined": bool(o.get("refined"))})
		u_pre.append(up)
		u_post.append(uq_)
		if o.get("refined"):
			refined += 1
		if tau is not None and up > tau:
			flagged += 1
			if uq_ <= tau:
				resolved += 1
	deltas = [b - a for a, b in zip(u_pre, u_post)]
	flagged_deltas = [o["u_post"] - o["u_pre"] for o in rows if tau is not None and o["u_pre"] > tau]
	agg = {
		"tau": tau,
		"num_objects": len(rows),
		"num_flagged": flagged,
		"num_refined": refined,
		"uncertainty_reduction_rate": (resolved / flagged) if flagged else 0.0,
		"mean_delta_u": float(np.mean(flagged_deltas)) if flagged_deltas else 0.0,
		"mean_u_pre": float(np.mean(u_pre)) if u_pre else 0.0,
		"mean_u_post": float(np.mean(u_post)) if u_post else 0.0,
	}
	return rows, agg


def _agg_from_stats_yaml(run_dir: Path):
	"""Fallback: read the aggregate uq_stats.yaml."""
	p = run_dir / "uq_stats.yaml"
	if not p.exists():
		return None
	with open(p) as f:
		return yaml.safe_load(f)


FIELDS = ["run", "tau", "num_objects", "num_flagged", "num_refined",
		  "uncertainty_reduction_rate", "mean_delta_u", "mean_u_pre", "mean_u_post"]


@click.command()
@click.option("--data-dir", "data_dirs", multiple=True, type=click.Path(exists=True),
			  help="Run dir with object_views_refined.json / uq_stats.yaml (repeatable)")
@click.option("--glob", "glob_pattern", type=str, default=None, help="Glob for run dirs")
@click.option("--output-dir", type=str, default="output/uq_report", help="Where to write report CSVs")
def main(data_dirs, glob_pattern, output_dir):
	run_dirs: List[Path] = [Path(d) for d in data_dirs]
	if glob_pattern:
		run_dirs.extend(Path(p) for p in sorted(_glob.glob(glob_pattern)) if Path(p).is_dir())
	seen = set()
	run_dirs = [d for d in run_dirs if not (str(d) in seen or seen.add(str(d)))]
	if not run_dirs:
		raise click.UsageError("Provide at least one --data-dir or a --glob")

	out = Path(output_dir)
	out.mkdir(parents=True, exist_ok=True)

	per_run_rows = []
	all_obj_rows = []
	# weighted aggregate accumulators
	tot_flagged = tot_resolved = tot_refined = tot_objs = 0
	all_flagged_deltas = []
	all_u_pre = []
	all_u_post = []
	# weighted sums across BOTH per-object and stats-only runs
	w_delta_sum = 0.0  # sum over flagged objects of (u_post - u_pre)
	w_upre_sum = 0.0
	w_upost_sum = 0.0

	for d in run_dirs:
		res = _per_object_stats(d)
		if res is not None:
			rows, agg = res
			for r in rows:
				all_obj_rows.append({"run": d.name, **r})
			tau = agg["tau"]
			for r in rows:
				all_u_pre.append(r["u_pre"])
				all_u_post.append(r["u_post"])
				if tau is not None and r["u_pre"] > tau:
					all_flagged_deltas.append(r["u_post"] - r["u_pre"])
			tot_objs += agg["num_objects"]
			tot_flagged += agg["num_flagged"]
			tot_refined += agg["num_refined"]
			tot_resolved += int(round(agg["uncertainty_reduction_rate"] * agg["num_flagged"]))
			w_delta_sum += agg["mean_delta_u"] * agg["num_flagged"]
			w_upre_sum += agg["mean_u_pre"] * agg["num_objects"]
			w_upost_sum += agg["mean_u_post"] * agg["num_objects"]
			source = "per_object"
		else:
			agg = _agg_from_stats_yaml(d)
			if agg is None:
				logger.warning(f"Skipping {d.name}: no UQ outputs")
				continue
			tot_objs += int(agg.get("num_objects", 0))
			tot_flagged += int(agg.get("num_flagged", 0))
			tot_refined += int(agg.get("num_refined", 0))
			tot_resolved += int(round(agg.get("uncertainty_reduction_rate", 0.0) * agg.get("num_flagged", 0)))
			w_delta_sum += float(agg.get("mean_delta_u", 0.0)) * int(agg.get("num_flagged", 0))
			w_upre_sum += float(agg.get("mean_u_pre", 0.0)) * int(agg.get("num_objects", 0))
			w_upost_sum += float(agg.get("mean_u_post", 0.0)) * int(agg.get("num_objects", 0))
			source = "uq_stats"

		row = {"run": d.name}
		for k in FIELDS[1:]:
			row[k] = agg.get(k)
		per_run_rows.append(row)
		logger.info(f"{d.name} [{source}]: flagged={agg.get('num_flagged')} refined={agg.get('num_refined')} "
					f"URR={agg.get('uncertainty_reduction_rate'):.3f} meanDu={agg.get('mean_delta_u'):.4f}")

	# aggregate row
	agg_row = {
		"run": "AGGREGATE",
		"tau": None,
		"num_objects": tot_objs,
		"num_flagged": tot_flagged,
		"num_refined": tot_refined,
		"uncertainty_reduction_rate": (tot_resolved / tot_flagged) if tot_flagged else 0.0,
		"mean_delta_u": (w_delta_sum / tot_flagged) if tot_flagged else 0.0,
		"mean_u_pre": (w_upre_sum / tot_objs) if tot_objs else 0.0,
		"mean_u_post": (w_upost_sum / tot_objs) if tot_objs else 0.0,
	}
	per_run_rows.append(agg_row)

	report_csv = out / "uq_report.csv"
	with open(report_csv, "w", newline="") as f:
		w = csv.DictWriter(f, fieldnames=FIELDS)
		w.writeheader()
		for r in per_run_rows:
			w.writerow(r)
	logger.info(f"Wrote {report_csv}")

	if all_obj_rows:
		pp_csv = out / "uq_pre_post.csv"
		with open(pp_csv, "w", newline="") as f:
			w = csv.DictWriter(f, fieldnames=["run", "semantic_id", "u_pre", "u_post", "refined"])
			w.writeheader()
			for r in all_obj_rows:
				w.writerow(r)
		logger.info(f"Wrote {pp_csv} ({len(all_obj_rows)} objects)")

	logger.info(
		f"AGGREGATE: objects={tot_objs} flagged={tot_flagged} refined={tot_refined} "
		f"URR={agg_row['uncertainty_reduction_rate']:.3f} mean_delta_u={agg_row['mean_delta_u']:.4f} "
		f"u_pre={agg_row['mean_u_pre']:.3f} -> u_post={agg_row['mean_u_post']:.3f}"
	)


if __name__ == "__main__":
	main()
