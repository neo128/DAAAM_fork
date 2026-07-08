"""Ablation sweep for UQ-DAAAM refinement (paper Sec. 5.3).

Sweeps the design axes that affect uncertainty reduction and reports URR / mean
Delta_u per configuration, reusing a run's persisted ``object_views.json``:

  - Budget B                 (--budgets)
  - Threshold percentile     (--percentiles)
  - Incoherence alpha        (--alphas; alpha=0 drops the gamma term)
  - Object selection mode    (--selection-modes: uncertainty/random/quality)
  - Refinement view rule     (--view-selections: quality/random)

Acquisition of a refinement view is either simulated (fast; a redundant view that
approximates a resolving observation) or performed with the real DAM model
(--enable-acquire + --frames-dir). Real acquisitions are cached by
(semantic_id, frame_id) so they are reused across configurations, keeping the
sweep tractable.

Usage (fast simulated sweep):
  python scripts/uq_ablation.py --data-dir output/out_XXXX --output ablation.csv
Real-DAM sweep:
  python scripts/uq_ablation.py --data-dir output/out_XXXX --enable-acquire \
      --frames-dir /home/user/Code/coda-devkit/data/2d_rect/cam0/0 --output ablation.csv
"""

import csv
import itertools
from pathlib import Path
from typing import List, Optional

import click
import numpy as np

from daaam.uncertainty.refiner import (
	ActiveRefiner, RefinerConfig, AcquiredView, CandidateView, load_object_views,
)
from daaam.utils.logging import get_default_logger

logger = get_default_logger()


def _parse_floats(s: str) -> List[float]:
	return [float(x) for x in str(s).split(",") if x.strip() != ""]


def _parse_ints(s: str) -> List[int]:
	return [int(x) for x in str(s).split(",") if x.strip() != ""]


def _parse_strs(s: str) -> List[str]:
	return [x.strip() for x in str(s).split(",") if x.strip() != ""]


class _CachingAcquirer:
	"""Wraps an acquirer with a (semantic_id, frame_id) cache for reuse across configs."""

	def __init__(self, base_fn):
		self._base = base_fn
		self._cache = {}

	def __call__(self, sem_id: int, cand: CandidateView) -> Optional[AcquiredView]:
		key = (int(sem_id), int(cand.frame_id))
		if key in self._cache:
			return self._cache[key]
		res = self._base(sem_id, cand)
		self._cache[key] = res
		return res


def _make_simulated_acquirer(objects):
	"""A cheap acquirer: returns a view aligned with the object's first view.

	This approximates acquiring a resolving observation (reduces cross-view
	scatter), letting the sweep compare *relative* URR/Delta_u across configs
	without invoking the VLM. Absolute numbers require --enable-acquire.
	"""
	by_id = {int(o["semantic_id"]): o for o in objects}

	def fn(sem_id, cand):
		o = by_id.get(int(sem_id))
		if not o or not o.get("views"):
			return None
		v0 = o["views"][0]
		if v0.get("embedding") is None:
			return None
		# blend with a small perturbation toward the candidate to avoid singularity
		emb = np.asarray(v0["embedding"], dtype=np.float64)
		emb = emb / (np.linalg.norm(emb) + 1e-12)
		return AcquiredView(caption="sim", embedding=emb.tolist(), logprob=-0.1,
							frame_id=cand.frame_id, quality=cand.quality)
	return fn


FIELDS = ["selection_mode", "view_selection", "budget_B", "percentile", "alpha",
		  "tau", "num_objects", "num_flagged", "num_refined",
		  "uncertainty_reduction_rate", "mean_delta_u", "mean_u_pre", "mean_u_post"]


@click.command()
@click.option("--data-dir", "data_dirs", multiple=True, type=click.Path(exists=True), required=True,
			  help="Run dir(s) with object_views.json (repeatable)")
@click.option("--enable-acquire/--simulate", default=False, help="Use real DAM (needs --frames-dir) vs simulated acquisition")
@click.option("--frames-dir", type=click.Path(exists=True), default=None)
@click.option("--sentence-model", type=str, default="sentence-transformers/sentence-t5-xl")
@click.option("--budgets", type=str, default="1,2,3")
@click.option("--percentiles", type=str, default="10,20,30,40")
@click.option("--alphas", type=str, default="0,1")
@click.option("--selection-modes", type=str, default="uncertainty,quality,random")
@click.option("--view-selections", type=str, default="quality,random")
@click.option("--output", type=str, default="output/uq_ablation.csv")
def main(data_dirs, enable_acquire, frames_dir, sentence_model,
		 budgets, percentiles, alphas, selection_modes, view_selections, output):
	# aggregate objects across runs
	objects = []
	lam = 1e-8
	for d in data_dirs:
		objs, lam = load_object_views(Path(d) / "object_views.json")
		objects.extend(objs)
	logger.info(f"Loaded {len(objects)} objects from {len(data_dirs)} run(s)")

	if enable_acquire:
		if not frames_dir:
			raise click.UsageError("--enable-acquire requires --frames-dir")
		import sys as _sys
		_sys.path.insert(0, str(Path(__file__).resolve().parent))
		from uq_refine_scene_graph import DamViewProvider  # sibling script, reuse
		base_fn = DamViewProvider(Path(frames_dir), sentence_model)
	else:
		base_fn = _make_simulated_acquirer(objects)
	acquirer = _CachingAcquirer(base_fn)

	budgets = _parse_ints(budgets)
	percentiles = _parse_floats(percentiles)
	alphas = _parse_floats(alphas)
	selection_modes = _parse_strs(selection_modes)
	view_selections = _parse_strs(view_selections)

	rows = []
	combos = list(itertools.product(selection_modes, view_selections, budgets, percentiles, alphas))
	logger.info(f"Sweeping {len(combos)} configurations ({'real DAM' if enable_acquire else 'simulated'})")
	for mode, vsel, B, pct, alpha in combos:
		cfg = RefinerConfig(alpha=alpha, lam=lam, budget_B=B, percentile=pct,
							selection_mode=mode, view_selection=vsel, seed=0)
		refiner = ActiveRefiner(cfg)
		results, stats = refiner.refine(objects, acquirer)
		rows.append({
			"selection_mode": mode, "view_selection": vsel, "budget_B": B,
			"percentile": pct, "alpha": alpha,
			"tau": round(stats["tau"], 4), "num_objects": stats["num_objects"],
			"num_flagged": stats["num_flagged"], "num_refined": stats["num_refined"],
			"uncertainty_reduction_rate": round(stats["uncertainty_reduction_rate"], 4),
			"mean_delta_u": round(stats["mean_delta_u"], 4),
			"mean_u_pre": round(stats["mean_u_pre"], 4), "mean_u_post": round(stats["mean_u_post"], 4),
		})

	out = Path(output)
	out.parent.mkdir(parents=True, exist_ok=True)
	with open(out, "w", newline="") as f:
		w = csv.DictWriter(f, fieldnames=FIELDS)
		w.writeheader()
		w.writerows(rows)
	logger.info(f"Wrote ablation table ({len(rows)} rows) to {out}")

	# print a compact URR view for the default axis (uncertainty, quality view)
	logger.info("URR by (mode, B, percentile) at view=quality, alpha=1:")
	for r in rows:
		if r["view_selection"] == "quality" and r["alpha"] == 1.0:
			logger.info(f"  {r['selection_mode']:11s} B={r['budget_B']} p={r['percentile']:.0f} "
						f"URR={r['uncertainty_reduction_rate']:.3f} dU={r['mean_delta_u']:.3f}")


if __name__ == "__main__":
	main()
