"""Fit the UQ-DAAAM refinement threshold from held-out runs.

Collects object-level uncertainty scores u = log det S from one or more DAAAM
output directories (each containing ``object_views.json``), fits a calibration
(the top-``percentile`` threshold tau plus normalization mean/std), and writes a
``calibration.json`` that the online orchestrator and the offline refiner read
via ``uncertainty.calibration_path`` / ``--calibration-path``.

Usage:
  python scripts/uq_calibrate.py --data-dir output/out_A --data-dir output/out_B \
      --percentile 20 --alpha 1.0 --output calibration.json
  python scripts/uq_calibrate.py --glob 'output/coda/out_*' --output config/uq_calibration.json
"""

import glob as _glob
from pathlib import Path
from typing import List

import click
import numpy as np

from daaam.uncertainty.refiner import ActiveRefiner, RefinerConfig, load_object_views
from daaam.uncertainty.calibration import fit_calibration
from daaam.utils.logging import get_default_logger

logger = get_default_logger()


def _collect_uncertainties(run_dirs: List[Path], alpha: float, lam_override) -> np.ndarray:
	"""Compute per-object uncertainty across all runs' object_views.json."""
	all_u: List[float] = []
	used = 0
	for d in run_dirs:
		views_path = d / "object_views.json"
		if not views_path.exists():
			logger.warning(f"Skipping {d}: no object_views.json")
			continue
		objects, lam_default = load_object_views(views_path)
		lam = lam_override if lam_override is not None else lam_default
		refiner = ActiveRefiner(RefinerConfig(alpha=alpha, lam=lam))
		u_map = refiner.compute_uncertainties(objects)
		all_u.extend(u_map.values())
		used += 1
		logger.info(f"{d.name}: {len(u_map)} objects with uncertainty")
	logger.info(f"Aggregated {len(all_u)} uncertainty scores from {used} run(s)")
	return np.asarray(all_u, dtype=np.float64)


@click.command()
@click.option("--data-dir", "data_dirs", multiple=True, type=click.Path(exists=True),
			  help="DAAAM output dir with object_views.json (repeatable)")
@click.option("--glob", "glob_pattern", type=str, default=None,
			  help="Glob for run dirs, e.g. 'output/coda/out_*'")
@click.option("--percentile", type=float, default=20.0, help="Top-percentile threshold (paper default: 20)")
@click.option("--alpha", type=float, default=1.0, help="Incoherence weight scaling used to compute u")
@click.option("--lam", type=float, default=None, help="Override log-det regularization (default: from object_views.json)")
@click.option("--output", type=str, default="config/uq_calibration.json", help="Output calibration.json path")
def main(data_dirs, glob_pattern, percentile, alpha, lam, output):
	run_dirs: List[Path] = [Path(d) for d in data_dirs]
	if glob_pattern:
		run_dirs.extend(Path(p) for p in sorted(_glob.glob(glob_pattern)) if Path(p).is_dir())
	# dedupe preserving order
	seen = set()
	run_dirs = [d for d in run_dirs if not (str(d) in seen or seen.add(str(d)))]
	if not run_dirs:
		raise click.UsageError("Provide at least one --data-dir or a --glob matching run dirs")

	logger.info(f"Calibrating over {len(run_dirs)} run(s): {[d.name for d in run_dirs]}")
	u = _collect_uncertainties(run_dirs, alpha, lam)
	if u.size == 0:
		raise click.ClickException("No uncertainty scores collected; check object_views.json contents")

	calib = fit_calibration(u, percentile=percentile)
	calib.save(output)
	logger.info(
		f"Saved calibration to {output}: tau={calib.tau:.4f} mean={calib.mean:.4f} "
		f"std={calib.std:.4f} n={calib.n_samples} (percentile={percentile})"
	)
	# quick distribution summary
	logger.info(
		f"u distribution: min={u.min():.3f} p50={np.percentile(u,50):.3f} "
		f"p80={np.percentile(u,80):.3f} max={u.max():.3f}"
	)


if __name__ == "__main__":
	main()
