"""Calibration utilities for the object-level uncertainty threshold.

The refinement trigger threshold ``tau`` is defined (paper Sec. 5) as a
percentile of the object-level uncertainty distribution computed on a held-out
calibration set. We also expose the mean/std used to normalize scores.
"""

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Union

import numpy as np


DEFAULT_PERCENTILE = 20.0


def compute_threshold(uncertainties: np.ndarray, percentile: float = DEFAULT_PERCENTILE) -> float:
	"""Return the top-``percentile`` threshold of the uncertainty distribution.

	The paper triggers refinement for objects whose uncertainty exceeds the
	top-20th-percentile (i.e. the 80th percentile of the distribution), so an
	object is "uncertain" when u_j > tau.
	"""
	arr = np.asarray(uncertainties, dtype=np.float64).reshape(-1)
	if arr.size == 0:
		raise ValueError("Cannot compute threshold from an empty distribution")
	# "top 20th percentile" == 80th percentile of the values.
	q = 100.0 - float(percentile)
	return float(np.percentile(arr, q))


@dataclass
class UncertaintyCalibration:
	"""Holds the calibrated threshold and normalization statistics."""

	tau: float
	mean: float
	std: float
	percentile: float = DEFAULT_PERCENTILE
	n_samples: int = 0

	def normalize(self, u: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
		"""Standardize a raw uncertainty score using calibration statistics."""
		std = self.std if self.std > 1e-12 else 1.0
		return (u - self.mean) / std

	def is_uncertain(self, u: float) -> bool:
		"""Whether a raw uncertainty score exceeds the refinement threshold."""
		return float(u) > self.tau

	def save(self, path: Union[str, Path]) -> None:
		path = Path(path)
		path.parent.mkdir(parents=True, exist_ok=True)
		with open(path, "w") as f:
			json.dump(asdict(self), f, indent=2)

	@classmethod
	def load(cls, path: Union[str, Path]) -> "UncertaintyCalibration":
		with open(path, "r") as f:
			data = json.load(f)
		return cls(**data)


def fit_calibration(
	uncertainties: np.ndarray,
	percentile: float = DEFAULT_PERCENTILE,
) -> UncertaintyCalibration:
	"""Fit a calibration (threshold + normalization stats) from raw scores."""
	arr = np.asarray(uncertainties, dtype=np.float64).reshape(-1)
	if arr.size == 0:
		raise ValueError("Cannot fit calibration from an empty distribution")
	return UncertaintyCalibration(
		tau=compute_threshold(arr, percentile),
		mean=float(np.mean(arr)),
		std=float(np.std(arr)),
		percentile=float(percentile),
		n_samples=int(arr.size),
	)


def resolve_threshold(
	calibration_path: Optional[Union[str, Path]],
	explicit_tau: Optional[float],
	uncertainties: Optional[np.ndarray] = None,
	percentile: float = DEFAULT_PERCENTILE,
) -> float:
	"""Resolve the refinement threshold from config precedence.

	Precedence: explicit tau > calibration file > percentile of the provided
	in-memory uncertainty distribution.
	"""
	if explicit_tau is not None:
		return float(explicit_tau)
	if calibration_path is not None and Path(calibration_path).exists():
		return UncertaintyCalibration.load(calibration_path).tau
	if uncertainties is not None and len(uncertainties) > 0:
		return compute_threshold(uncertainties, percentile)
	raise ValueError(
		"Cannot resolve threshold: provide explicit_tau, a calibration file, "
		"or a non-empty uncertainty distribution"
	)
