"""Object-level semantic uncertainty quantification for UQ-DAAAM.

Implements the object-level uncertainty score (log-determinant of the
incoherence-weighted semantic scatter matrix) and the closed-form one-step
Schur-complement update used for budgeted active view refinement.

Reference: "Remember with Confidence: Uncertainty Quantification for
Spatio-temporal Memory with Probabilistic Guarantees" (UQ-DAAAM).
"""

from daaam.uncertainty.metrics import (
	normalize_embeddings,
	incoherence_weights,
	semantic_scatter_matrix,
	uncertainty_logdet,
	compute_uncertainty,
	schur_one_step,
	RunningUncertainty,
)
from daaam.uncertainty.calibration import (
	UncertaintyCalibration,
	compute_threshold,
	fit_calibration,
)

__all__ = [
	"normalize_embeddings",
	"incoherence_weights",
	"semantic_scatter_matrix",
	"uncertainty_logdet",
	"compute_uncertainty",
	"schur_one_step",
	"RunningUncertainty",
	"UncertaintyCalibration",
	"compute_threshold",
	"fit_calibration",
]
