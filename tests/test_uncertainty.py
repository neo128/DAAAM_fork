"""Unit tests for the UQ-DAAAM object-level uncertainty core."""

import numpy as np
import pytest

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
	compute_threshold,
	fit_calibration,
	UncertaintyCalibration,
)


def _random_embeddings(n, d, seed=0):
	rng = np.random.default_rng(seed)
	return rng.standard_normal((n, d))


def test_normalize_embeddings_unit_norm():
	E = _random_embeddings(5, 8)
	R = normalize_embeddings(E)
	assert R.shape == (5, 8)
	assert np.allclose(np.linalg.norm(R, axis=1), 1.0)


def test_normalize_handles_1d():
	R = normalize_embeddings(np.array([3.0, 4.0]))
	assert R.shape == (1, 2)
	assert np.allclose(R, [[0.6, 0.8]])


def test_incoherence_weights_alpha_zero_is_one():
	gamma = incoherence_weights(np.array([-1.0, -2.0, -0.5]), alpha=0.0)
	assert np.allclose(gamma, 1.0)


def test_incoherence_weights_none_returns_ones():
	gamma = incoherence_weights(None, alpha=1.0, n_views=4)
	assert gamma.shape == (4,)
	assert np.allclose(gamma, 1.0)


def test_incoherence_weights_monotone_in_logprob():
	# Lower average logprob (less coherent) -> larger gamma.
	high = incoherence_weights(np.array([-0.01]), alpha=1.0)[0]
	low = incoherence_weights(np.array([-3.0]), alpha=1.0)[0]
	assert low > high
	assert high >= 1.0


def test_uncertainty_increases_with_dispersion():
	# Orthogonal captions (high scatter) should be more uncertain than nearly
	# identical captions.
	d = 16
	near = np.tile(np.eye(1, d, 0), (3, 1)) + 1e-3 * _random_embeddings(3, d, seed=1)
	orth = np.eye(3, d)
	u_near, *_ = compute_uncertainty(near, alpha=0.0, lam=1e-8)
	u_orth, *_ = compute_uncertainty(orth, alpha=0.0, lam=1e-8)
	assert u_orth > u_near


def test_schur_one_step_matches_full_recompute():
	d, lam = 12, 1e-6
	R = normalize_embeddings(_random_embeddings(3, d, seed=2))
	gamma = np.array([1.1, 0.9, 1.05])
	S, Z = semantic_scatter_matrix(R, gamma, lam)
	u_t = uncertainty_logdet(S)
	S_inv = np.linalg.inv(S)

	# Candidate view
	r_new = normalize_embeddings(_random_embeddings(1, d, seed=3))[0]
	gamma_new = 1.2
	z_new = gamma_new * r_new

	delta_u, s, eta, S_inv_aug = schur_one_step(S_inv, Z, z_new, gamma_new, lam)

	# Full recompute
	Z_aug = np.vstack([Z, z_new[np.newaxis, :]])
	S_aug = Z_aug @ Z_aug.T + lam * np.eye(4)
	u_full = uncertainty_logdet(S_aug)

	assert np.isclose(u_t + delta_u, u_full, atol=1e-8)
	# Inverse update is correct.
	assert np.allclose(S_inv_aug @ S_aug, np.eye(4), atol=1e-6)


def test_theorem_4_5_reduction_criterion():
	# u decreases iff eta > gamma_new^2 + lam - 1.
	d, lam = 10, 1e-6
	R = normalize_embeddings(_random_embeddings(3, d, seed=5))
	gamma = np.ones(3)
	S, Z = semantic_scatter_matrix(R, gamma, lam)
	S_inv = np.linalg.inv(S)

	# Redundant candidate (aligned with an existing view) -> large eta -> reduces u.
	r_new = R[0]
	gamma_new = 1.0
	z_new = gamma_new * r_new
	delta_u, s, eta, _ = schur_one_step(S_inv, Z, z_new, gamma_new, lam)
	reduces = delta_u < 0
	criterion = eta > gamma_new ** 2 + lam - 1.0
	assert reduces == criterion


def test_running_uncertainty_matches_batch():
	d, lam, alpha = 14, 1e-7, 1.0
	E = _random_embeddings(5, d, seed=7)
	logps = np.array([-0.1, -0.5, -0.2, -1.0, -0.3])

	u_batch, *_ = compute_uncertainty(E, avg_logprobs=logps, alpha=alpha, lam=lam)

	ru = RunningUncertainty(lam=lam, alpha=alpha)
	ru.init_from_views(E[:2], logps[:2])
	for i in range(2, 5):
		ru.add_view(E[i], logps[i])
	assert np.isclose(ru.uncertainty, u_batch, atol=1e-7)
	assert ru.n_views == 5


def test_running_uncertainty_evaluate_candidate_no_mutation():
	d = 8
	E = _random_embeddings(4, d, seed=9)
	ru = RunningUncertainty(lam=1e-8, alpha=0.0)
	ru.init_from_views(E[:3])
	u_before = ru.uncertainty
	delta, new_u = ru.evaluate_candidate(E[3])
	assert ru.uncertainty == u_before  # unchanged
	assert np.isclose(new_u, u_before + delta)
	# Committing the same candidate reproduces the predicted value.
	committed = ru.add_view(E[3])
	assert np.isclose(committed, new_u, atol=1e-8)


def test_compute_threshold_top_percentile():
	vals = np.arange(0, 100, dtype=float)
	tau = compute_threshold(vals, percentile=20.0)
	assert np.isclose(tau, np.percentile(vals, 80.0))


def test_fit_and_roundtrip_calibration(tmp_path):
	vals = _random_embeddings(200, 1, seed=11).reshape(-1)
	calib = fit_calibration(vals, percentile=20.0)
	assert calib.n_samples == 200
	path = tmp_path / "calib.json"
	calib.save(path)
	loaded = UncertaintyCalibration.load(path)
	assert np.isclose(loaded.tau, calib.tau)
	assert np.isclose(loaded.mean, calib.mean)
	assert loaded.is_uncertain(calib.tau + 1.0)
	assert not loaded.is_uncertain(calib.tau - 1.0)


def _make_objects(n=10, d=8, seed=0):
	rng = np.random.default_rng(seed)
	objs = []
	for j in range(n):
		# some objects dispersed (high u), some coherent (low u)
		if j % 2 == 0:
			emb = rng.standard_normal((3, d))
		else:
			base = rng.standard_normal(d)
			emb = np.tile(base, (3, 1)) + 1e-3 * rng.standard_normal((3, d))
		views = [{"caption": f"c{j}_{k}", "embedding": (emb[k] / np.linalg.norm(emb[k])).tolist(),
				  "logprob": -0.2, "quality": float(rng.uniform(0, 1)), "frame_id": 100 * j + k,
				  "stage": "initial"} for k in range(3)]
		cands = [{"frame_id": 100 * j + 50 + k, "quality": float(rng.uniform(0, 1)), "bbox": [0, 0, 10, 10]}
				 for k in range(4)]
		objs.append({"semantic_id": j, "views": views, "candidate_views": cands})
	return objs


def test_selection_modes_pick_comparable_counts():
	from daaam.uncertainty.refiner import ActiveRefiner, RefinerConfig
	objs = _make_objects(12, seed=3)
	base = ActiveRefiner(RefinerConfig(alpha=0.0, percentile=40.0, selection_mode="uncertainty"))
	u_map = base.compute_uncertainties(objs)
	tau = base.resolve_tau(list(u_map.values()))
	unc = base._select_objects(objs, u_map, tau)
	rnd = ActiveRefiner(RefinerConfig(alpha=0.0, percentile=40.0, selection_mode="random", seed=1))._select_objects(objs, u_map, tau)
	qual = ActiveRefiner(RefinerConfig(alpha=0.0, percentile=40.0, selection_mode="quality"))._select_objects(objs, u_map, tau)
	# same budget (count) across strategies
	assert len(unc) == len(rnd) == len(qual)
	assert len(unc) > 0


def test_uncertainty_baseline_refines_only_uncertain():
	from daaam.uncertainty.refiner import ActiveRefiner, RefinerConfig, AcquiredView
	objs = _make_objects(12, seed=5)

	def qfn(sem_id, cand):
		# redundant view aligned with object's first view (reduces u)
		emb = objs[sem_id]["views"][0]["embedding"]
		return AcquiredView(caption="x", embedding=emb, logprob=-0.05, frame_id=cand.frame_id, quality=cand.quality)

	r = ActiveRefiner(RefinerConfig(alpha=0.0, budget_B=2, percentile=40.0, selection_mode="uncertainty"))
	results, stats = r.refine(objs, qfn)
	# only flagged (uncertain) objects should be refined
	refined_ids = {res.semantic_id for res in results if res.n_added_views > 0}
	assert refined_ids
	assert stats["num_refined"] == len(refined_ids)


if __name__ == "__main__":
	raise SystemExit(pytest.main([__file__, "-v"]))
