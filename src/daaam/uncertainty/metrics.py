"""Core numpy math for object-level semantic uncertainty.

All functions here are backend-agnostic (pure numpy) so they can be unit
tested in isolation and reused from both the offline refinement module and
the online grounding worker.

Notation follows the UQ-DAAAM paper:
  - r_ij : L2-normalized caption embedding of view i for object j  (R^d)
  - gamma_ij = exp(alpha * (1 - p_ij)) : per-view incoherence weight,
    where p_ij in [0, 1] is the average per-token probability of the caption
    (p_ij = exp(mean_token_logprob)). alpha = 0 disables the weight (gamma = 1).
  - z_ij = gamma_ij * r_ij : weighted caption embedding
  - Z_j = [z_1j, ..., z_rj] : incoherence-adjusted semantic evidence
  - S_j = Z_j^T Z_j + lambda * I_r : regularized semantic scatter matrix
  - u_j = log det S_j : object-level uncertainty score  (Eq. 1)

Here embeddings are stored row-wise (an (r, d) matrix ``R`` whose rows are the
per-view embeddings), so S = (diag(gamma) @ R) @ (diag(gamma) @ R)^T + lambda I.
"""

from typing import Optional, Tuple

import numpy as np


def normalize_embeddings(embeddings: np.ndarray, eps: float = 1e-12) -> np.ndarray:
	"""L2-normalize a batch of embeddings stored row-wise.

	Args:
		embeddings: (n, d) array of raw embeddings (or (d,) for a single one).
		eps: numerical floor for the norm.

	Returns:
		(n, d) row-normalized embeddings (same shape as input, promoted to 2D
		if a 1D vector was passed).
	"""
	arr = np.asarray(embeddings, dtype=np.float64)
	if arr.ndim == 1:
		arr = arr[np.newaxis, :]
	norms = np.linalg.norm(arr, axis=1, keepdims=True)
	norms = np.maximum(norms, eps)
	return arr / norms


def incoherence_weights(
	avg_logprobs: Optional[np.ndarray],
	alpha: float,
	n_views: Optional[int] = None,
) -> np.ndarray:
	"""Compute per-view incoherence weights gamma = exp(alpha * (1 - p)).

	Args:
		avg_logprobs: (n,) mean per-token log-probabilities of each caption, or
			None when log-probabilities are unavailable (falls back to gamma=1).
		alpha: scaling hyperparameter (alpha >= 0). alpha == 0 yields gamma = 1.
		n_views: number of views; required only when ``avg_logprobs`` is None.

	Returns:
		(n,) array of positive incoherence weights.
	"""
	if avg_logprobs is None or alpha == 0.0:
		if avg_logprobs is not None:
			n = len(np.atleast_1d(avg_logprobs))
		elif n_views is not None:
			n = n_views
		else:
			raise ValueError("n_views must be provided when avg_logprobs is None")
		return np.ones(n, dtype=np.float64)

	logp = np.asarray(avg_logprobs, dtype=np.float64).reshape(-1)
	# p = exp(mean token logprob), clamped to [0, 1] for numerical safety.
	p = np.clip(np.exp(logp), 0.0, 1.0)
	return np.exp(alpha * (1.0 - p))


def semantic_scatter_matrix(
	R: np.ndarray,
	gamma: np.ndarray,
	lam: float,
) -> Tuple[np.ndarray, np.ndarray]:
	"""Build the regularized semantic scatter matrix S = Z Z^T + lambda I.

	Args:
		R: (r, d) row-wise L2-normalized caption embeddings.
		gamma: (r,) incoherence weights.
		lam: regularization constant lambda > 0.

	Returns:
		(S, Z) where Z = diag(gamma) @ R is (r, d) and S is (r, r).
	"""
	R = np.asarray(R, dtype=np.float64)
	if R.ndim == 1:
		R = R[np.newaxis, :]
	gamma = np.asarray(gamma, dtype=np.float64).reshape(-1)
	Z = R * gamma[:, np.newaxis]
	r = Z.shape[0]
	S = Z @ Z.T + lam * np.eye(r)
	return S, Z


def uncertainty_logdet(S: np.ndarray) -> float:
	"""Object-level uncertainty score u = log det S (Eq. 1).

	Uses numpy.linalg.slogdet for numerical stability.
	"""
	sign, logabsdet = np.linalg.slogdet(np.asarray(S, dtype=np.float64))
	if sign <= 0:
		# S is regularized positive-definite by construction; a non-positive
		# sign indicates numerical degeneracy - return the magnitude.
		return float(logabsdet)
	return float(logabsdet)


def compute_uncertainty(
	embeddings: np.ndarray,
	avg_logprobs: Optional[np.ndarray] = None,
	alpha: float = 0.0,
	lam: float = 1e-8,
	normalize: bool = True,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
	"""Convenience wrapper: from raw caption embeddings to the uncertainty score.

	Args:
		embeddings: (r, d) per-view caption embeddings (raw or normalized).
		avg_logprobs: optional (r,) mean per-token log-probabilities.
		alpha: incoherence scaling hyperparameter.
		lam: regularization constant.
		normalize: whether to L2-normalize the embeddings first.

	Returns:
		(u, S, Z, gamma).
	"""
	R = normalize_embeddings(embeddings) if normalize else np.asarray(embeddings, dtype=np.float64)
	if R.ndim == 1:
		R = R[np.newaxis, :]
	gamma = incoherence_weights(avg_logprobs, alpha, n_views=R.shape[0])
	S, Z = semantic_scatter_matrix(R, gamma, lam)
	u = uncertainty_logdet(S)
	return u, S, Z, gamma


def schur_one_step(
	S_inv: np.ndarray,
	Z: np.ndarray,
	z_new: np.ndarray,
	gamma_new: float,
	lam: float,
) -> Tuple[float, float, float, np.ndarray]:
	"""Closed-form one-step uncertainty update when appending a candidate view.

	Implements Theorem 4.4 / Definition 4.3 of the paper:
		b     = Z z_new                          (redundancy cross-terms)
		eta   = b^T S^{-1} b                      (redundancy score)
		s     = gamma_new^2 + lambda - eta        (Schur score)
		u^{t+1} - u^{t} = log(s)

	It also returns the updated inverse of the augmented scatter matrix via the
	block-matrix inverse (Sherman-Morrison style), avoiding a full recompute.

	Args:
		S_inv: (t, t) inverse of the current scatter matrix S^{(t)}.
		Z: (t, d) current weighted embeddings (rows are z_i).
		z_new: (d,) weighted embedding of the candidate view (gamma_new * r_new).
		gamma_new: incoherence weight of the candidate view.
		lam: regularization constant.

	Returns:
		(delta_u, s, eta, S_inv_aug) where delta_u = log(s) and S_inv_aug is the
		(t+1, t+1) inverse of the augmented scatter matrix.
	"""
	S_inv = np.asarray(S_inv, dtype=np.float64)
	Z = np.asarray(Z, dtype=np.float64)
	if Z.ndim == 1:
		Z = Z[np.newaxis, :]
	z_new = np.asarray(z_new, dtype=np.float64).reshape(-1)

	b = Z @ z_new  # (t,)
	c = float(gamma_new) ** 2 + lam
	Sinv_b = S_inv @ b  # (t,)
	eta = float(b @ Sinv_b)
	s = c - eta
	# Guard against numerical non-positivity of the Schur complement.
	s_safe = max(s, 1e-300)
	delta_u = float(np.log(s_safe))

	# Block inverse of [[S, b], [b^T, c]] using Schur complement s.
	t = S_inv.shape[0]
	S_inv_aug = np.empty((t + 1, t + 1), dtype=np.float64)
	top_left = S_inv + np.outer(Sinv_b, Sinv_b) / s_safe
	S_inv_aug[:t, :t] = top_left
	S_inv_aug[:t, t] = -Sinv_b / s_safe
	S_inv_aug[t, :t] = -Sinv_b / s_safe
	S_inv_aug[t, t] = 1.0 / s_safe
	return delta_u, s, eta, S_inv_aug


class RunningUncertainty:
	"""Incrementally maintains the semantic scatter of an object's views.

	Supports O(t^2) online addition of new views (via the Schur-complement
	block-inverse update) and cheap candidate evaluation without committing.
	"""

	def __init__(self, lam: float = 1e-8, alpha: float = 0.0):
		self.lam = float(lam)
		self.alpha = float(alpha)
		self._Z = np.zeros((0, 0), dtype=np.float64)  # (t, d) weighted embeddings
		self._S_inv = np.zeros((0, 0), dtype=np.float64)
		self._u = float("-inf")
		self._d: Optional[int] = None

	@property
	def n_views(self) -> int:
		return self._Z.shape[0]

	@property
	def uncertainty(self) -> float:
		return self._u

	def _weighted(self, embedding: np.ndarray, avg_logprob: Optional[float]) -> Tuple[np.ndarray, float]:
		r = normalize_embeddings(embedding)[0]
		if avg_logprob is None or self.alpha == 0.0:
			gamma = 1.0
		else:
			gamma = float(incoherence_weights(np.array([avg_logprob]), self.alpha)[0])
		return gamma * r, gamma

	def _recompute(self) -> None:
		S = self._Z @ self._Z.T + self.lam * np.eye(self._Z.shape[0])
		self._S_inv = np.linalg.inv(S)
		self._u = uncertainty_logdet(S)

	def init_from_views(
		self,
		embeddings: np.ndarray,
		avg_logprobs: Optional[np.ndarray] = None,
	) -> float:
		"""Initialize state from a batch of views. Returns the uncertainty."""
		R = normalize_embeddings(embeddings)
		gamma = incoherence_weights(avg_logprobs, self.alpha, n_views=R.shape[0])
		self._Z = R * gamma[:, np.newaxis]
		self._d = self._Z.shape[1]
		self._recompute()
		return self._u

	def evaluate_candidate(
		self,
		embedding: np.ndarray,
		avg_logprob: Optional[float] = None,
	) -> Tuple[float, float]:
		"""Compute (delta_u, new_u) if the candidate view were added.

		Does not mutate the running state.
		"""
		if self.n_views == 0:
			raise ValueError("evaluate_candidate requires at least one existing view")
		z_new, gamma_new = self._weighted(embedding, avg_logprob)
		delta_u, _s, _eta, _S_inv_aug = schur_one_step(
			self._S_inv, self._Z, z_new, gamma_new, self.lam
		)
		return delta_u, self._u + delta_u

	def add_view(
		self,
		embedding: np.ndarray,
		avg_logprob: Optional[float] = None,
	) -> float:
		"""Add a view and update the running uncertainty. Returns the new u."""
		z_new, gamma_new = self._weighted(embedding, avg_logprob)
		if self.n_views == 0:
			self._Z = z_new[np.newaxis, :]
			self._d = self._Z.shape[1]
			self._recompute()
			return self._u
		delta_u, _s, _eta, S_inv_aug = schur_one_step(
			self._S_inv, self._Z, z_new, gamma_new, self.lam
		)
		self._Z = np.vstack([self._Z, z_new[np.newaxis, :]])
		self._S_inv = S_inv_aug
		self._u = self._u + delta_u
		return self._u
