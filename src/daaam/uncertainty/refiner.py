"""Budgeted active view refinement (UQ-DAAAM Sec. 4.2, Algorithm 1).

Given per-object multi-view evidence, this module:
  1. computes each object's uncertainty u_j = log det S_j from its initial views;
  2. derives the refinement threshold tau (a percentile of the u distribution,
     unless an explicit tau/calibration is supplied);
  3. for each uncertain object (u_j > tau), ranks the feasible candidate views by
     the DAAAM view-quality heuristic q_ij and acquires up to B additional views
     (the BOED proxy rule, Prop. 4.7), updating u_j online via the Schur-complement
     one-step update until u_j <= tau, the budget is exhausted, or no candidate
     views remain.

The concrete "acquire a view" operation (running the VLM on a candidate frame and
embedding the resulting caption) is injected via a ``view_query_fn`` callback, so
the same algorithm serves both the offline refinement script and the online
grounding worker.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from daaam.uncertainty.metrics import RunningUncertainty
from daaam.uncertainty.calibration import compute_threshold, DEFAULT_PERCENTILE
from daaam.utils.logging import PipelineLogger, get_default_logger


@dataclass
class CandidateView:
	"""A feasible refinement view (unselected but visible frame)."""
	frame_id: int
	quality: float
	bbox: List[float] = field(default_factory=list)


@dataclass
class AcquiredView:
	"""Result of acquiring (VLM-querying) a candidate view during refinement."""
	caption: str
	embedding: List[float]
	logprob: Optional[float] = None
	frame_id: int = -1
	quality: float = 0.0


@dataclass
class ObjectRefinementResult:
	"""Per-object outcome of active refinement."""
	semantic_id: int
	u_pre: float
	u_post: float
	n_initial_views: int
	n_added_views: int
	refined: bool
	captions: List[str]
	stages: List[str]
	embeddings: List[List[float]]
	incoherence: List[float]
	frame_ids: List[int]
	qualities: List[float]
	logprobs: List[Optional[float]]


# Signature: (semantic_id, candidate_view) -> Optional[AcquiredView]
ViewQueryFn = Callable[[int, CandidateView], Optional[AcquiredView]]


@dataclass
class RefinerConfig:
	alpha: float = 1.0
	lam: float = 1e-8
	budget_B: int = 2
	percentile: float = DEFAULT_PERCENTILE
	threshold_tau: Optional[float] = None
	calibration_path: Optional[str] = None
	# Baselines (paper Sec. 5.1): which objects to refine and how to pick views.
	#   selection_mode: "uncertainty" (UQ-DAAAM), "random" (DAAAM-RR),
	#                   "quality" (DAAAM-QR, lowest view-quality objects)
	#   view_selection: "quality" (q_ij proxy rule) or "random"
	selection_mode: str = "uncertainty"
	view_selection: str = "quality"
	seed: int = 0


class ActiveRefiner:
	"""Runs budgeted uncertainty-driven active refinement over a set of objects."""

	def __init__(self, config: Optional[RefinerConfig] = None, logger: Optional[PipelineLogger] = None):
		self.config = config or RefinerConfig()
		self.logger = logger or get_default_logger()

	def _build_running(self, views: List[dict]) -> Optional[RunningUncertainty]:
		"""Initialize a RunningUncertainty from an object's initial view records."""
		embeddings = [v.get("embedding") for v in views if v.get("embedding") is not None]
		if not embeddings:
			return None
		raw_logprobs = [v.get("logprob") for v in views if v.get("embedding") is not None]
		# A missing logprob yields gamma=1 (logp=0 => p=1 => gamma=exp(alpha*0)=1).
		if any(lp is not None for lp in raw_logprobs):
			logprobs = np.array([0.0 if lp is None else float(lp) for lp in raw_logprobs], dtype=np.float64)
		else:
			logprobs = None
		ru = RunningUncertainty(lam=self.config.lam, alpha=self.config.alpha)
		ru.init_from_views(np.asarray(embeddings, dtype=np.float64), avg_logprobs=logprobs)
		return ru

	def compute_uncertainties(self, objects: List[dict]) -> Dict[int, float]:
		"""Compute u_pre for every object with usable view embeddings."""
		u_map: Dict[int, float] = {}
		for obj in objects:
			ru = self._build_running(obj.get("views", []))
			if ru is not None and ru.n_views > 0:
				u_map[int(obj["semantic_id"])] = ru.uncertainty
		return u_map

	def resolve_tau(self, u_values: List[float]) -> float:
		"""Resolve the refinement threshold tau.

		Precedence: explicit threshold_tau > calibration file > percentile over
		the current in-memory uncertainty distribution.
		"""
		if self.config.threshold_tau is not None:
			return float(self.config.threshold_tau)
		cpath = self.config.calibration_path
		if cpath:
			from pathlib import Path as _Path
			if _Path(cpath).exists():
				from daaam.uncertainty.calibration import UncertaintyCalibration
				calib = UncertaintyCalibration.load(cpath)
				self.logger.info(f"[UQ refine] Using calibrated tau={calib.tau:.4f} from {cpath}")
				return float(calib.tau)
			self.logger.warning(f"[UQ refine] calibration_path {cpath} not found; falling back to percentile")
		if not u_values:
			return float("inf")
		return compute_threshold(np.asarray(u_values), self.config.percentile)

	def _select_objects(self, objects: List[dict], u_pre_map: Dict[int, float], tau: float) -> set:
		"""Choose which objects to refine per the configured selection_mode.

		- uncertainty: objects with u_pre > tau (UQ-DAAAM).
		- random: a random subset (DAAAM-RR).
		- quality: the lowest mean-view-quality objects (DAAAM-QR).
		Random/quality select the same count as uncertainty flags, for a
		comparable additional-query budget.
		"""
		eligible = [int(o["semantic_id"]) for o in objects if int(o["semantic_id"]) in u_pre_map]
		uncertain = {sid for sid in eligible if u_pre_map[sid] > tau}
		mode = self.config.selection_mode
		if mode == "uncertainty":
			return uncertain
		k = len(uncertain)
		if k == 0:
			return set()
		if mode == "random":
			import random as _random
			rng = _random.Random(self.config.seed)
			return set(rng.sample(eligible, min(k, len(eligible))))
		if mode == "quality":
			def _mean_quality(o):
				qs = [float(v.get("quality", 0.0)) for v in o.get("views", [])]
				return float(np.mean(qs)) if qs else 0.0
			ranked = sorted(
				[o for o in objects if int(o["semantic_id"]) in u_pre_map],
				key=_mean_quality,
			)
			return {int(o["semantic_id"]) for o in ranked[:k]}
		self.logger.warning(f"Unknown selection_mode '{mode}'; defaulting to uncertainty")
		return uncertain

	def refine(
		self,
		objects: List[dict],
		view_query_fn: Optional[ViewQueryFn] = None,
	) -> Tuple[List[ObjectRefinementResult], Dict]:
		"""Run active refinement over objects.

		Args:
			objects: list of object-view records (from ``object_views.json``), each
				with "semantic_id", "views" (initial), and "candidate_views".
			view_query_fn: callback to acquire a candidate view's caption/embedding.
				If None, no additional views are acquired (uncertainty is still
				computed and objects are flagged) - useful for a dry run.

		Returns:
			(results, stats).
		"""
		# 1) initial uncertainties + threshold
		u_pre_map = self.compute_uncertainties(objects)
		tau = self.resolve_tau(list(u_pre_map.values()))
		self.logger.info(
			f"[UQ refine] {len(u_pre_map)} objects with UQ; tau={tau:.4f} "
			f"(mode={self.config.selection_mode}, view={self.config.view_selection}, "
			f"percentile={self.config.percentile}, explicit={self.config.threshold_tau is not None})"
		)

		# object-selection set for the configured mode (baselines DAAAM-RR/QR).
		# The number of objects selected matches the uncertainty flag count so the
		# additional-query budget is comparable across strategies.
		flagged_ids = self._select_objects(objects, u_pre_map, tau)

		results: List[ObjectRefinementResult] = []
		n_flagged = 0
		n_refined = 0
		added_counts: List[int] = []
		deltas: List[float] = []

		for obj in objects:
			sem_id = int(obj["semantic_id"])
			init_views = obj.get("views", [])
			ru = self._build_running(init_views)
			if ru is None or ru.n_views == 0:
				continue

			u_pre = ru.uncertainty
			captions = [v.get("caption", "") for v in init_views]
			stages = [v.get("stage", "initial") for v in init_views]
			frame_ids = [int(v.get("frame_id", -1)) for v in init_views]
			qualities = [float(v.get("quality", 0.0)) for v in init_views]
			logprobs = [v.get("logprob") for v in init_views]
			embeddings = [v.get("embedding") for v in init_views]

			uncertain = sem_id in flagged_ids
			n_added = 0
			if uncertain:
				n_flagged += 1

			if uncertain and view_query_fn is not None and self.config.budget_B > 0:
				# candidate views not already used
				used_frames = set(frame_ids)
				candidates = [
					CandidateView(int(c["frame_id"]), float(c.get("quality", 0.0)), list(c.get("bbox", [])))
					for c in obj.get("candidate_views", [])
					if int(c["frame_id"]) not in used_frames
				]
				if self.config.view_selection == "random":
					import random as _random
					_random.Random(self.config.seed + sem_id).shuffle(candidates)
				else:
					candidates.sort(key=lambda c: c.quality, reverse=True)  # q_ij proxy rule

				# Early-stop once resolved only applies to uncertainty-driven refinement;
				# RR/QR baselines spend the full budget regardless of the threshold.
				stop_on_resolved = self.config.selection_mode == "uncertainty"
				budget = self.config.budget_B
				for cand in candidates:
					if budget <= 0 or (stop_on_resolved and ru.uncertainty <= tau):
						break
					acq = view_query_fn(sem_id, cand)
					if acq is None or acq.embedding is None:
						continue
					ru.add_view(np.asarray(acq.embedding, dtype=np.float64), acq.logprob)
					captions.append(acq.caption)
					stages.append("refinement")
					frame_ids.append(int(acq.frame_id))
					qualities.append(float(acq.quality))
					logprobs.append(acq.logprob)
					embeddings.append(acq.embedding)
					n_added += 1
					budget -= 1
					used_frames.add(int(acq.frame_id))

			u_post = ru.uncertainty
			if n_added > 0:
				n_refined += 1
				added_counts.append(n_added)
				deltas.append(u_post - u_pre)

			# recompute incoherence for reporting (alpha applied consistently)
			from daaam.uncertainty.metrics import incoherence_weights
			inc = [
				float(incoherence_weights(np.array([lp]) if lp is not None else None, self.config.alpha, n_views=1)[0])
				for lp in logprobs
			]

			results.append(ObjectRefinementResult(
				semantic_id=sem_id,
				u_pre=u_pre,
				u_post=u_post,
				n_initial_views=len(init_views),
				n_added_views=n_added,
				refined=n_added > 0,
				captions=captions,
				stages=stages,
				embeddings=embeddings,
				incoherence=inc,
				frame_ids=frame_ids,
				qualities=qualities,
				logprobs=logprobs,
			))

		# uncertainty reduction rate over initially-uncertain objects
		flagged_results = [r for r in results if r.u_pre > tau]
		resolved = sum(1 for r in flagged_results if r.u_post <= tau)
		urr = (resolved / len(flagged_results)) if flagged_results else 0.0

		stats = {
			"tau": tau,
			"num_objects": len(results),
			"num_flagged": n_flagged,
			"num_refined": n_refined,
			"mean_added_views": float(np.mean(added_counts)) if added_counts else 0.0,
			"mean_delta_u": float(np.mean(deltas)) if deltas else 0.0,
			"mean_u_pre": float(np.mean([r.u_pre for r in results])) if results else 0.0,
			"mean_u_post": float(np.mean([r.u_post for r in results])) if results else 0.0,
			"uncertainty_reduction_rate": urr,
		}
		self.logger.info(
			f"[UQ refine] flagged={n_flagged} refined={n_refined} URR={urr:.3f} "
			f"mean_delta_u={stats['mean_delta_u']:.4f}"
		)
		return results, stats


def load_object_views(path) -> Tuple[List[dict], float]:
	"""Load ``object_views.json``; returns (objects, uncertainty_lambda)."""
	import json
	from pathlib import Path
	with open(Path(path), "r") as f:
		data = json.load(f)
	return data.get("objects", []), float(data.get("uncertainty_lambda", 1e-8))
