"""UQ-DAAAM offline refinement pipeline.

Given a DAAAM output directory (``dsg.json`` + ``object_views.json``), this
script:
  1. computes each object's semantic uncertainty u = log det S from its
     multi-view captions;
  2. flags objects above the calibrated threshold tau and, optionally, acquires
     up to B additional views by re-querying the VLM on the highest-quality
     candidate frames (active refinement, Schur-complement online update);
  3. fuses the (possibly refined) multi-view captions into a single description
     with a constrained, stage-aware LLM aggregation step;
  4. writes ``description`` / ``uncertainty`` / ``fused_caption`` (and a
     recomputed sentence embedding) back into the scene graph -> ``dsg_uq.json``;
  5. saves ``uq_stats.yaml`` (flagged / refined counts, URR, mean delta_u).

Active view acquisition (step 2) requires ``--frames-dir`` (per-frame RGB named
by global frame id) and the DAM + sentence-embedding models. Without it, the
script still computes uncertainty, fuses existing captions, and writes back.
"""

import json
from pathlib import Path
from typing import Optional, Dict, List

import click
import numpy as np
import yaml

from daaam.uncertainty.refiner import (
	ActiveRefiner,
	RefinerConfig,
	CandidateView,
	AcquiredView,
	load_object_views,
)
from daaam.utils.logging import get_default_logger

logger = get_default_logger()


class DamViewProvider:
	"""Acquires a refinement view by re-querying DAM on a candidate frame.

	Loads the RGB frame for a candidate view from ``frames_dir`` (files named by
	global frame id), builds a bounding-box mask (the exact instance mask is not
	persisted), queries DAM with per-token log-probabilities, and embeds the
	caption. Returns None on any failure.
	"""

	def __init__(self, frames_dir: Path, sentence_model_name: str, dam_kwargs: Optional[Dict] = None):
		self.frames_dir = Path(frames_dir)
		self._frame_cache: Dict[int, "np.ndarray"] = {}
		# lazy heavy imports/models
		from daaam.query_manager.dam import DAMAgentPanoptic
		from daaam.utils.embedding import SentenceEmbeddingHandler
		import torch

		self.dam = DAMAgentPanoptic(**(dam_kwargs or {}))
		device = "cuda" if torch.cuda.is_available() else "cpu"
		self.embedder = SentenceEmbeddingHandler(model_name=sentence_model_name, device=device)

	def _load_frame(self, frame_id: int):
		if frame_id in self._frame_cache:
			return self._frame_cache[frame_id]
		import cv2
		candidates = []
		for ext in (".png", ".jpg", ".jpeg"):
			for name in (f"{frame_id}", f"{frame_id:06d}"):
				candidates.append(self.frames_dir / f"{name}{ext}")
		# glob fallback for datasets whose frames embed the index in the name,
		# e.g. CODa "2d_rect_cam0_0_{frame_id}.png"
		for ext in ("png", "jpg", "jpeg"):
			candidates.extend(sorted(self.frames_dir.glob(f"*_{frame_id}.{ext}")))
		for p in candidates:
			if p.exists():
				img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
				self._frame_cache[frame_id] = img
				return img
		return None

	def __call__(self, semantic_id: int, cand: CandidateView) -> Optional[AcquiredView]:
		from PIL import Image as PILImage
		img = self._load_frame(cand.frame_id)
		if img is None or not cand.bbox:
			return None
		h, w = img.shape[:2]
		mask = np.zeros((h, w), dtype=np.uint8)
		x1, y1, x2, y2 = [int(v) for v in cand.bbox[:4]]
		x1, x2 = max(0, x1), min(w, x2)
		y1, y2 = max(0, y1), min(h, y2)
		if x2 <= x1 or y2 <= y1:
			return None
		mask[y1:y2, x1:x2] = 255

		pil = PILImage.fromarray(img)
		mask_pil = PILImage.fromarray(mask, mode="L")
		try:
			descs, logps = self.dam.query_multi_image_multi_mask_with_logprobs(
				image_mask_pairs=[(pil, [mask_pil])],
				query="Describe what you see in this region.",
			)
			caption = descs[0][0] if descs and descs[0] else ""
			logprob = logps[0][0] if logps and logps[0] else None
		except Exception as e:
			logger.error(f"DAM refine query failed for sem {semantic_id} frame {cand.frame_id}: {e}")
			return None
		if not caption:
			return None
		emb = self.embedder.extract_text_embeddings_with_format(
			[caption], prefix="an object that looks like '", postfix="'", show_progress=False
		)[0]
		return AcquiredView(
			caption=caption,
			embedding=emb.tolist(),
			logprob=logprob,
			frame_id=cand.frame_id,
			quality=cand.quality,
		)


def _write_back_to_dsg(
	dsg_path: Path,
	out_path: Path,
	fused_by_id: Dict[int, str],
	uncertainty_by_id: Dict[int, float],
	embedding_by_id: Dict[int, List[float]],
) -> bool:
	"""Write fused caption / uncertainty / embedding back into the scene graph."""
	try:
		import spark_dsg as sdsg
	except Exception as e:
		logger.warning(f"spark_dsg unavailable ({e}); skipping DSG write-back")
		return False

	try:
		scene_graph = sdsg.DynamicSceneGraph.load(str(dsg_path))
	except Exception as e:
		logger.error(f"Failed to load DSG {dsg_path}: {e}")
		return False

	def _update_layer(layer):
		for node in layer.nodes:
			sem = node.attributes.semantic_label
			if sem not in fused_by_id:
				continue
			metadata = dict(node.attributes.metadata.get())
			metadata["description"] = fused_by_id[sem]
			metadata["fused_caption"] = fused_by_id[sem]
			if sem in uncertainty_by_id and uncertainty_by_id[sem] is not None:
				metadata["uncertainty"] = float(uncertainty_by_id[sem])
			if sem in embedding_by_id and embedding_by_id[sem] is not None:
				metadata["sentence_embedding_feature"] = embedding_by_id[sem]
			node.attributes.metadata.set(metadata)

	_update_layer(scene_graph.get_layer(sdsg.DsgLayers.OBJECTS))
	if scene_graph.has_layer("BACKGROUND_OBJECTS"):
		_update_layer(scene_graph.get_layer("BACKGROUND_OBJECTS"))

	scene_graph.save(str(out_path))
	logger.info(f"Wrote refined scene graph to {out_path}")
	return True


@click.command()
@click.option("--data-dir", type=click.Path(exists=True), required=True, help="DAAAM output dir with dsg.json and object_views.json")
@click.option("--frames-dir", type=click.Path(exists=True), default=None, help="Dir of per-frame RGB images named by global frame id (enables active acquisition)")
@click.option("--enable-acquire/--no-acquire", default=False, help="Actually re-query DAM for refinement views (requires --frames-dir)")
@click.option("--fusion-model", type=str, default="qwen3.7-plus", help="LLM used for multi-view caption fusion (must exist on the configured gateway)")
@click.option("--sentence-model", type=str, default="sentence-transformers/sentence-t5-xl", help="Sentence embedding model")
@click.option("--alpha", type=float, default=1.0, help="Incoherence weight scaling (0 disables gamma)")
@click.option("--lam", type=float, default=None, help="Log-det regularization (defaults to value in object_views.json)")
@click.option("--budget", type=int, default=2, help="Per-object refinement budget B")
@click.option("--percentile", type=float, default=20.0, help="Top-percentile threshold for refinement")
@click.option("--tau", type=float, default=None, help="Explicit uncertainty threshold (overrides percentile)")
@click.option("--calibration-path", type=str, default=None, help="Path to a saved calibration.json (used when --tau is not set)")
@click.option("--selection-mode", type=click.Choice(["uncertainty", "random", "quality"]), default="uncertainty",
			  help="Object selection: uncertainty (UQ-DAAAM), random (DAAAM-RR), quality (DAAAM-QR)")
@click.option("--view-selection", type=click.Choice(["quality", "random"]), default="quality",
			  help="Refinement view selection: quality (q_ij proxy) or random")
@click.option("--seed", type=int, default=0, help="Random seed for baseline selection")
@click.option("--no-fusion", is_flag=True, default=False, help="Skip LLM caption fusion")
def main(data_dir, frames_dir, enable_acquire, fusion_model, sentence_model,
		 alpha, lam, budget, percentile, tau, calibration_path,
		 selection_mode, view_selection, seed, no_fusion):
	data_dir = Path(data_dir)
	views_path = data_dir / "object_views.json"
	dsg_path = data_dir / "dsg.json"

	objects, lam_default = load_object_views(views_path)
	lam = lam if lam is not None else lam_default
	logger.info(f"Loaded {len(objects)} object view records (lambda={lam})")

	# 1-2) uncertainty + budgeted active refinement
	view_query_fn = None
	if enable_acquire:
		if not frames_dir:
			raise click.UsageError("--enable-acquire requires --frames-dir")
		view_query_fn = DamViewProvider(Path(frames_dir), sentence_model)

	refiner = ActiveRefiner(RefinerConfig(
		alpha=alpha, lam=lam, budget_B=budget, percentile=percentile, threshold_tau=tau,
		calibration_path=calibration_path,
		selection_mode=selection_mode, view_selection=view_selection, seed=seed,
	))
	results, stats = refiner.refine(objects, view_query_fn)

	# 3) fuse multi-view captions (parallel LLM calls)
	fused_by_id: Dict[int, str] = {}
	uncertainty_by_id: Dict[int, float] = {res.semantic_id: res.u_post for res in results}
	if no_fusion:
		for res in results:
			fused_by_id[res.semantic_id] = res.captions[-1] if res.captions else ""
	else:
		from daaam.uncertainty.fusion import CaptionFuser
		fuser = CaptionFuser(model_name=fusion_model, root_dir=Path.cwd())
		fuse_items = [(res.captions, res.stages) for res in results]
		try:
			fused_list = fuser.fuse_batch(fuse_items, max_parallel=8)
			fused_by_id = {res.semantic_id: fc.fused_caption for res, fc in zip(results, fused_list)}
		except Exception as e:
			logger.error(f"Batch fusion failed ({e}); falling back to last captions")
			fused_by_id = {res.semantic_id: (res.captions[-1] if res.captions else "") for res in results}

	# 4) recompute sentence embeddings from fused captions + write back to DSG
	embedding_by_id: Dict[int, List[float]] = {}
	try:
		import torch
		from daaam.utils.embedding import SentenceEmbeddingHandler
		device = "cuda" if torch.cuda.is_available() else "cpu"
		embedder = SentenceEmbeddingHandler(model_name=sentence_model, device=device)
		valid = [(sid, cap) for sid, cap in fused_by_id.items() if cap and cap.lower() != "unknown"]
		if valid:
			embs = embedder.extract_text_embeddings_with_format(
				[c for _, c in valid], prefix="an object that looks like '", postfix="'", show_progress=False
			)
			for (sid, _), e in zip(valid, embs):
				embedding_by_id[sid] = e.tolist()
	except Exception as e:
		logger.warning(f"Could not compute fused-caption embeddings ({e}); write-back will omit embeddings")

	if dsg_path.exists():
		_write_back_to_dsg(dsg_path, data_dir / "dsg_uq.json", fused_by_id, uncertainty_by_id, embedding_by_id)
	else:
		logger.warning(f"{dsg_path} not found; skipping DSG write-back")

	# 5) stats + refined object views
	stats_out = data_dir / "uq_stats.yaml"
	with open(stats_out, "w") as f:
		yaml.safe_dump({k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in stats.items()}, f)
	logger.info(f"Saved UQ stats to {stats_out}: {stats}")

	refined_out = data_dir / "object_views_refined.json"
	with open(refined_out, "w") as f:
		json.dump({
			"tau": stats["tau"],
			"objects": [
				{
					"semantic_id": r.semantic_id,
					"u_pre": r.u_pre,
					"u_post": r.u_post,
					"refined": r.refined,
					"n_added_views": r.n_added_views,
					"fused_caption": fused_by_id.get(r.semantic_id, ""),
					"captions": r.captions,
					"stages": r.stages,
				}
				for r in results
			],
		}, f)
	logger.info(f"Saved refined object views to {refined_out}")


if __name__ == "__main__":
	main()
