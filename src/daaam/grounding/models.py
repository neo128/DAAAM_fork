from typing import List, Dict
from pydantic import BaseModel, Field, field_validator
from dataclasses import dataclass
import numpy as np
from typing import Annotated, Optional
import time


class Annotation(BaseModel):
	"""Base class for annotations."""
	timestamp: float = Field(
		default_factory=time.time,
		description="Timestamp of the image in seconds.",
	)
	semantic_label: str = Field(..., description="Semantic label of the annotation.")
	confidence: Optional[float] = Field(default=0.0, description="Confidence of the label.", ge=0.0, le=10.0)
	embedding: Optional[List[float]] = Field(default=None, description="Embedding vector of the annotation.")

class ObjectAnnotation(Annotation):
	semantic_id: int = Field(
		..., description="Semantic ID of the object displayed in the image."
	)
	# Temporal observation history fields
	frame_ids: Optional[List[int]] = Field(
		default=None, description="List of frame IDs where this object was observed."
	)
	timestamps: Optional[List[float]] = Field(
		default=None, description="List of timestamps when this object was observed."
	)
	observation_count: Optional[int] = Field(
		default=None, description="Total number of observations of this object."
	)
	first_observed: Optional[float] = Field(
		default=None, description="Timestamp of first observation."
	)
	last_observed: Optional[float] = Field(
		default=None, description="Timestamp of last observation."
	)
	selectframe_clip_feature: Optional[List[float]] = Field(
		default=None, description="CLIP feature vector for the object patch."
	)

	# --- UQ-DAAAM multi-view semantic memory ---
	view_captions: Optional[List[str]] = Field(
		default=None, description="Per-view VLM captions for this object (multi-view)."
	)
	view_embeddings: Optional[List[List[float]]] = Field(
		default=None, description="Per-view L2-normalized caption sentence embeddings."
	)
	view_incoherence: Optional[List[float]] = Field(
		default=None, description="Per-view incoherence weight gamma = exp(alpha*(1-p))."
	)
	view_logprobs: Optional[List[Optional[float]]] = Field(
		default=None, description="Per-view mean per-token log-probability from the VLM."
	)
	view_frame_ids: Optional[List[int]] = Field(
		default=None, description="Global frame IDs of the selected representative views."
	)
	view_quality: Optional[List[float]] = Field(
		default=None, description="Per-view DAAAM view-quality heuristic score q_ij."
	)
	view_stages: Optional[List[str]] = Field(
		default=None, description="Acquisition stage per view: 'initial' or 'refinement'."
	)
	uncertainty: Optional[float] = Field(
		default=None, description="Object-level semantic uncertainty u = log det S."
	)
	refined: bool = Field(
		default=False, description="Whether this object underwent active view refinement."
	)
	fused_caption: Optional[str] = Field(
		default=None, description="Consolidated multi-view description after LLM fusion."
	)
	
class ImageAnnotation(Annotation):
	"""Classification for an entire image."""
	transform: Optional[List[float]] = Field(
		default=None,
		description="Transformation vector for the image (x, y, z, qx, qy, qz, qw).",
	)