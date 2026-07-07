"""Data models for the assignment service."""
from dataclasses import dataclass, field
from typing import List, Dict, Any, Union, Optional
import numpy as np

from daaam.tracking.models import SimplifiedTrack
from daaam.grounding.models import ObjectAnnotation

@dataclass 
class AssignmentTask:
	"""Task data sent to assignment workers."""
	track_history: List[List[SimplifiedTrack]]
	frame_dims: tuple
	object_labels: Dict[int, int]
	corrections: Dict[int, ObjectAnnotation]
	prompted_track_ids: List[int]
	start_frame_count: int
	frame_id_mapping: Dict[int, int] = None  # local_idx -> global_frame_id


@dataclass
class ViewCandidate:
	"""A feasible (frame, track) view candidate for UQ-DAAAM active refinement.

	Represents a frame where the track is visible in the rolling window, along
	with its DAAAM view-quality heuristic score q_ij and bounding box. Used to
	rank additional refinement views without re-solving the assignment BLP.
	"""
	global_frame_id: int
	quality: float  # q_ij view-quality heuristic in [0, 1]
	bbox: List[float] = field(default_factory=list)  # [x1, y1, x2, y2]
	selected: bool = False  # whether this view was chosen as a representative view


@dataclass
class SelectedGroup:
	"""
	Group of tracks selected for grounding.

	Attributes:
		global_frame_id: int	# Global frame ID (absolute, not relative)
		track_ids: List[int]	# IDs of the tracks in this group
		track_quality: Dict[int, float]  # per-track q_ij for this (frame, track) pair
		track_candidate_views: Dict[int, List[ViewCandidate]]
			# per-track feasible candidate views over the rolling window (for UQ
			# active refinement). Only populated for the tracks in this group.
	"""
	global_frame_id: int
	track_ids: List[int]
	track_quality: Optional[Dict[int, float]] = None
	track_candidate_views: Optional[Dict[int, List[ViewCandidate]]] = None