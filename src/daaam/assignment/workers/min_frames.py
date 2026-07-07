import numpy as np
from typing import Dict, List, Tuple, Union, Set, Optional

from daaam.assignment.interfaces import AssignmentWorkerInterface
from daaam.utils.performance import performance_measure
from daaam.utils.logging import PipelineLogger
from daaam.grounding.models import ObjectAnnotation
from daaam.tracking.models import SimplifiedTrack
from daaam.assignment.models import AssignmentTask, SelectedGroup


class MinFramesAssignmentWorker(AssignmentWorkerInterface):
	"""DAM-specific assignment worker that minimizes frames and covers all unlabeled tracks."""
	
	def __init__(self, assignment_task_queue, selected_groups_queue, stop_event, config, name=None):
		super().__init__(assignment_task_queue, selected_groups_queue, stop_event, config, name)
		self.min_obs_per_track = config.get("min_obs_per_track", 6)
		self.N_masks_per_batch = config.get("N_masks_per_batch", 64)
		# UQ-DAAAM: number of representative views per object (r). r=1 preserves
		# the original single-view DAAAM behavior; r>1 enables cross-view UQ.
		self.views_per_object = max(1, int(config.get("views_per_object", 1)))
		self.min_views_per_object = max(1, int(config.get("min_views_per_object", 1)))
		self.emit_candidate_views = bool(config.get("emit_candidate_views", self.views_per_object > 1))
		self.worker_logger.info(
			f"Initialized with min_obs_per_track: {self.min_obs_per_track}, "
			f"N_masks_per_batch: {self.N_masks_per_batch}, "
			f"views_per_object: {self.views_per_object}"
		)

	def _required_views(self, track_id: int, track_observations: Dict[int, Set[int]]) -> int:
		"""Number of representative views to select for a track (clamped by feasibility)."""
		n_visible = len(track_observations.get(track_id, ()))
		return max(1, min(self.views_per_object, n_visible))
	
	def process_assignment_task(self, assignment_task: AssignmentTask) -> Optional[List[SelectedGroup]]:
		"""Process assignment task and return selected groups."""
		frame_history = assignment_task.track_history
		corrections = assignment_task.corrections
		frame_dims = assignment_task.frame_dims
		object_labels = assignment_task.object_labels
		prompted_track_ids = set(assignment_task.prompted_track_ids)
		start_frame_count = assignment_task.start_frame_count
		
		self.worker_logger.info(f"Data unpacked: History length={len(frame_history)}, StartFrame={start_frame_count}")
		
		if not frame_history:
			self.worker_logger.warning("Received empty frame history.")
			return None
		
		return self.select_prompt_images(
			frame_history,
			corrections,
			frame_dims,
			object_labels,
			prompted_track_ids,
			start_frame_count
		)
	
	def select_prompt_images(
		self,
		frame_history: List[List[SimplifiedTrack]],
		corrections: Dict[int, ObjectAnnotation],
		frame_dims: Tuple[int, int],
		object_labels: Dict[int, int],
		prompted_track_ids: Set[int],
		start_frame_count: int
	) -> Optional[List[SelectedGroup]]:
		"""DAM-specific selection that minimizes frames and covers all unlabeled tracks without overlap constraints."""
		
		with performance_measure(
			"[DAMAssignmentWorker]: setup optimization problem", self.worker_logger.debug
		):
			self.worker_logger.debug("Starting DAM optimization setup...")
			
			if not frame_dims:
				self.worker_logger.error("Frame dimensions missing!")
				return None
			frame_height, frame_width = frame_dims

			# Build track observations and filter qualified tracks
			tracks_by_frame = {}
			track_observations = {}
			valid_tracks = []
			for frame_idx, record in enumerate(frame_history):
				valid_tracks_frame = []
				for track in record:
					if isinstance(track, SimplifiedTrack):
						valid_tracks_frame.append(track)
						track_id = track.id
						if track_id not in track_observations:
							track_observations[track_id] = set()
						track_observations[track_id].add(frame_idx)
				if valid_tracks_frame:
					tracks_by_frame[frame_idx] = valid_tracks_frame
					valid_tracks.extend(valid_tracks_frame)

			# filter qualified tracks, only tracks that haven't been previously labeled
			def is_track_qualified(track):
				tid = track.id
				semantic_id = object_labels.get(tid, -1)

				# if correction for this semantic_id, check if "unknown"
				if semantic_id in corrections:
					correction = corrections[semantic_id]
					# allow re-prompting if correction label "unknown"
					is_unknown = correction.semantic_label.lower() == "unknown"
					
					if not is_unknown:
						return False  # skip tracks with non-unknown corrections
					
				if not track.depth_valid:
					return False
				# other conditions
				return (len(track_observations[tid]) >= self.min_obs_per_track 
						and tid not in prompted_track_ids)

			qualified_track_ids = {
				track.id for track in valid_tracks if is_track_qualified(track)
			}

			self.worker_logger.info(f"Qualified tracks count: {len(qualified_track_ids)}")

			if not qualified_track_ids:
				self.worker_logger.warning("No qualified tracks found. Skipping optimization.")
				return None

			# DAM assignment logic: minimize frames while covering all tracks
			# (each track covered r_j times for UQ-DAAAM cross-view captioning).
			self.worker_logger.debug("Using DAM assignment logic (greedy frame selection)...")

			# per-track remaining representative views to collect
			remaining_cover = {
				tid: self._required_views(tid, track_observations)
				for tid in qualified_track_ids
			}
			# (frame_idx, track_id) pairs already selected, to avoid duplicates
			selected_pairs: Set[Tuple[int, int]] = set()
			selected_quality: Dict[Tuple[int, int], float] = {}
			selected_groups = []

			while any(v > 0 for v in remaining_cover.values()):
				# frame that covers the most tracks still needing coverage
				best_local_frame_idx = None
				best_tracks_in_frame = []
				best_coverage = 0

				for frame_idx, frame_tracks in tracks_by_frame.items():
					tracks_in_frame = [
						t.id for t in frame_tracks
						if remaining_cover.get(t.id, 0) > 0
						and (frame_idx, t.id) not in selected_pairs
					]

					if len(tracks_in_frame) > best_coverage:
						best_coverage = len(tracks_in_frame)
						best_local_frame_idx = frame_idx
						best_tracks_in_frame = tracks_in_frame

				if best_local_frame_idx is None or not best_tracks_in_frame:
					self.worker_logger.debug("No more frames can cover remaining tracks.")
					break

				# record view-quality for the selected (frame, track) pairs
				quality_lookup = self._frame_track_quality(
					tracks_by_frame[best_local_frame_idx], frame_height, frame_width
				)

				# split tracks into batches of N_masks_per_batch (safeguard)
				for i in range(0, len(best_tracks_in_frame), self.N_masks_per_batch):
					batch_tracks = best_tracks_in_frame[i:i + self.N_masks_per_batch]
					global_frame_id = start_frame_count + int(best_local_frame_idx)
					selected_groups.append(SelectedGroup(
						global_frame_id=global_frame_id,
						track_ids=batch_tracks,
						track_quality={tid: quality_lookup.get(tid, 0.0) for tid in batch_tracks},
					))
					self.worker_logger.debug(f"Added batch: frame_idx={best_local_frame_idx}, tracks={len(batch_tracks)}")

				# mark covered
				for tid in best_tracks_in_frame:
					remaining_cover[tid] -= 1
					selected_pairs.add((best_local_frame_idx, tid))
					selected_quality[(best_local_frame_idx, tid)] = quality_lookup.get(tid, 0.0)
				self.worker_logger.debug(
					f"Covered {len(best_tracks_in_frame)} tracks at frame {best_local_frame_idx}"
				)

			if self.emit_candidate_views and selected_groups:
				self._attach_candidate_views(
					selected_groups, qualified_track_ids, tracks_by_frame,
					selected_pairs, frame_height, frame_width, start_frame_count
				)

		self.worker_logger.info(f"DAM assignment complete. Selected {len(selected_groups)} groups.")
		return selected_groups

	def _view_quality(self, track: SimplifiedTrack, frame_height: int, frame_width: int) -> float:
		"""DAAAM view-quality heuristic q_ij: rewards centered, appropriately-sized objects."""
		min_mask_region_area = self.config.get("min_mask_region_area", 300)
		position_score_weight = self.config.get("position_score_weight", 0.5)
		size_score_weight = self.config.get("size_score_weight", 0.5)

		x1, y1, x2, y2 = track.bbox
		cx = 0.5 * (x1 + x2)
		cy = 0.5 * (y1 + y2)

		px = cx / frame_width
		py = cy / frame_height

		position_entropy = -px * np.log(px + 1e-8) - (1 - px) * np.log(1 - px + 1e-8)
		position_entropy += -py * np.log(py + 1e-8) - (1 - py) * np.log(1 - py + 1e-8)
		position_score = position_entropy / np.log(4)

		size_score = np.tanh((track.region_area) / (min_mask_region_area * 10.0))
		return float(position_score_weight * position_score + size_score_weight * size_score)

	def _frame_track_quality(self, frame_tracks, frame_height, frame_width) -> Dict[int, float]:
		"""Compute q_ij for every track in a single frame."""
		return {
			t.id: self._view_quality(t, frame_height, frame_width)
			for t in frame_tracks
			if isinstance(t, SimplifiedTrack)
		}

	def _attach_candidate_views(
		self,
		selected_groups: List[SelectedGroup],
		qualified_track_ids: Set[int],
		tracks_by_frame: Dict[int, List[SimplifiedTrack]],
		selected_pairs: Set[Tuple[int, int]],
		frame_height: int,
		frame_width: int,
		start_frame_count: int,
	) -> None:
		"""Populate feasible candidate views (all visible frames) per qualified track.

		Attaches the candidate list to the first group that contains each track so
		the online store / offline refiner can rank refinement views by q_ij.
		"""
		from daaam.assignment.models import ViewCandidate

		candidates: Dict[int, List[ViewCandidate]] = {tid: [] for tid in qualified_track_ids}
		for frame_idx, frame_tracks in tracks_by_frame.items():
			for t in frame_tracks:
				if not isinstance(t, SimplifiedTrack) or t.id not in qualified_track_ids:
					continue
				bbox = t.bbox.tolist() if isinstance(t.bbox, np.ndarray) else list(t.bbox)
				candidates[t.id].append(ViewCandidate(
					global_frame_id=start_frame_count + int(frame_idx),
					quality=self._view_quality(t, frame_height, frame_width),
					bbox=[float(v) for v in bbox],
					selected=(frame_idx, t.id) in selected_pairs,
				))

		# attach each track's candidate list to the first group containing it
		attached: Set[int] = set()
		for group in selected_groups:
			group_cands: Dict[int, List[ViewCandidate]] = {}
			for tid in group.track_ids:
				if tid not in attached and candidates.get(tid):
					group_cands[tid] = candidates[tid]
					attached.add(tid)
			if group_cands:
				group.track_candidate_views = group_cands
