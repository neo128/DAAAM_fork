import numpy as np
from typing import Dict, List, Tuple, Union, Set, Optional

from daaam.assignment.workers.min_frames import MinFramesAssignmentWorker
from daaam.utils.performance import performance_measure
from daaam.utils.logging import PipelineLogger
from daaam.grounding.models import ObjectAnnotation
from daaam.tracking.models import SimplifiedTrack
from daaam.assignment.models import AssignmentTask, SelectedGroup
import cvxpy as cp

class MinFramesMaxSizeAssignmentWorker(MinFramesAssignmentWorker):
	"""DAM-specific assignment worker that minimizes frames and covers all unlabeled tracks."""
	
	def __init__(self, assignment_task_queue, selected_groups_queue, stop_event, config, name=None):
		super().__init__(assignment_task_queue, selected_groups_queue, stop_event, config, name)
	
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

		frame_height, frame_width = frame_dims

		with performance_measure(
			"[AssignmentWorker]: setup optimization problem", self.worker_logger.debug
		):
			
			greedy_selected_groups, valid_tracks, qualified_track_ids, track_observations, tracks_by_frame = self.select_prompt_images_greedy(
			frame_history,
			corrections,
			frame_dims,
			object_labels,
			prompted_track_ids,
			start_frame_count
			)
			# number of distinct frames used by the (multi-cover) greedy solution
			min_number_frames = len({g.global_frame_id for g in greedy_selected_groups})
			if not qualified_track_ids:
				self.worker_logger.warning("WARNING: No qualified tracks found. Skipping optimization.")
				return None

			# setup optimization variables
			self.worker_logger.debug("Setting up optimization variables...")
			n_frames = len(frame_history)
			n_tracks = len(qualified_track_ids)
			qualified_track_ids_list = list(
				qualified_track_ids
			)  # consistent ordering
			track_id_to_idx = {
				tid: idx for idx, tid in enumerate(qualified_track_ids_list)
			}

			frame_vars = cp.Variable(n_frames, boolean=True)
			track_frame_vars = cp.Variable((n_tracks, n_frames), boolean=True)

			track_sizes = np.zeros((n_tracks, n_frames))
			for local_frame_idx, tracks in tracks_by_frame.items():
				for track in tracks:
					if track.id in qualified_track_ids:
						track_sizes[
							track_id_to_idx[track.id], local_frame_idx
						] = self.track_size_reward(track, frame_height, frame_width)

			# UQ-DAAAM: each object gets r_j representative views (r_j <= r,
			# clamped by the number of frames where it is visible).
			required_views = np.array([
				self._required_views(tid, track_observations)
				for tid in qualified_track_ids_list
			])

			constraints = []
			# multi-view assignment: sum_i y_ij == r_j  (relaxes the original ==1)
			constraints.append(cp.sum(track_frame_vars, axis=1) == required_views)
			for track_id in qualified_track_ids:
				track_idx = track_id_to_idx[track_id]
				valid_frames = track_observations[track_id]
				for local_frame_idx in range(n_frames):
					if local_frame_idx not in valid_frames:
						constraints.append(
							track_frame_vars[track_idx, local_frame_idx] == 0
						)
			for local_frame_idx in range(n_frames):
				constraints.append(
					track_frame_vars[:, local_frame_idx] <= frame_vars[local_frame_idx]
				)

		#### Hierarchical Objective ####
		selected_groups_output = []
		try:
			with performance_measure(
				"[AssignmentWorker]: optimization problem", self.worker_logger.debug
			):
				min_frames = min_number_frames + self.config.get("min_frame_margin_slack", 1)
				# need at least max_j r_j distinct frames to give each object r_j views
				min_frames = max(min_frames, int(required_views.max()) if n_tracks else min_frames)
				min_frames = min(min_frames, n_frames)
				self.worker_logger.debug(f"Minimum frames from greedy optimization: {min_frames}")
				constraints.append(cp.sum(frame_vars) == min_frames)
				obj2 = cp.sum(cp.multiply(track_frame_vars, track_sizes))
				prob2 = cp.Problem(cp.Maximize(obj2), constraints)
				self.worker_logger.debug("Solving optimization problem (Maximize Size)...")
				try:
					prob2.solve(cp.GLPK_MI, glpk={"tm_lim": 10000})  # 10s timeout in ms
				except Exception:
					self.worker_logger.warning("GLPK_MI failed, falling back to SCIPY")
					prob2.solve(cp.SCIPY, scipy_options={"time_limit": 10.0})
				self.worker_logger.info(f"Optimization problem 2 status: {prob2.status}, Value: {prob2.value}")

			if prob2.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
				self.worker_logger.warning(f"MIP solver failed (status: {prob2.status}), using greedy solution")
				return greedy_selected_groups

			#### Extract results ####
			self.worker_logger.debug("Extracting optimization results...")
			if (
				track_frame_vars.value is not None
				and frame_vars.value is not None
			):
				frame_assignments = track_frame_vars.value > 0.5
				selected_frame_indices = np.where(frame_vars.value > 0.5)[0]
				self.worker_logger.debug(f"Selected frame indices: {selected_frame_indices}")

				# track which (frame, track) pairs are chosen (for candidate view flags)
				selected_pairs = set()
				for best_local_frame_idx in selected_frame_indices:
					assigned_track_indices = np.where(
						frame_assignments[:, best_local_frame_idx]
					)[0]
					assigned_track_ids = [
						qualified_track_ids_list[idx]
						for idx in assigned_track_indices
					]
					if assigned_track_ids:
						global_frame_id = start_frame_count + int(best_local_frame_idx)
						quality_lookup = self._frame_track_quality(
							tracks_by_frame.get(int(best_local_frame_idx), []),
							frame_height, frame_width
						)
						selected_groups_output.append(
							SelectedGroup(
								global_frame_id=global_frame_id,
								track_ids=assigned_track_ids,
								track_quality={tid: quality_lookup.get(tid, 0.0) for tid in assigned_track_ids},
							)
						)
						for tid in assigned_track_ids:
							selected_pairs.add((int(best_local_frame_idx), tid))
						self.worker_logger.debug(
							f"Added group: start_frame={start_frame_count}, "
							f"rel_local_frame_idx={best_local_frame_idx}, tracks={assigned_track_ids}"
						)

				if self.emit_candidate_views and selected_groups_output:
					self._attach_candidate_views(
						selected_groups_output, qualified_track_ids, tracks_by_frame,
						selected_pairs, frame_height, frame_width, start_frame_count
					)
			else:
				self.worker_logger.warning("Optimization variables have no value, using greedy solution")
				return greedy_selected_groups

		except Exception as e:
			self.worker_logger.error(f"ERROR during optimization/extraction: {e}")
			import traceback
			self.worker_logger.error(traceback.format_exc())
			self.worker_logger.warning("Using greedy solution as fallback")
			return greedy_selected_groups

		return selected_groups_output



	def select_prompt_images_greedy(
		self,
		frame_history: List[List[SimplifiedTrack]],
		corrections: Dict[int, ObjectAnnotation],
		frame_dims: Tuple[int, int],
		object_labels: Dict[int, int],
		prompted_track_ids: Set[int],
		start_frame_count: int
	) -> Optional[List[SelectedGroup]]:
		"""DAM-specific selection that minimizes frames and covers all unlabeled tracks without overlap constraints."""
		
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

		remaining_cover = {
			tid: self._required_views(tid, track_observations)
			for tid in qualified_track_ids
		}
		selected_pairs = set()  # (frame_idx, track_id)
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

			for tid in best_tracks_in_frame:
				remaining_cover[tid] -= 1
				selected_pairs.add((best_local_frame_idx, tid))
			self.worker_logger.debug(
				f"Covered {len(best_tracks_in_frame)} tracks at frame {best_local_frame_idx}"
			)

		if self.emit_candidate_views and selected_groups:
			self._attach_candidate_views(
				selected_groups, qualified_track_ids, tracks_by_frame,
				selected_pairs, frame_height, frame_width, start_frame_count
			)

		self.worker_logger.info(f"DAM assignment complete. Selected {len(selected_groups)} groups.")
		return selected_groups, valid_tracks, qualified_track_ids, track_observations, tracks_by_frame


	def track_size_reward(self, track: SimplifiedTrack, frame_height: int, frame_width: int) -> float:
		"""Reward for track selection (DAAAM view-quality heuristic q_ij).

		Rewards tracks that are centered and appropriately sized. Delegates to the
		shared ``_view_quality`` implementation in the base worker.
		"""
		return self._view_quality(track, frame_height, frame_width)