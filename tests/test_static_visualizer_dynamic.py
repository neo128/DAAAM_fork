from types import SimpleNamespace

import numpy as np

from daaam.utils.static_visualizer import (
	build_cumulative_node_bins,
	build_mesh_face_chunks,
	build_sensor_time_node_bins,
	get_node_first_observed_seconds,
)


class _Metadata:
	def __init__(self, data):
		self._data = data

	def get(self):
		return self._data


def _node(node_id, *, ns=None, temporal_first=None):
	metadata = {}
	if temporal_first is not None:
		metadata["temporal_history"] = {"first_observed": temporal_first}
	attrs = SimpleNamespace(metadata=_Metadata(metadata))
	if ns is not None:
		attrs.first_observed_ns = ns
	return SimpleNamespace(id=node_id, attributes=attrs)


def test_get_node_first_observed_seconds_prefers_ns_list():
	node = _node("O(1)", ns=[1_500_000_000], temporal_first=99.0)

	assert get_node_first_observed_seconds(node) == 1.5


def test_get_node_first_observed_seconds_falls_back_to_temporal_history():
	node = _node("O(2)", temporal_first=12.25)

	assert get_node_first_observed_seconds(node) == 12.25


def test_build_cumulative_node_bins_orders_by_first_observed_time():
	nodes = [
		_node("late", ns=[30_000_000_000]),
		_node("early", ns=[10_000_000_000]),
		_node("middle", ns=[20_000_000_000]),
	]

	bins = build_cumulative_node_bins(nodes, num_bins=2)

	assert [[node.id for node in bucket] for bucket in bins] == [
		["early", "middle"],
		["early", "middle", "late"],
	]


def test_build_cumulative_node_bins_keeps_unknown_time_at_end():
	nodes = [
		_node("unknown"),
		_node("known", ns=[10_000_000_000]),
	]

	bins = build_cumulative_node_bins(nodes, num_bins=2)

	assert [[node.id for node in bucket] for bucket in bins] == [
		["known"],
		["known", "unknown"],
	]


def test_build_sensor_time_node_bins_uses_relative_sensor_time_thresholds():
	nodes = [
		_node("late", ns=[30_000_000_000]),
		_node("early", ns=[10_000_000_000]),
		_node("middle", ns=[20_000_000_000]),
	]

	bins = build_sensor_time_node_bins(nodes, num_bins=3)

	assert [(round(t, 3), [node.id for node in bucket]) for t, bucket in bins] == [
		(0.0, ["early"]),
		(10.0, ["early", "middle"]),
		(20.0, ["early", "middle", "late"]),
	]


def test_build_sensor_time_node_bins_excludes_unknown_time_nodes():
	nodes = [
		_node("known", ns=[10_000_000_000]),
		_node("unknown"),
	]

	bins = build_sensor_time_node_bins(nodes, num_bins=3)

	assert [(round(t, 3), [node.id for node in bucket]) for t, bucket in bins] == [
		(0.0, ["known"]),
	]


def test_build_mesh_face_chunks_groups_faces_by_latest_vertex_time():
	vertices = np.array(
		[
			[0.0, 1.0, 0.0, 1.0],
			[0.0, 0.0, 1.0, 1.0],
			[0.0, 0.0, 0.0, 0.0],
		],
		dtype=np.float32,
	)
	colors = np.array(
		[
			[255, 0, 0],
			[0, 255, 0],
			[0, 0, 255],
			[255, 255, 0],
		],
		dtype=np.uint8,
	)
	faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.uint32)
	vertex_times = np.array([0.0, 0.0, 1.0, 2.0])

	chunks = build_mesh_face_chunks(vertices, colors, faces, vertex_times, num_bins=3)

	assert [(round(t, 3), positions.shape[0], triangles.tolist()) for t, positions, _, triangles in chunks] == [
		(1.0, 3, [[0, 1, 2]]),
		(2.0, 3, [[0, 1, 2]]),
	]


def test_build_mesh_face_chunks_can_use_external_time_origin():
	vertices = np.array(
		[
			[0.0, 1.0, 0.0],
			[0.0, 0.0, 1.0],
			[0.0, 0.0, 0.0],
		],
		dtype=np.float32,
	)
	faces = np.array([[0], [1], [2]], dtype=np.uint32)
	vertex_times = np.array([10.0, 11.0, 12.0])

	chunks = build_mesh_face_chunks(
		vertices,
		None,
		faces,
		vertex_times,
		num_bins=1,
		time_origin=9.5,
	)

	assert [(round(t, 3), triangles.tolist()) for t, _, _, triangles in chunks] == [
		(2.5, [[0, 1, 2]]),
	]
