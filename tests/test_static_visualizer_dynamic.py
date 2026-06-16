from types import SimpleNamespace
import sys
import types

import numpy as np


def _install_static_visualizer_import_stubs():
	if "dotenv" not in sys.modules:
		dotenv = types.ModuleType("dotenv")
		dotenv.load_dotenv = lambda *args, **kwargs: None
		sys.modules["dotenv"] = dotenv

	if "rerun" not in sys.modules:
		rerun = types.ModuleType("rerun")
		rerun.ViewCoordinates = SimpleNamespace(RIGHT_HAND_Z_UP=object())
		sys.modules["rerun"] = rerun

	if "spark_dsg" not in sys.modules:
		spark_dsg = types.ModuleType("spark_dsg")

		class _DsgLayers:
			OBJECTS = "OBJECTS"
			PLACES = "PLACES"
			ROOMS = "ROOMS"
			BUILDINGS = "BUILDINGS"
			AGENTS = "AGENTS"

			@staticmethod
			def name_to_layer_id(layer_name):
				return {
					_DsgLayers.OBJECTS: 2,
					_DsgLayers.PLACES: 3,
					_DsgLayers.ROOMS: 4,
					_DsgLayers.BUILDINGS: 5,
					_DsgLayers.AGENTS: 6,
				}[layer_name]

		spark_dsg.DynamicSceneGraph = object
		spark_dsg.DsgLayers = _DsgLayers
		spark_dsg.NodeSymbol = object
		spark_dsg.SceneGraphNode = object
		spark_dsg.LayerView = object
		spark_dsg.BoundingBoxType = object
		sys.modules["spark_dsg"] = spark_dsg


_install_static_visualizer_import_stubs()

from daaam.utils.static_visualizer import (
	build_cumulative_node_bins,
	build_mesh_face_chunks,
	build_sensor_time_node_bins,
	get_node_first_observed_seconds,
)
from daaam.utils import static_visualizer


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


def test_normalize_vertex_colors_preserves_8bit_colors():
	colors = np.array(
		[
			[49, 48, 54],
			[255, 128, 0],
		],
		dtype=np.uint8,
	)

	assert hasattr(static_visualizer, "_normalize_vertex_colors")
	normalized = static_visualizer._normalize_vertex_colors(colors)

	assert normalized.dtype == np.uint8
	assert normalized.tolist() == [[49, 48, 54], [255, 128, 0]]
