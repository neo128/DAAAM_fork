from daaam.scene_understanding.config import ToolConfig

from scripts.demo_query import (
	disable_clip_if_no_object_clip_features,
	resolve_start_time,
	select_available_tools,
)


class GraphWithoutRooms:
	def has_layer(self, layer):
		return False


class GraphWithRooms:
	def has_layer(self, layer):
		return True


class GraphWithMetadata:
	def __init__(self, metadata):
		self.metadata = metadata


class Metadata:
	def __init__(self, value):
		self._value = value

	def get(self):
		return self._value


def test_resolve_start_time_uses_coda_seq_id_when_supplied():
	assert resolve_start_time(0, 12.0) == 1673884185.589118


def test_resolve_start_time_uses_explicit_start_time_without_seq_id():
	assert resolve_start_time(None, 0.0) == 0.0


def test_select_available_tools_omits_region_tool_without_rooms():
	tools = select_available_tools(GraphWithoutRooms())

	assert "get_region_information" not in tools
	assert "get_matching_subjects" in tools
	assert "get_objects_in_radius" in tools
	assert "get_agent_trajectory_information" in tools


def test_select_available_tools_keeps_region_tool_with_rooms():
	tools = select_available_tools(GraphWithRooms())

	assert "get_region_information" in tools


def test_disable_clip_if_no_object_clip_features_uses_sentence_only_query():
	graph = GraphWithMetadata(Metadata({"features": {"10": {"sentence_embedding_feature": [0.1, 0.2]}}}))
	config = ToolConfig(clip_model_name="ViT-L-14", clip_backend="openclip")

	disable_clip_if_no_object_clip_features(graph, config)

	assert config.clip_model_name is None
	assert config.clip_backend is None
	assert config.clip_weight == 0.0
	assert config.sentence_weight == 1.0


def test_disable_clip_if_no_object_clip_features_keeps_clip_when_available():
	graph = GraphWithMetadata(Metadata({"features": {"10": {"clip_feature": [0.3, 0.4]}}}))
	config = ToolConfig(clip_model_name="ViT-L-14", clip_backend="openclip")

	disable_clip_if_no_object_clip_features(graph, config)

	assert config.clip_model_name == "ViT-L-14"
	assert config.clip_backend == "openclip"
