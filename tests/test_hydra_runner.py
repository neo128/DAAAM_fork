import json
import logging
from pathlib import Path

from daaam.hydra.integration import HydraIntegration
from daaam.hydra.runner import HydraPipelineRunner


class DummyConfig:
	def to_yaml(self, path):
		with open(path, "w") as f:
			f.write("dummy: true\n")


class SaveAwareHydra:
	def __init__(self):
		self.saved = False

	def save_results(self):
		self.saved = True
		return True

	def get_stats(self):
		if self.saved:
			return {
				"frames_processed": 12,
				"dsg_nodes": 34,
				"dsg_edges": 56,
			}
		return {
			"frames_processed": 12,
			"dsg_nodes": 0,
			"dsg_edges": 0,
		}


def make_runner(tmp_path):
	runner = HydraPipelineRunner.__new__(HydraPipelineRunner)
	runner.output_dir = tmp_path
	runner.config = DummyConfig()
	runner.logger = logging.getLogger("test_hydra_runner")
	runner.stats = {
		"frames_processed": 12,
		"total_frames": 12,
		"hydra_frames_processed": 12,
		"dsg_nodes": 0,
		"dsg_edges": 0,
	}
	return runner


def test_save_results_writes_stats_after_hydra_save_updates_dsg_counts(tmp_path):
	runner = make_runner(tmp_path)
	runner.hydra = SaveAwareHydra()

	runner._save_results()

	stats = json.loads((tmp_path / "processing_stats.json").read_text())
	assert stats["hydra_frames_processed"] == 12
	assert stats["dsg_nodes"] == 34
	assert stats["dsg_edges"] == 56
	assert runner.hydra.saved is True


class BinaryGraph:
	def to_binary(self, include_mesh=False):
		assert include_mesh is False
		return b"serialized-dsg"


class PipelineWithGraph:
	graph = BinaryGraph()


def test_get_dsg_update_reads_binary_from_hydra_pipeline_graph():
	integration = HydraIntegration.__new__(HydraIntegration)
	integration.pipeline = PipelineWithGraph()
	integration.logger = logging.getLogger("test_hydra_integration")

	assert integration.get_dsg_update() == b"serialized-dsg"


class PipelineWithSaveGraphFallback:
	@property
	def graph(self):
		raise TypeError("SceneGraph return value is not convertible to Python")

	def save_graph(self, path, include_mesh=False):
		assert include_mesh is False
		Path(path).write_text("saved graph")


class LoadedGraph:
	def to_binary(self, include_mesh=False):
		assert include_mesh is False
		return b"serialized-from-saved-graph"


class LoadingDynamicSceneGraph:
	@staticmethod
	def load(path):
		assert Path(path).read_text() == "saved graph"
		return LoadedGraph()


def test_get_dsg_update_falls_back_to_save_graph_when_graph_property_is_unusable(tmp_path, monkeypatch):
	monkeypatch.setattr("daaam.hydra.integration.DynamicSceneGraph", LoadingDynamicSceneGraph)
	integration = HydraIntegration.__new__(HydraIntegration)
	integration.pipeline = PipelineWithSaveGraphFallback()
	integration.output_dir = tmp_path
	integration.logger = logging.getLogger("test_hydra_integration")

	assert integration.get_dsg_update() == b"serialized-from-saved-graph"
	assert (tmp_path / "dsg_bridge_snapshot.json").exists()


class RecordingSceneGraphService:
	def __init__(self):
		self.calls = []

	def update_scene_graph(self, graph_data, full_update, deleted_nodes=None):
		self.calls.append((graph_data, full_update, deleted_nodes))


class HydraWithDsgUpdate:
	def get_dsg_update(self):
		return b"hydra-dsg"


def test_sync_scene_graph_from_hydra_applies_full_update():
	runner = HydraPipelineRunner.__new__(HydraPipelineRunner)
	runner.hydra = HydraWithDsgUpdate()
	runner.logger = logging.getLogger("test_hydra_runner")
	runner.stats = {}
	scene_graph_service = RecordingSceneGraphService()
	runner.orchestrator = type(
		"DummyOrchestrator",
		(),
		{"scene_graph_service": scene_graph_service},
	)()

	assert runner._sync_scene_graph_from_hydra(full_update=True) is True
	assert scene_graph_service.calls == [(b"hydra-dsg", True, None)]
	assert runner.stats["dsg_bridge_last_update_bytes"] == len(b"hydra-dsg")
