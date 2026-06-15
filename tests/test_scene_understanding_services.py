from daaam.scene_understanding.config import SceneUnderstandingConfig, ToolConfig
from daaam.scene_understanding.services import SceneUnderstandingAgent


class DummyToolRegistry:
	def __init__(self):
		self.handlers = None

	def set_embedding_handlers(self, clip_handler, sentence_handler):
		self.handlers = (clip_handler, sentence_handler)


class RecordingCLIPHandler:
	calls = []

	def __init__(self, **kwargs):
		self.kwargs = kwargs
		self.__class__.calls.append(kwargs)


class RecordingSentenceEmbeddingHandler:
	calls = []

	def __init__(self, **kwargs):
		self.kwargs = kwargs
		self.__class__.calls.append(kwargs)


def test_agent_uses_cpu_for_shared_clip_handler_when_cuda_is_unavailable(monkeypatch):
	import torch
	import daaam.scene_understanding.services as services
	import daaam.utils.embedding as embedding

	RecordingCLIPHandler.calls = []
	RecordingSentenceEmbeddingHandler.calls = []
	registry = DummyToolRegistry()

	monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
	monkeypatch.setattr(services, "create_client", lambda *args, **kwargs: object())
	monkeypatch.setattr(services, "create_default_tool_registry", lambda *args, **kwargs: registry)
	monkeypatch.setattr(embedding, "CLIPHandler", RecordingCLIPHandler)
	monkeypatch.setattr(embedding, "SentenceEmbeddingHandler", RecordingSentenceEmbeddingHandler)

	config = SceneUnderstandingConfig(
		api_key="test-key",
		tool_config=ToolConfig(
			clip_model_name="PE-Core-L14-336",
			clip_backend="pe",
		),
		available_tools=[],
	)

	agent = SceneUnderstandingAgent(config)

	assert RecordingCLIPHandler.calls[0].get("device") == "cpu"
	assert RecordingSentenceEmbeddingHandler.calls[0]["device"] == "cpu"
	assert registry.handlers == (agent.clip_handler, agent.sentence_handler)
