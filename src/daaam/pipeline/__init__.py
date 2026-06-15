from daaam.config import PipelineConfig

__all__ = ["PipelineOrchestrator", "PipelineConfig"]


def __getattr__(name):
	if name == "PipelineOrchestrator":
		from .orchestrator import PipelineOrchestrator

		return PipelineOrchestrator
	raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
