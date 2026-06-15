"""Interactive Scene Graph Q&A demo.

Loads a DSG, sets up the SceneUnderstandingAgent, and runs a REPL
for free-form questions against the scene graph.
"""
import click
import spark_dsg as sdsg
from pathlib import Path
from typing import Optional
import yaml

from daaam.utils.evaluation import preprocess_scene_graph, START_TIMES

from daaam.scene_understanding.services import SceneUnderstandingAgent
from daaam.scene_understanding.config import SceneUnderstandingConfig, ToolConfig
from daaam.scene_understanding.models import TextResponse
from daaam.utils.logging import ConsoleLogger


def _tool_config_from_output_dir(
	dsg_path: str,
	clip_model_name: str = None,
	clip_backend: str = None,
	sentence_embedding_model_name: str = None,
) -> ToolConfig:
	"""Infer scene-query embedding settings from the pipeline output directory."""
	config = ToolConfig()
	pipeline_config_path = Path(dsg_path).parent / "pipeline_config.yaml"

	if pipeline_config_path.exists():
		with open(pipeline_config_path, "r") as f:
			pipeline_config = yaml.safe_load(f) or {}

		workers_config = pipeline_config.get("workers", {})
		grounding = pipeline_config.get("grounding", {})
		dam_config = (
			workers_config.get("dam_grounding_config")
			or grounding.get("dam_grounding_config")
			or {}
		)

		inferred_clip_model = dam_config.get("selectframe_clip_model_name")
		inferred_clip_backend = dam_config.get("selectframe_clip_backend")
		inferred_sentence_model = dam_config.get("sentence_embedding_model_name")

		if inferred_clip_model:
			config.clip_model_name = inferred_clip_model
		if inferred_clip_backend:
			config.clip_backend = inferred_clip_backend
		if inferred_sentence_model:
			config.sentence_embedding_model_name = inferred_sentence_model

	if clip_model_name:
		config.clip_model_name = clip_model_name
	if clip_backend:
		config.clip_backend = clip_backend
	if sentence_embedding_model_name:
		config.sentence_embedding_model_name = sentence_embedding_model_name

	return config


def resolve_start_time(seq_id: Optional[int], start_time: float) -> float:
	"""Resolve CODA seq_id start time, or use an explicit relative start time."""
	if seq_id is None:
		return float(start_time)
	if seq_id not in START_TIMES:
		raise click.ClickException(
			f"Unknown seq_id {seq_id}. Valid: {sorted(START_TIMES.keys())}"
		)
	return START_TIMES[seq_id]


def select_available_tools(scene_graph: sdsg.DynamicSceneGraph) -> list[str]:
	"""Select tools supported by the loaded scene graph."""
	tools = [
		"get_matching_subjects",
		"get_objects_in_radius",
		"get_agent_trajectory_information",
	]
	try:
		if scene_graph.has_layer(sdsg.DsgLayers.ROOMS):
			tools.append("get_region_information")
	except Exception:
		pass
	return tools


def _scene_graph_feature_metadata(scene_graph: sdsg.DynamicSceneGraph) -> dict:
	metadata = getattr(scene_graph, "metadata", None)
	if metadata is None:
		return {}
	return dict(metadata.get() or {}).get("features", {}) or {}


def _has_object_clip_features(scene_graph: sdsg.DynamicSceneGraph) -> bool:
	for feature_entry in _scene_graph_feature_metadata(scene_graph).values():
		if not isinstance(feature_entry, dict):
			continue
		if feature_entry.get("clip_feature") or feature_entry.get("selectframe_clip_feature"):
			return True
	return False


def disable_clip_if_no_object_clip_features(
	scene_graph: sdsg.DynamicSceneGraph,
	tool_config: ToolConfig,
) -> None:
	"""Avoid query/object embedding dimension mismatch for sentence-only DSGs."""
	if _has_object_clip_features(scene_graph):
		return
	tool_config.clip_model_name = None
	tool_config.clip_backend = None
	tool_config.clip_weight = 0.0
	tool_config.sentence_weight = 1.0


@click.command()
@click.option("--dsg-path", type=click.Path(exists=True), required=True)
@click.option("--seq-id", type=int, default=None, help="CODA sequence ID (for START_TIMES lookup)")
@click.option("--start-time", type=float, default=0.0, help="Relative start time for non-CODA DSGs.")
@click.option("--model-name", type=str, default="gpt-5-mini", envvar="DAAAM_MODEL_NAME")
@click.option(
	"--openai-api-key",
	type=str,
	default=None,
	envvar=["OPENAI_API_KEY", "DAAAM_API_KEY"],
	help="OpenAI-compatible API key. Defaults to OPENAI_API_KEY or DAAAM_API_KEY.",
)
@click.option(
	"--base-url",
	type=str,
	default=None,
	envvar=["OPENAI_BASE_URL", "DAAAM_BASE_URL"],
	help="OpenAI-compatible base URL. Defaults to OPENAI_BASE_URL or DAAAM_BASE_URL.",
)
@click.option(
	"--clip-model-name",
	type=str,
	default=None,
	envvar="DAAAM_QUERY_CLIP_MODEL_NAME",
	help="CLIP text model used for query embeddings. Defaults to pipeline_config.yaml if present.",
)
@click.option(
	"--clip-backend",
	type=click.Choice(["openclip", "pe"], case_sensitive=False),
	default=None,
	envvar="DAAAM_QUERY_CLIP_BACKEND",
	help="CLIP backend used for query embeddings. Defaults to pipeline_config.yaml if present.",
)
@click.option(
	"--sentence-embedding-model-name",
	type=str,
	default=None,
	envvar="DAAAM_QUERY_SENTENCE_EMBEDDING_MODEL_NAME",
	help="SentenceTransformer model used for query embeddings.",
)
def main(
	dsg_path: str,
	seq_id: Optional[int],
	start_time: float,
	model_name: str,
	openai_api_key: str,
	base_url: str,
	clip_model_name: str,
	clip_backend: str,
	sentence_embedding_model_name: str,
):
	if not model_name.startswith("claude") and not openai_api_key:
		raise click.ClickException(
			"OpenAI-compatible API key is required. Pass --openai-api-key or set OPENAI_API_KEY/DAAAM_API_KEY."
		)

	sg = sdsg.DynamicSceneGraph.load(dsg_path)
	start_time_value = resolve_start_time(seq_id, start_time)
	if seq_id is not None:
		bg_yaml = Path(dsg_path).parent / "background_objects.yaml"
		sg = preprocess_scene_graph(
			sg,
			start_time_value,
			bg_yaml if bg_yaml.exists() else None,
		)
	tool_config = _tool_config_from_output_dir(
		dsg_path,
		clip_model_name=clip_model_name,
		clip_backend=clip_backend,
		sentence_embedding_model_name=sentence_embedding_model_name,
	)
	disable_clip_if_no_object_clip_features(sg, tool_config)

	config = SceneUnderstandingConfig(
		model_name=model_name,
		api_key=openai_api_key,
		base_url=base_url,
		tool_config=tool_config,
		available_tools=select_available_tools(sg),
	)
	agent = SceneUnderstandingAgent(config, ConsoleLogger())
	agent.update_scene_graph(sg)

	n_nodes = sum(1 for _ in sg.nodes)
	print(f"Scene graph loaded ({n_nodes} nodes). Model: {model_name}")
	print("Type your question (empty line or Ctrl+C to quit).\n")

	while True:
		try:
			question = input("> ").strip()
		except (EOFError, KeyboardInterrupt):
			print()
			break
		if not question:
			break

		answer, _, _ = agent.answer_query(TextResponse, question)
		print(f"\nAnswer:    {answer.answer}")
		print(f"Reasoning: {answer.reasoning}\n")


if __name__ == "__main__":
	main()
