"""Prepare a ZED pipeline DSG for object-level semantic queries."""
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import click
import numpy as np
import spark_dsg as sdsg
import torch
import yaml

from daaam.utils.embedding import SentenceEmbeddingHandler


UNKNOWN_LABELS = {"", "unknown", "none", "null"}


def _load_yaml(path: Path) -> Dict[str, Any]:
	with open(path, "r") as f:
		return yaml.safe_load(f) or {}


def _resolve_path(base_dir: Path, value: Optional[str], default_name: str) -> Path:
	if value is None:
		return base_dir / default_name
	path = Path(value)
	if path.is_absolute():
		return path
	return base_dir / path


def _as_list(value: Any) -> Any:
	if isinstance(value, np.ndarray):
		return value.tolist()
	return value


def _has_values(value: Any) -> bool:
	return value is not None and (not hasattr(value, "__len__") or len(value) > 0)


def _is_known_label(name: str) -> bool:
	return name.strip().lower() not in UNKNOWN_LABELS


def choose_latest_corrections_file(run_dir: Path) -> Path:
	"""Choose the newest corrections.yaml produced under a pipeline run directory."""
	run_dir = Path(run_dir)
	candidates = list(run_dir.glob("out_*/corrections.yaml"))
	direct = run_dir / "corrections.yaml"
	if direct.exists():
		candidates.append(direct)

	if not candidates:
		raise FileNotFoundError(f"No corrections.yaml found under {run_dir}")

	def sort_key(path: Path):
		if path.parent.name.startswith("out_"):
			return (1, path.parent.name)
		return (0, str(path))

	return sorted(candidates, key=sort_key)[-1]


def build_description_map(corrections: Mapping[str, Any]) -> Dict[int, Dict[str, Any]]:
	"""Build semantic-label metadata from grounding corrections."""
	descriptions: Dict[int, Dict[str, Any]] = {}

	for entry in corrections.get("label_names", []):
		label = entry.get("label")
		name = str(entry.get("name", "")).strip()
		if label is None or not _is_known_label(name):
			continue

		sem_id = int(label)
		description = {"description": name}

		if entry.get("temporal_history"):
			description["temporal_history"] = dict(entry["temporal_history"])

		clip_feature = entry.get("clip_feature")
		if not _has_values(clip_feature):
			clip_feature = entry.get("selectframe_clip_feature")
		if _has_values(clip_feature):
			description["clip_feature"] = _as_list(clip_feature)

		descriptions[sem_id] = description

	if not descriptions:
		raise ValueError("No non-unknown labels found in corrections.yaml")

	return descriptions


def compute_sentence_embeddings(
	descriptions: Mapping[int, Mapping[str, Any]],
	model_name: str,
) -> Dict[int, Any]:
	"""Compute normalized sentence embeddings for semantic descriptions."""
	handler = SentenceEmbeddingHandler(
		model_name=model_name,
		device="cuda" if torch.cuda.is_available() else "cpu",
	)
	sem_ids = list(descriptions.keys())
	texts = [str(descriptions[sem_id]["description"]) for sem_id in sem_ids]
	embeddings = handler.extract_text_embeddings(texts, show_progress=False)
	return {
		sem_id: _as_list(embedding)
		for sem_id, embedding in zip(sem_ids, embeddings)
	}


def make_feature_metadata(
	descriptions: Mapping[int, Mapping[str, Any]],
	sentence_embeddings: Mapping[int, Any],
) -> Dict[str, Dict[str, Any]]:
	"""Build scene_graph.metadata['features'] entries for query tools."""
	features: Dict[str, Dict[str, Any]] = {}
	for sem_id, description in descriptions.items():
		feature_entry: Dict[str, Any] = {
			"sentence_embedding_feature": _as_list(sentence_embeddings[sem_id]),
		}
		if _has_values(description.get("clip_feature")):
			feature_entry["clip_feature"] = _as_list(description["clip_feature"])
		features[str(sem_id)] = feature_entry
	return features


def _default_temporal_history() -> Dict[str, Any]:
	return {
		"frame_ids": [],
		"timestamps": [],
		"observation_count": 0,
		"first_observed": 0.0,
		"last_observed": 0.0,
	}


def attach_query_metadata(
	scene_graph: sdsg.DynamicSceneGraph,
	descriptions: Mapping[int, Mapping[str, Any]],
	features: Mapping[str, Mapping[str, Any]],
) -> int:
	"""Attach descriptions, temporal histories, and feature metadata to object nodes."""
	updated = 0
	object_layer = scene_graph.get_layer(sdsg.DsgLayers.OBJECTS)

	for node in object_layer.nodes:
		sem_id = int(node.attributes.semantic_label)
		if sem_id not in descriptions:
			continue

		description = descriptions[sem_id]
		feature_entry = features[str(sem_id)]
		metadata = dict(node.attributes.metadata.get() or {})
		metadata["description"] = description["description"]
		metadata["temporal_history"] = dict(
			description.get("temporal_history") or _default_temporal_history()
		)
		metadata["sentence_embedding_feature"] = feature_entry["sentence_embedding_feature"]
		if _has_values(feature_entry.get("clip_feature")):
			metadata["selectframe_clip_feature"] = feature_entry["clip_feature"]
		node.attributes.metadata.set(metadata)
		updated += 1

	scene_metadata = dict(scene_graph.metadata.get() or {})
	scene_features = dict(scene_metadata.get("features", {}))
	scene_features.update({str(k): dict(v) for k, v in features.items()})
	scene_metadata["features"] = scene_features
	scene_graph.metadata.set(scene_metadata)
	return updated


def write_query_dsg(
	run_dir: Path,
	dsg_file: Optional[str],
	corrections_file: Optional[str],
	output_file: Optional[str],
	sentence_model_name: str,
) -> Path:
	"""Create a query-ready DSG and return the output path."""
	run_dir = Path(run_dir)
	dsg_path = _resolve_path(run_dir, dsg_file, "dsg.json")
	corrections_path = (
		_resolve_path(run_dir, corrections_file, "")
		if corrections_file is not None
		else choose_latest_corrections_file(run_dir)
	)
	output_path = _resolve_path(run_dir, output_file, "zed_query_dsg.json")

	corrections = _load_yaml(corrections_path)
	descriptions = build_description_map(corrections)
	sentence_embeddings = compute_sentence_embeddings(descriptions, sentence_model_name)
	features = make_feature_metadata(descriptions, sentence_embeddings)

	scene_graph = sdsg.DynamicSceneGraph.load(str(dsg_path))
	updated = attach_query_metadata(scene_graph, descriptions, features)
	if updated == 0:
		raise ValueError("No object nodes matched non-unknown semantic labels from corrections.yaml")

	scene_graph.save(str(output_path))
	return output_path


@click.command()
@click.option("--run-dir", type=click.Path(exists=True, file_okay=False), required=True)
@click.option("--dsg-file", type=str, default=None, help="DSG file path, absolute or relative to --run-dir.")
@click.option(
	"--corrections-file",
	type=str,
	default=None,
	help="corrections.yaml path. Defaults to newest --run-dir/out_*/corrections.yaml.",
)
@click.option("--output-file", type=str, default=None, help="Output DSG path, absolute or relative to --run-dir.")
@click.option(
	"--sentence-model-name",
	type=str,
	default="sentence-transformers/sentence-t5-large",
	envvar="DAAAM_QUERY_SENTENCE_EMBEDDING_MODEL_NAME",
	help="SentenceTransformer model used for query embeddings.",
)
def main(
	run_dir: str,
	dsg_file: Optional[str],
	corrections_file: Optional[str],
	output_file: Optional[str],
	sentence_model_name: str,
):
	output_path = write_query_dsg(
		Path(run_dir),
		dsg_file,
		corrections_file,
		output_file,
		sentence_model_name,
	)
	click.echo(f"Query-ready DSG saved to {output_path}")


if __name__ == "__main__":
	main()
