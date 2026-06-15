from pathlib import Path

import pytest

from scripts.prepare_zed_query_dsg import (
	build_description_map,
	choose_latest_corrections_file,
	make_feature_metadata,
)


def test_choose_latest_corrections_file_uses_newest_nested_out_dir(tmp_path):
	older = tmp_path / "out_20260612_120000"
	newer = tmp_path / "out_20260612_130000"
	older.mkdir()
	newer.mkdir()
	(older / "corrections.yaml").write_text("label_names: []\n")
	(newer / "corrections.yaml").write_text("label_names: []\n")

	assert choose_latest_corrections_file(tmp_path) == newer / "corrections.yaml"


def test_build_description_map_filters_unknown_and_empty_labels():
	corrections = {
		"label_names": [
			{"label": 1, "name": "chair"},
			{"label": 2, "name": "unknown"},
			{"label": 3, "name": ""},
			{
				"label": 4,
				"name": "red cabinet",
				"temporal_history": {"first_observed": 1.0, "last_observed": 2.0},
			},
		]
	}

	descriptions = build_description_map(corrections)

	assert set(descriptions) == {1, 4}
	assert descriptions[1]["description"] == "chair"
	assert descriptions[4]["temporal_history"]["last_observed"] == 2.0


def test_build_description_map_keeps_clip_features_when_present():
	corrections = {
		"label_names": [
			{"label": 7, "name": "monitor", "clip_feature": [0.1, 0.2]},
		]
	}

	descriptions = build_description_map(corrections)

	assert descriptions[7]["clip_feature"] == [0.1, 0.2]


def test_build_description_map_fails_when_all_labels_are_unknown():
	corrections = {"label_names": [{"label": 1, "name": "unknown"}]}

	with pytest.raises(ValueError, match="No non-unknown labels"):
		build_description_map(corrections)


def test_make_feature_metadata_uses_clip_and_sentence_features():
	descriptions = {
		10: {"description": "blue chair", "clip_feature": [0.1, 0.2]},
		11: {"description": "wood table"},
	}
	sentence_embeddings = {
		10: [0.3, 0.4],
		11: [0.5, 0.6],
	}

	features = make_feature_metadata(descriptions, sentence_embeddings)

	assert features["10"]["clip_feature"] == [0.1, 0.2]
	assert features["10"]["sentence_embedding_feature"] == [0.3, 0.4]
	assert "clip_feature" not in features["11"]
	assert features["11"]["sentence_embedding_feature"] == [0.5, 0.6]
