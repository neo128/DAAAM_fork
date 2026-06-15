import numpy as np

from daaam.scene_understanding.config import ToolConfig
from daaam.scene_understanding.tools.utils import (
	UnifiedObject,
	precompute_unified_embeddings,
)


def test_precompute_unified_embeddings_accepts_sentence_only_features():
	obj = UnifiedObject(
		id=1,
		name="chair",
		position=np.array([0.0, 0.0, 0.0]),
		first_observed=0.0,
		last_observed=1.0,
		observation_timestamps=[],
		is_background=False,
		semantic_label=10,
	)
	features = {
		"10": {
			"sentence_embedding_feature": [3.0, 4.0],
		}
	}
	config = ToolConfig(clip_model_name=None, clip_backend=None)

	embeddings, mapping = precompute_unified_embeddings([obj], features, config)

	assert mapping == {1: 0}
	assert embeddings.shape == (1, 2)
	assert np.isclose(np.linalg.norm(embeddings[0]), 1.0)


def test_precompute_unified_embeddings_ignores_clip_when_config_disables_clip():
	obj = UnifiedObject(
		id=2,
		name="table",
		position=np.array([0.0, 0.0, 0.0]),
		first_observed=0.0,
		last_observed=1.0,
		observation_timestamps=[],
		is_background=False,
		semantic_label=11,
	)
	features = {
		"11": {
			"clip_feature": [1.0, 0.0],
			"sentence_embedding_feature": [0.0, 2.0],
		}
	}
	config = ToolConfig(clip_model_name=None, clip_backend=None)

	embeddings, mapping = precompute_unified_embeddings([obj], features, config)

	assert mapping == {2: 0}
	assert embeddings.shape == (1, 2)
	assert np.allclose(embeddings[0], [0.0, 1.0])
