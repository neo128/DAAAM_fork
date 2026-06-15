# ZED Object Query Bridge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the first object-level semantic query path for the new ZED sequence by running DAM grounding, preparing a query-ready DSG, and allowing `demo_query.py` to start without a CODa `seq-id`.

**Architecture:** Keep the bridge as a standalone script with testable pure helpers and a thin Spark DSG write layer. Reuse existing DAAAM correction and embedding formats instead of adding a new labeling format. Keep region/room query tools disabled unless the loaded DSG has a ROOMS layer.

**Tech Stack:** Python 3.12, `click`, `yaml`, `numpy`, `spark_dsg`, existing `SentenceEmbeddingHandler`, existing `SceneUnderstandingAgent`.

---

### Task 1: Bridge Helper Tests

**Files:**
- Create: `tests/test_prepare_zed_query_dsg.py`
- Create later: `scripts/prepare_zed_query_dsg.py`

- [ ] **Step 1: Write failing tests**

```python
from pathlib import Path

import pytest
import yaml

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
```

- [ ] **Step 2: Run tests to verify RED**

Run: `PYTHONPATH=src:. pytest -q tests/test_prepare_zed_query_dsg.py`

Expected: collection fails with `ModuleNotFoundError: No module named 'scripts.prepare_zed_query_dsg'`.

### Task 2: Bridge Helper Implementation

**Files:**
- Create: `scripts/prepare_zed_query_dsg.py`
- Test: `tests/test_prepare_zed_query_dsg.py`

- [ ] **Step 1: Implement minimal helper functions**

```python
def choose_latest_corrections_file(run_dir: Path) -> Path:
    candidates = sorted(run_dir.glob("out_*/corrections.yaml"), key=lambda p: p.parent.name)
    if not candidates:
        raise FileNotFoundError(f"No nested out_*/corrections.yaml found in {run_dir}")
    return candidates[-1]


def build_description_map(corrections: dict) -> dict[int, dict]:
    descriptions = {}
    for entry in corrections.get("label_names", []):
        sem_id = entry.get("label")
        name = str(entry.get("name") or "").strip()
        if sem_id is None or not name or name.lower() == "unknown":
            continue
        descriptions[int(sem_id)] = {"description": name}
        if entry.get("temporal_history"):
            descriptions[int(sem_id)]["temporal_history"] = entry["temporal_history"]
        if entry.get("clip_feature"):
            descriptions[int(sem_id)]["clip_feature"] = entry["clip_feature"]
    if not descriptions:
        raise ValueError("No non-unknown labels found in corrections.yaml")
    return descriptions


def make_feature_metadata(descriptions: dict[int, dict], sentence_embeddings: dict[int, list]) -> dict[str, dict]:
    features = {}
    for sem_id, data in descriptions.items():
        entry = {}
        if data.get("clip_feature"):
            entry["clip_feature"] = data["clip_feature"]
        if sem_id in sentence_embeddings:
            entry["sentence_embedding_feature"] = sentence_embeddings[sem_id]
        if entry:
            features[str(sem_id)] = entry
    if not features:
        raise ValueError("No feature entries could be built")
    return features
```

- [ ] **Step 2: Run helper tests to verify GREEN**

Run: `PYTHONPATH=src:. pytest -q tests/test_prepare_zed_query_dsg.py`

Expected: all tests in `tests/test_prepare_zed_query_dsg.py` pass.

### Task 3: Bridge CLI and DSG Write Layer

**Files:**
- Modify: `scripts/prepare_zed_query_dsg.py`

- [ ] **Step 1: Add CLI options**

```python
@click.command()
@click.option("--run-dir", type=click.Path(exists=True), required=True)
@click.option("--dsg-file", type=str, default="hydra_output/backend/dsg.json")
@click.option("--corrections-file", type=str, default=None)
@click.option("--sentence-model-name", type=str, default="sentence-transformers/sentence-t5-large")
@click.option("--output-name", type=str, default="zed_query_dsg.json")
def main(run_dir, dsg_file, corrections_file, sentence_model_name, output_name):
    ...
```

- [ ] **Step 2: Add sentence embedding extraction**

```python
def compute_sentence_embeddings(descriptions: dict[int, dict], model_name: str) -> dict[int, list]:
    handler = SentenceEmbeddingHandler(model_name=model_name)
    sem_ids = list(descriptions)
    texts = [descriptions[sem_id]["description"] for sem_id in sem_ids]
    embeddings = handler.extract_text_embeddings(texts, show_progress=False)
    return {
        sem_id: emb.tolist() if hasattr(emb, "tolist") else list(emb)
        for sem_id, emb in zip(sem_ids, embeddings)
    }
```

- [ ] **Step 3: Add Spark DSG mutation**

```python
def attach_query_metadata(scene_graph, descriptions: dict[int, dict], features: dict[str, dict]) -> tuple[int, int]:
    updated = 0
    missing = 0
    object_layer = scene_graph.get_layer(sdsg.DsgLayers.OBJECTS)
    for node in object_layer.nodes:
        sem_id = int(node.attributes.semantic_label)
        if sem_id not in descriptions:
            missing += 1
            continue
        metadata = dict(node.attributes.metadata.get())
        metadata["description"] = descriptions[sem_id]["description"]
        if "temporal_history" in descriptions[sem_id]:
            metadata["temporal_history"] = descriptions[sem_id]["temporal_history"]
        scene_graph.get_node(node.id).attributes.metadata.set(metadata)
        updated += 1
    existing_metadata = dict(scene_graph.metadata.get())
    merged_features = dict(existing_metadata.get("features", {}))
    merged_features.update(features)
    existing_metadata["features"] = merged_features
    scene_graph.metadata.set(existing_metadata)
    return updated, missing
```

- [ ] **Step 4: Run script help**

Run: `PYTHONPATH=src:. python scripts/prepare_zed_query_dsg.py --help`

Expected: click help displays all options.

### Task 4: Demo Query ZED Start-Time Support

**Files:**
- Modify: `scripts/demo_query.py`
- Create: `tests/test_demo_query_options.py`

- [ ] **Step 1: Write failing option-helper test**

```python
from scripts.demo_query import resolve_start_time


def test_resolve_start_time_uses_coda_seq_id_when_supplied():
    assert resolve_start_time(0, 12.0) == 1673884185.589118


def test_resolve_start_time_uses_explicit_start_time_without_seq_id():
    assert resolve_start_time(None, 0.0) == 0.0
```

- [ ] **Step 2: Run test to verify RED**

Run: `PYTHONPATH=src:. pytest -q tests/test_demo_query_options.py`

Expected: import fails because `resolve_start_time` does not exist.

- [ ] **Step 3: Implement helper and CLI option**

```python
def resolve_start_time(seq_id: int | None, start_time: float) -> float:
    if seq_id is None:
        return start_time
    assert seq_id in START_TIMES, f"Unknown seq_id {seq_id}. Valid: {sorted(START_TIMES.keys())}"
    return START_TIMES[seq_id]
```

Add:

```python
@click.option("--seq-id", type=int, default=None, required=False, help="CODA sequence ID")
@click.option("--start-time", type=float, default=0.0, help="Recording start time for non-CODa data")
```

- [ ] **Step 4: Run option-helper test to verify GREEN**

Run: `PYTHONPATH=src:. pytest -q tests/test_demo_query_options.py`

Expected: tests pass.

### Task 5: Tool Selection Without ROOMS Layer

**Files:**
- Modify: `scripts/demo_query.py`
- Modify: `tests/test_demo_query_options.py`

- [ ] **Step 1: Write failing tool-selection test**

```python
from scripts.demo_query import select_available_tools


class GraphWithoutRooms:
    def has_layer(self, layer):
        return False


class GraphWithRooms:
    def has_layer(self, layer):
        return True


def test_select_available_tools_omits_region_tool_without_rooms():
    tools = select_available_tools(GraphWithoutRooms())

    assert "get_region_information" not in tools
    assert "get_matching_subjects" in tools


def test_select_available_tools_keeps_region_tool_with_rooms():
    tools = select_available_tools(GraphWithRooms())

    assert "get_region_information" in tools
```

- [ ] **Step 2: Run test to verify RED**

Run: `PYTHONPATH=src:. pytest -q tests/test_demo_query_options.py`

Expected: import fails because `select_available_tools` does not exist.

- [ ] **Step 3: Implement `select_available_tools`**

```python
def select_available_tools(scene_graph) -> list[str]:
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
```

- [ ] **Step 4: Run all focused tests**

Run: `PYTHONPATH=src:. pytest -q tests/test_prepare_zed_query_dsg.py tests/test_demo_query_options.py`

Expected: all focused tests pass.

### Task 6: Grounded ZED Run

**Files:**
- No code edits.
- Output: new `output/zed260612_120756/out_*` directory.

- [ ] **Step 1: Run pipeline with grounding enabled**

```bash
source ~/ros2_ws/.venv/bin/activate
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
source ~/.config/daaam/daaam.env
python scripts/run_pipeline.py /home/user/datasets/zedm_daaam_ui/zed260612-120756 \
  --config config/pipeline_config.yaml \
  --dataset-type ImageSequenceDataset \
  --dataset-name zed260612_120756 \
  --depth-scale 1.0 \
  --fps 15 \
  --max-frames 3081 \
  --hydra-config-path /home/user/ros2_ws/install/daaam_ros/share/daaam_ros/config/hydra_config/coda_dataset_khronos.yaml \
  --labelspace-path /home/user/ros2_ws/install/daaam_ros/share/daaam_ros/config/labels_pseudo.yaml \
  --labelspace-colors /home/user/ros2_ws/install/daaam_ros/share/daaam_ros/config/labels_pseudo.csv \
  --depth-lb 0.05 \
  --depth-ub 20.0 \
  --query-interval-frames 90 \
  --config-overrides workers.assignment_config.min_obs_per_track=8 workers.num_assignment_workers=1 workers.num_grounding_workers=1 \
  --no-wait-workers \
  --no-progress
```

Expected: pipeline exits `0`, creates a new run directory, and `corrections.yaml` contains non-unknown labels.

### Task 7: Prepare Query DSG and Smoke Query

**Files:**
- Output: `zed_query_dsg.json`

- [ ] **Step 1: Run bridge**

```bash
python scripts/prepare_zed_query_dsg.py \
  --run-dir output/zed260612_120756/<grounded_run>
```

Expected: writes `zed_query_dsg.json` and reports non-zero updated object nodes.

- [ ] **Step 2: Run query smoke test**

```bash
printf 'Find chairs or tables in the scene.\n\n' | python scripts/demo_query.py \
  --dsg-path output/zed260612_120756/<grounded_run>/zed_query_dsg.json \
  --start-time 0.0 \
  --model-name ${DAAAM_MODEL_NAME:-gpt-5-mini}
```

Expected: REPL starts and returns an answer using object-level tools.

### Task 8: Final Verification

**Files:**
- No code edits.

- [ ] **Step 1: Run focused tests**

Run: `PYTHONPATH=src:. pytest -q tests/test_prepare_zed_query_dsg.py tests/test_demo_query_options.py`

Expected: all focused tests pass.

- [ ] **Step 2: Compile changed Python files**

Run: `python -m compileall -q scripts/prepare_zed_query_dsg.py scripts/demo_query.py tests/test_prepare_zed_query_dsg.py tests/test_demo_query_options.py`

Expected: exit `0`.

- [ ] **Step 3: Check whitespace**

Run: `git diff --check`

Expected: no output, exit `0`.
