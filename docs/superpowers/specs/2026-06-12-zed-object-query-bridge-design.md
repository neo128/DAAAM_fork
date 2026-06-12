# ZED Object Query Bridge Design

## Objective

Make the new ZED run at `/home/user/datasets/zedm_daaam_ui/zed260612-120756` usable for object-level semantic scene-graph queries.

The first milestone is object search and spatial/object questions, not region or room questions. The current ZED Hydra output has objects/agents/traversability layers but no ROOMS layer, so region summaries and `get_region_information` are out of scope for this pass.

## Current State

The ZED sequence already runs through standalone DAAAM + Hydra in build-first mode:

- Run directory: `output/zed260612_120756/out_20260612_125850`
- Frames processed: `3081/3081`
- Backend DSG: `1339` nodes and `1019` edges
- Backend mesh: `719209` vertices and `805115` faces

That run intentionally disabled assignment and grounding workers. Its corrections file mostly contains automatic `unknown` labels, so it cannot support meaningful semantic retrieval.

## Recommended Path

Use the existing pipeline machinery instead of inventing a separate labeling path:

1. Re-run the same ZED sequence with DAM grounding enabled.
2. Save real object labels, temporal histories, and select-frame CLIP features through the existing `corrections.yaml` path.
3. Add a focused bridge script that prepares a query-ready DSG from the standalone ZED run output.
4. Extend the query demo so it can load a non-CODa scene without requiring a CODa `seq-id`.

## Pipeline Run

Run the same `ImageSequenceDataset` configuration as the successful build-first run, but leave one assignment worker and one grounding worker enabled.

Use conservative defaults:

- `--fps 15`
- `--depth-scale 1.0`
- `--query-interval-frames 90`
- `workers.assignment_config.min_obs_per_track=8`
- `workers.num_assignment_workers=1`
- `workers.num_grounding_workers=1`

This should produce a new `output/zed260612_120756/out_*` directory containing Hydra output plus nested DAAAM files such as `corrections.yaml`, and optionally `background_objects.yaml` if background objects are identified.

## Bridge Script

Add `scripts/prepare_zed_query_dsg.py`.

Inputs:

- `--run-dir`: standalone ZED output directory
- `--dsg-file`: defaults to `hydra_output/backend/dsg.json`
- `--corrections-file`: defaults to the newest nested `out_*/corrections.yaml`
- `--sentence-model-name`: defaults to `sentence-transformers/sentence-t5-large`
- `--output-name`: defaults to `zed_query_dsg.json`

Behavior:

1. Load the backend Hydra DSG.
2. Load corrections and keep semantic IDs whose label is not empty and not `unknown`.
3. For object nodes, attach metadata from corrections by `semantic_label`, including:
   - `description`
   - `temporal_history`
4. Add `scene_graph.metadata["features"]` entries using:
   - CLIP features when present in corrections
   - sentence embeddings computed from the object descriptions
5. Save the result as `zed_query_dsg.json` in the run directory.

The bridge should be idempotent: running it repeatedly overwrites the output file without mutating the original Hydra DSG.

## Query Demo Changes

Update `scripts/demo_query.py` to support non-CODa input.

Add either:

- `--start-time`, defaulting to `0.0`, or
- `--dataset-kind zed|coda`

Recommended minimal change: make `--seq-id` optional and add `--start-time 0.0`.

Behavior:

- If `--seq-id` is supplied, keep the existing CODa behavior.
- If `--seq-id` is omitted, use `--start-time` and skip CODa `START_TIMES` lookup.
- Allow disabling region tools for DSGs with no ROOMS layer.

Default tools for the ZED object-query path:

- `get_matching_subjects`
- `get_objects_in_radius`
- `get_agent_trajectory_information`

Do not enable `get_region_information` unless the loaded DSG has a ROOMS layer.

## Error Handling

The bridge should fail with clear messages when:

- No corrections file is found.
- All labels are `unknown`.
- The DSG has no object layer.
- No feature entries can be built.

It should warn, not fail, when:

- Some object nodes have no matching correction.
- Some corrections reference semantic IDs not present in the DSG.
- CLIP features are missing but sentence embeddings can still be computed.

## Tests

Add unit tests for the bridge logic using lightweight fake correction data and a small synthetic mapping helper where possible.

Minimum test coverage:

- Filters out `unknown` labels.
- Selects the newest nested `out_*/corrections.yaml`.
- Builds feature metadata for labeled objects.
- Keeps original input DSG path untouched.
- `demo_query.py` can initialize with `--start-time 0.0` and no `--seq-id`.

## Verification

After implementation:

1. Run the ZED pipeline with grounding enabled on the new sequence.
2. Run `prepare_zed_query_dsg.py` on the resulting run directory.
3. Confirm `zed_query_dsg.json` contains non-unknown object descriptions and feature metadata.
4. Run a smoke query such as:

```bash
python scripts/demo_query.py \
  --dsg-path output/zed260612_120756/<grounded_run>/zed_query_dsg.json \
  --start-time 0.0 \
  --model-name ${DAAAM_MODEL_NAME:-gpt-5-mini}
```

Expected result: the REPL starts, `get_matching_subjects` has precomputed embeddings, and a simple object query returns semantically meaningful object matches.
