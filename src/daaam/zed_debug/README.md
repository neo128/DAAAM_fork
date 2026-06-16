# DAAAM ZED offline dataset debug tools

Run:

```bash
python3 scripts/inspect_daaam_image_sequence.py /path/to/your/zed_dataset \
  --depth-scale 1.0 \
  --min-depth 0.05 \
  --max-depth 5.0 \
  --single-frame 0 \
  --fuse-start 0 \
  --fuse-count 80 \
  --fuse-stride 4
```

Outputs:

- `report.json`: frame counts, intrinsics, depth statistics, pose jump statistics
- `single_frame_XXXXXX_camera_frame.ply`: one-frame depth projection, no pose involved
- `fused_as_is_*.ply`: fused point cloud using `pose/poses.txt` as world_T_camera
- `fused_inverse_*.ply`: fused point cloud using inverse poses; useful for detecting pose direction mistakes
- `depth_overlay_XXXXXX.png`: RGB/depth alignment preview
- `trajectory.csv`: pose translations

Interpretation:

- If the single-frame PLY is already bad, fix depth scale / RGB-depth alignment / intrinsics first.
- If single-frame PLY is good but `fused_as_is` is bad, check pose convention, pose direction, or ZED tracking drift.
- If `fused_inverse` is much better than `fused_as_is`, your pose file is likely inverse of what the pipeline expects.
