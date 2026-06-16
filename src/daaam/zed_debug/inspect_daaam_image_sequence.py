#!/usr/bin/env python3
"""Inspect a DAAAM ImageSequenceDataset captured from a ZED/RGB-D camera.

This script does NOT run DAAAM. It checks raw RGB/depth/intrinsics/pose quality and
writes small PLY point clouds so you can isolate whether bad visualization comes
from the dataset or from the DAAAM/Hydra stage.

Expected input layout:
  dataset/
    rgb/000000.png
    depth/000000.npy|png|exr|tiff
    pose/poses.txt
    camera_info.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Iterable, Tuple

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path, help="DAAAM ImageSequenceDataset root")
    p.add_argument("--out-dir", type=Path, default=None, help="Output debug directory")
    p.add_argument("--depth-scale", type=float, default=1.0, help="Scale to divide raw depth by; .npy meters => 1.0, uint16 mm => 1000.0")
    p.add_argument("--min-depth", type=float, default=0.05)
    p.add_argument("--max-depth", type=float, default=5.0)
    p.add_argument("--fuse-start", type=int, default=0)
    p.add_argument("--fuse-count", type=int, default=40)
    p.add_argument("--fuse-stride", type=int, default=4, help="Use every Nth frame for fused cloud")
    p.add_argument("--pixel-stride", type=int, default=6, help="Use every Nth pixel when writing PLY")
    p.add_argument("--single-frame", type=int, default=0)
    p.add_argument("--pose-mode", choices=["as_is", "inverse", "both"], default="both")
    return p.parse_args()


def load_camera_info(path: Path) -> Tuple[int, int, np.ndarray]:
    data = json.loads(path.read_text())
    if "intrinsics" in data:
        K = np.array(data["intrinsics"], dtype=np.float64)
    elif all(k in data for k in ("fx", "fy", "cx", "cy")):
        K = np.array([[data["fx"], 0, data["cx"]], [0, data["fy"], data["cy"]], [0, 0, 1]], dtype=np.float64)
    else:
        raise ValueError(f"camera_info.json has no intrinsics/fx/fy/cx/cy: {path}")
    w = int(data.get("width", 0))
    h = int(data.get("height", 0))
    return w, h, K


def load_depth(path: Path, depth_scale: float) -> np.ndarray:
    suf = path.suffix.lower()
    if suf == ".npy":
        d = np.load(path).astype(np.float32)
    elif suf in (".png", ".tiff", ".tif", ".exr"):
        d = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH)
        if d is None:
            raise RuntimeError(f"failed to read depth: {path}")
        d = d.astype(np.float32)
    else:
        raise ValueError(f"unsupported depth suffix: {path}")
    if d.ndim == 3:
        d = d[..., 0]
    return d / float(depth_scale)


def load_poses(path: Path) -> np.ndarray:
    mats = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        vals = [float(x) for x in line.split()]
        if len(vals) == 16:
            mats.append(np.array(vals, dtype=np.float64).reshape(4, 4))
        elif len(vals) == 12:
            T = np.eye(4)
            T[:3, :] = np.array(vals, dtype=np.float64).reshape(3, 4)
            mats.append(T)
        else:
            raise ValueError(f"pose line must have 16 or 12 values, got {len(vals)}: {line[:80]}")
    if not mats:
        raise ValueError(f"no poses loaded from {path}")
    return np.stack(mats)


def rotation_angle(R: np.ndarray) -> float:
    tr = float(np.trace(R))
    c = max(-1.0, min(1.0, (tr - 1.0) / 2.0))
    return math.degrees(math.acos(c))


def summarize_poses(Ts: np.ndarray) -> dict:
    xyz = Ts[:, :3, 3]
    deltas = np.linalg.norm(np.diff(xyz, axis=0), axis=1) if len(Ts) > 1 else np.array([])
    angles = []
    for a, b in zip(Ts[:-1], Ts[1:]):
        R_rel = a[:3, :3].T @ b[:3, :3]
        angles.append(rotation_angle(R_rel))
    angles = np.array(angles, dtype=np.float64)
    return {
        "num_poses": int(len(Ts)),
        "translation_min_xyz": xyz.min(axis=0).tolist(),
        "translation_max_xyz": xyz.max(axis=0).tolist(),
        "path_length_m": float(deltas.sum()) if deltas.size else 0.0,
        "delta_translation_median_m": float(np.median(deltas)) if deltas.size else 0.0,
        "delta_translation_p95_m": float(np.percentile(deltas, 95)) if deltas.size else 0.0,
        "delta_rotation_median_deg": float(np.median(angles)) if angles.size else 0.0,
        "delta_rotation_p95_deg": float(np.percentile(angles, 95)) if angles.size else 0.0,
        "num_large_translation_jumps_gt_0p3m": int((deltas > 0.3).sum()) if deltas.size else 0,
        "num_large_rotation_jumps_gt_20deg": int((angles > 20).sum()) if angles.size else 0,
    }


def depth_stats(depth: np.ndarray, min_d: float, max_d: float) -> dict:
    valid = np.isfinite(depth) & (depth >= min_d) & (depth <= max_d)
    vals = depth[valid]
    if vals.size == 0:
        return {"valid_ratio": 0.0, "min": None, "p05": None, "median": None, "p95": None, "max": None}
    return {
        "valid_ratio": float(valid.mean()),
        "min": float(vals.min()),
        "p05": float(np.percentile(vals, 5)),
        "median": float(np.median(vals)),
        "p95": float(np.percentile(vals, 95)),
        "max": float(vals.max()),
    }


def project_depth(depth: np.ndarray, rgb: np.ndarray, K: np.ndarray, pixel_stride: int, min_d: float, max_d: float) -> Tuple[np.ndarray, np.ndarray]:
    h, w = depth.shape[:2]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    ys, xs = np.mgrid[0:h:pixel_stride, 0:w:pixel_stride]
    z = depth[ys, xs]
    valid = np.isfinite(z) & (z >= min_d) & (z <= max_d)
    xs = xs[valid].astype(np.float64)
    ys = ys[valid].astype(np.float64)
    z = z[valid].astype(np.float64)
    x = (xs - cx) * z / fx
    y = (ys - cy) * z / fy
    pts = np.column_stack([x, y, z])
    cols = rgb[ys.astype(np.int64), xs.astype(np.int64), :]
    return pts, cols


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def write_ply(path: Path, pts: np.ndarray, cols: np.ndarray) -> None:
    pts = np.asarray(pts, dtype=np.float64)
    cols = np.clip(np.asarray(cols), 0, 255).astype(np.uint8)
    with path.open("w", encoding="ascii") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(pts, cols):
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def write_depth_overlay(path: Path, rgb: np.ndarray, depth: np.ndarray, min_d: float, max_d: float) -> None:
    valid = np.isfinite(depth) & (depth >= min_d) & (depth <= max_d)
    norm = np.zeros_like(depth, dtype=np.uint8)
    norm[valid] = np.clip((1.0 - (depth[valid] - min_d) / max(max_d - min_d, 1e-6)) * 255, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    color[~valid] = 0
    rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(rgb_bgr, 0.55, color, 0.45, 0)
    cv2.imwrite(str(path), overlay)


def main() -> int:
    args = parse_args()
    root = args.dataset.expanduser().resolve()
    out = args.out_dir or (root / "debug_geometry")
    out.mkdir(parents=True, exist_ok=True)

    rgb_files = sorted((root / "rgb").glob("*"))
    rgb_files = [p for p in rgb_files if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")]
    depth_files = sorted((root / "depth").glob("*"))
    depth_files = [p for p in depth_files if p.suffix.lower() in (".npy", ".png", ".exr", ".tiff", ".tif")]
    poses_path = root / "pose" / "poses.txt"
    cam_path = root / "camera_info.json"

    if not rgb_files:
        raise FileNotFoundError(root / "rgb")
    if not depth_files:
        raise FileNotFoundError(root / "depth")
    if not poses_path.exists():
        raise FileNotFoundError(poses_path)
    if not cam_path.exists():
        raise FileNotFoundError(cam_path)

    cam_w, cam_h, K = load_camera_info(cam_path)
    Ts = load_poses(poses_path)

    report = {
        "dataset": str(root),
        "num_rgb": len(rgb_files),
        "num_depth": len(depth_files),
        "num_poses": len(Ts),
        "camera_info_width_height": [cam_w, cam_h],
        "K": K.tolist(),
        "pose_summary": summarize_poses(Ts),
        "sample_depth_stats": {},
    }

    sample_ids = sorted(set([0, len(rgb_files)//4, len(rgb_files)//2, min(len(rgb_files)-1, 3*len(rgb_files)//4), len(rgb_files)-1, args.single_frame]))
    for idx in sample_ids:
        if idx < 0 or idx >= min(len(rgb_files), len(depth_files)):
            continue
        d = load_depth(depth_files[idx], args.depth_scale)
        report["sample_depth_stats"][str(idx)] = depth_stats(d, args.min_depth, args.max_depth)

    # Single frame PLY and overlay.
    idx = max(0, min(args.single_frame, min(len(rgb_files), len(depth_files))-1))
    rgb_bgr = cv2.imread(str(rgb_files[idx]), cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        raise RuntimeError(f"failed to read rgb {rgb_files[idx]}")
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    depth = load_depth(depth_files[idx], args.depth_scale)
    if rgb.shape[:2] != depth.shape[:2]:
        report["ERROR_shape_mismatch"] = {"rgb_shape": list(rgb.shape), "depth_shape": list(depth.shape)}
    if cam_w and cam_h and (cam_w != rgb.shape[1] or cam_h != rgb.shape[0]):
        report["WARNING_camera_info_size_mismatch"] = {"camera_info": [cam_w, cam_h], "rgb": [rgb.shape[1], rgb.shape[0]]}
    pts, cols = project_depth(depth, rgb, K, args.pixel_stride, args.min_depth, args.max_depth)
    write_ply(out / f"single_frame_{idx:06d}_camera_frame.ply", pts, cols)
    write_depth_overlay(out / f"depth_overlay_{idx:06d}.png", rgb, depth, args.min_depth, args.max_depth)

    # Fused clouds.
    modes: Iterable[str] = ["as_is", "inverse"] if args.pose_mode == "both" else [args.pose_mode]
    start = max(0, args.fuse_start)
    end = min(len(rgb_files), len(depth_files), len(Ts), start + args.fuse_count)
    frame_ids = list(range(start, end, max(1, args.fuse_stride)))
    for mode in modes:
        all_pts = []
        all_cols = []
        for i in frame_ids:
            rgb_bgr = cv2.imread(str(rgb_files[i]), cv2.IMREAD_COLOR)
            if rgb_bgr is None:
                continue
            rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
            depth = load_depth(depth_files[i], args.depth_scale)
            pts, cols = project_depth(depth, rgb, K, args.pixel_stride, args.min_depth, args.max_depth)
            T = Ts[i]
            if mode == "inverse":
                T = np.linalg.inv(T)
            all_pts.append(transform_points(T, pts))
            all_cols.append(cols)
        if all_pts:
            write_ply(out / f"fused_{mode}_{start:06d}_{end:06d}.ply", np.vstack(all_pts), np.vstack(all_cols))

    # Trajectory CSV.
    with (out / "trajectory.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["idx", "tx", "ty", "tz"])
        for i, T in enumerate(Ts):
            wr.writerow([i, *T[:3, 3].tolist()])

    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nWrote debug files to: {out}")
    print("Open the .ply files in MeshLab / CloudCompare / Open3D / Rerun.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
