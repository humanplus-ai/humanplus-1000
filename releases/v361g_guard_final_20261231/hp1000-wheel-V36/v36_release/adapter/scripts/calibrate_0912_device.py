"""Match a capture batch against professional fisheye calibration packages.

Run with the project's Python environment. Reads capture products without
modifying them; writes the comparison and selected profile under --output.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.data_process.camera_calibration import BoardSpec, geodesic_deg, load_calibration_frame_utc
from data.data_process.stereo_calibration import (
    _corners_from_cache, cameras_from_device_profile, document_from_device_stereo,
    identify_left_half, load_or_detect_corners, stereo_detection_frames, tpose_window_video_frames,
)
from data.data_process.stereo_calibration_selfcheck import (
    calibration_prefix_failure, calibration_prefix_metrics,
)

SESSIONS = tuple("session_20260912_" + suffix for suffix in (
    "135111", "143917", "144235", "144417", "144759", "162748",
    "163700", "163912", "164839",
))
BOARD = BoardSpec(inner_cols=11, inner_rows=8, square_size_m=0.05,
                  first_inner_corner_height_m=0.437, heel_midpoint_wall_distance_m=1.5)
SESSIONS_0905 = tuple("session_20260905_" + suffix for suffix in (
    "134246", "134446", "134847", "135317", "135713", "135918",
    "140323", "140531", "140727", "152432", "152654",
))
BOARD_0905 = BoardSpec(inner_cols=7, inner_rows=5, square_size_m=0.103,
                       first_inner_corner_height_m=0.557, heel_midpoint_wall_distance_m=2.0)


def package_profile(path: Path, swap: bool) -> dict:
    data = json.loads((path / "result/calibration.json").read_text())
    manifest = json.loads((path / "manifest.yaml").read_text())
    if data["image_size"] != [1920, 1200] or manifest["left_roi"] != [160, 0, 1920, 1200]:
        raise ValueError(f"Unexpected crop in {path}")
    intrinsics = {}
    for side, source in zip(("left", "right"), ("right", "left") if swap else ("left", "right")):
        intrinsics[side] = {
            "model": "kannala_brandt_fisheye",
            "camera_matrix": data[source]["camera_matrix"],
            "distortion": data[source]["distortion"],
            "rms_reprojection_px": data[source]["training_rms_px"],
            "fitted_radial_terms": 4,
        }
    return {"source_session": path.name, "camera_model": "kannala_brandt_fisheye",
            "image_size": [1920, 1200], "left_half": 0, "right_half": 1,
            "intrinsics": intrinsics, "extrinsics": {}, "package_eyes_swapped": swap}


def fit(profile: dict, observations: list[tuple], board: BoardSpec = BOARD) -> dict:
    cameras, _ = cameras_from_device_profile(profile)
    obj = board.object_points().astype(np.float64).reshape(-1, 1, 3)
    result = cv2.fisheye.stereoCalibrate(
        [obj for _ in observations], [o[0].astype(np.float64) for o in observations],
        [o[1].astype(np.float64) for o in observations],
        *cameras["left"], *cameras["right"], tuple(profile["image_size"]),
        flags=cv2.fisheye.CALIB_FIX_INTRINSIC,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-8),
    )
    rotation, translation = result[5], result[6].reshape(3)
    return {"rotation": rotation.tolist(), "translation_m": translation.tolist(),
            "baseline_m": float(np.linalg.norm(translation)), "views": len(observations),
            "rms_reprojection_px": float(result[0]),
            "method": "fixed_package_intrinsics_metric_board_stereo_calibrate",
            "baseline_source": f"board_{board.square_size_m:g}m_grid",
            "convention": "T_right_left maps a point from the left camera frame to the right"}


def evaluate(profile: dict, name: str, corners: dict, frames: list[int],
             board: BoardSpec = BOARD, device_id: str = "0912") -> dict:
    document = document_from_device_stereo(
        Path(name), profile, device_id=device_id, lens_fov_deg={},
        rectified_horizontal_fov_deg=110.0, slam_new_width=960, slam_new_height=600,
    )
    half = profile["left_half"]
    metrics = calibration_prefix_metrics(document, corners[half], corners[1 - half], frames, board)
    metrics["failure"] = calibration_prefix_failure(metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-id", choices=("0912", "0905"), default="0912")
    parser.add_argument("--processed-root", type=Path, default=Path("/mnt/d/DemoDATA/processed"))
    parser.add_argument("--raw-root", type=Path, default=Path("/mnt/d/DemoDATA/raw"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prepare-corners", action="store_true", help="Detect missing board caches under output/corners")
    parser.add_argument("--reuse-comparison", type=Path,
                        help="Reuse candidate solves after verifying board and cache provenance")
    args = parser.parse_args()
    board = BOARD_0905 if args.device_id == "0905" else BOARD
    sessions_batch = SESSIONS_0905 if args.device_id == "0905" else SESSIONS
    if args.output is None:
        args.output = ROOT / f"outputs/device_{args.device_id}_calibration"
    cv2.setNumThreads(1)
    observations = {}
    provenance = {}
    left_half = None
    for name in sessions_batch:
        path = args.processed_root / name / "stereo_corners_cache.npz"
        if not path.is_file() and args.prepare_corners:
            local = args.output / "corners" / name
            raw = args.raw_root / name
            utc = load_calibration_frame_utc(raw)
            wanted = stereo_detection_frames(utc, 4, tpose_window_video_frames(args.processed_root / name, utc))
            print(f"Detecting {name}: {len(wanted)} frames, {board.inner_cols}x{board.inner_rows}", flush=True)
            load_or_detect_corners(raw, local, board, wanted, len(utc), 4)
            path = local / "stereo_corners_cache.npz"
        with np.load(path, allow_pickle=False) as cache:
            corners, size, _ = _corners_from_cache(cache)
        if size != (1920, 1200) or any(p.shape[0] != board.inner_cols * board.inner_rows for eye in corners.values() for p in eye.values()):
            raise ValueError(f"Invalid board cache: {path}")
        common = sorted(set(corners[0]) & set(corners[1]))
        half, layout = identify_left_half(corners, common)
        if left_half is None:
            left_half = half
        if half != left_half or not layout["sign_consistent"]:
            raise ValueError(f"Inconsistent camera layout: {name}")
        if len(common) < 36:
            raise ValueError(f"Not enough train/held-out observations in {name}: {len(common)}")
        # Last temporal third is held out; evenly sample training to bound solve cost.
        split = 2 * len(common) // 3
        train = [common[i] for i in np.linspace(0, split - 1, min(60, split), dtype=int)]
        observations[name] = (corners, common, train, common[split:])
        provenance[name] = {"cache": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "common_views": len(common), "training_frames": train,
                            "held_out_frames": common[split:]}
    candidates = []
    args.output.mkdir(parents=True, exist_ok=True)
    if args.reuse_comparison:
        previous = json.loads(args.reuse_comparison.read_text())
        if previous["board"] != asdict(board) or previous["provenance"] != provenance:
            raise ValueError("Cached comparison has different board or observations")
        candidates = previous["candidates"]
    packages = [] if candidates else sorted((ROOT / "data").glob("Pi*_stereo1_calibration"))
    for package in packages:
        for swap in (False, True):
            profile = package_profile(package, swap)
            profile.update(left_half=left_half, right_half=1 - left_half)
            sessions = {}
            for name, (corners, common, train, held_out) in observations.items():
                extra = fit(profile, [(corners[left_half][i], corners[1 - left_half][i]) for i in train], board)
                profile["extrinsics"] = extra
                metrics = evaluate(profile, name, corners, held_out, board, args.device_id)
                sessions[name] = {"extrinsics": extra, "held_out": metrics}
            score = float(np.mean([s["held_out"]["stereo_rms_px"] for s in sessions.values()]))
            candidates.append({"package": package.name, "swapped": swap,
                               "mean_held_out_stereo_rms_px": score, "sessions": sessions})
            print(f"{package.name} swap={swap} held-out RMS={score:.6f}", flush=True)
            (args.output / "candidate_checkpoint.json").write_text(json.dumps(candidates, indent=2) + "\n")
    candidates.sort(key=lambda c: c["mean_held_out_stereo_rms_px"])
    (args.output / "candidate_comparison.json").write_text(json.dumps({
        "device_id": args.device_id, "board": asdict(board),
        "provenance": provenance, "candidates": candidates,
    }, indent=2) + "\n")
    eligible = [c for c in candidates if all(s["held_out"]["failure"] is None for s in c["sessions"].values())]
    if not eligible:
        raise ValueError("No candidate passes every session's held-out QA")
    best = eligible[0]
    profile = package_profile(ROOT / "data" / best["package"], best["swapped"])
    profile.update(left_half=left_half, right_half=1 - left_half)
    pooled_frames = {name: [train[i] for i in np.linspace(0, len(train) - 1, 12, dtype=int)]
                     for name, (_, _, train, _) in observations.items()}
    pooled = [(corners[left_half][i], corners[1 - left_half][i])
              for name, (corners, _, _, _) in observations.items() for i in pooled_frames[name]]
    profile["extrinsics"] = fit(profile, pooled, board)
    shared = {name: {"held_out": evaluate(profile, name, corners, held_out, board, args.device_id),
                     "all_views": evaluate(profile, name, corners, common, board, args.device_id)}
              for name, (corners, common, _, held_out) in observations.items()}
    accepted = all(m[part]["failure"] is None for m in shared.values() for part in ("held_out", "all_views"))
    # Only freeze a common transform after it passes every session independently.
    profile["extrinsics_policy"] = "shared_validated" if accepted else "per_session"
    profile["extrinsics_by_session"] = {}
    session_validation = {}
    for name, (corners, common, train, held_out) in observations.items():
        selected = copy.deepcopy(profile)
        selected["extrinsics"] = best["sessions"][name]["extrinsics"]
        metrics = evaluate(selected, name, corners, common, board, args.device_id)
        session_validation[name] = metrics
        profile["extrinsics_by_session"][name] = selected["extrinsics"]
        print(name, "shared", shared[name]["all_views"]["stereo_rms_px"],
              "session", metrics["stereo_rms_px"], "baseline", selected["extrinsics"]["baseline_m"], flush=True)
    if not accepted and any(m["failure"] is not None for m in session_validation.values()):
        raise ValueError("Selected per-session transforms fail full-prefix QA")
    variations = [geodesic_deg(np.array(profile["extrinsics"]["rotation"]),
                              np.array(e["rotation"])) for e in profile["extrinsics_by_session"].values()]
    report = {"device_id": args.device_id, "board": asdict(board), "rectified_size": [960, 600],
              "provenance": provenance, "pooled_training_frames": pooled_frames, "candidates": candidates,
              "shared_extrinsics_validation": shared, "shared_accepted": accepted,
              "session_validation": session_validation, "rotation_to_shared_deg": variations,
              "selection_rule": "lowest_mean_held_out_rms_among_candidates_passing_all_sessions",
              "selected_profile": profile}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")


if __name__ == "__main__":
    main()
