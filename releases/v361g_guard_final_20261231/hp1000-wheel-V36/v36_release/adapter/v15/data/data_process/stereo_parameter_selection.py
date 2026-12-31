"""Rank stereo geometries on the same session. No device ID is a calibration."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from data.data_process import stereo_calibration as sc
from data.data_process import stereo_calibration_selfcheck as qa
from data.data_process.hand_eye_layout import physical_left_half
from data.data_process.stereo_scale_log import log_scale
from data.data_process.match_device_calibration import layout_from_profile, orient_stereo_profile
from data.data_process.session_device_matching import _packages
from scripts.calibrate_0912_device import fit, package_profile

POLICY = "stereo_board_v1"
REPORT = "stereo_selection.json"
LIMITS = dict(scale=qa.MAX_BOARD_METRIC_SCALE_ERROR, dy=qa.MAX_RECTIFIED_DY_P95_PX,
              rms=qa.MAX_STEREO_RMS_PX, views=qa.MIN_EPIPOLAR_VIEWS)
INVALID = (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError,
           FileNotFoundError, cv2.error, np.linalg.LinAlgError, qa.CalibrationPrefixQaError)


def split_frames(common):
    """V9.5 temporal split. Keep the existing minimum for short recordings."""
    minimum = LIMITS["views"]
    if len(common) < minimum:
        raise ValueError(f"双目共同视角不足 {minimum} 帧")
    if len(common) < 2 * minimum:
        return common, []
    boundary = min(len(common) - minimum, 2 * len(common) // 3)
    indices = np.linspace(0, boundary - 1, min(60, boundary), dtype=int)
    return [common[i] for i in indices], common[boundary:]


def normalized(metrics):
    """Minimize the worst utilization of the three existing quality limits."""
    return (metrics["board_metric_scale"]["relative_error"] / LIMITS["scale"],
            metrics["dy_p95_px"] / LIMITS["dy"], metrics["stereo_rms_px"] / LIMITS["rms"])


def rank(metrics):
    values = normalized(metrics)
    if not np.isfinite(values).all() or min(values) < 0:
        raise ValueError("标定指标无效")
    return [max(values), sum(values)]


def _score(document, corners, frames, board):
    half = physical_left_half(document)
    m = qa.calibration_prefix_metrics(document, corners[half], corners[1-half], frames, board)
    # A successful OpenCV return is not enough. Missing metric data must fail.
    if (m["board_metric_scale"].get("views", 0) < LIMITS["views"]
            or not np.isfinite(m["disparity_p50_px"])):
        raise ValueError("有效棋盘三角化视角不足或视差无效")
    rank(m)
    return m


def _session_lenses(corners, image_size, train, board, half, radial_terms, workers):
    def solve(h):
        k, d, rms = sc.estimate_eye_intrinsics(corners[h], train, image_size, board, radial_terms)
        if not np.isfinite(rms):
            raise ValueError("单目拟合无效")
        return dict(model="kannala_brandt_fisheye", camera_matrix=k.tolist(), distortion=d.tolist(),
                    views=len(train), rms_reprojection_px=float(rms), fitted_radial_terms=radial_terms)
    with ThreadPoolExecutor(max_workers=min(2, workers)) as pool:
        return dict(zip(("left", "right"), pool.map(solve, [half, 1-half])))


def _refit(raw, spec, corners, image_size, board, train, layout, cfg):
    """Refit metric R/T only, including for a professional K/D. Never borrow a baseline."""
    name, package, swap, parameter = spec
    half = layout["left_half"]
    if package:
        if tuple(image_size) != (1920, 1200):
            raise ValueError("专业包的单眼尺寸不匹配")
        profile = package_profile(package, swap)
    else:
        if parameter is not None:
            half = physical_left_half(parameter)
            intrinsics = deepcopy(parameter["intrinsics"])
        else:
            intrinsics = _session_lenses(corners, image_size, train, board, half,
                                         int(cfg["radial_terms"]), sc._step02_workers())
        profile = dict(intrinsics=intrinsics, image_size=list(image_size), source_session=raw.name,
                       camera_model="kannala_brandt_fisheye", package_eyes_swapped=False)
    profile.update(left_half=half, right_half=1-half)
    pairs = [(corners[half][i], corners[1-half][i]) for i in train]
    profile["extrinsics"] = fit(profile, pairs, board)
    profile = orient_stereo_profile(profile)
    extr = profile["extrinsics"]
    extr.update(estimated_baseline_m=extr["baseline_m"], estimated_translation_m=extr["translation_m"])
    doc = sc.document_from_device_stereo(
        raw, profile, device_id="unknown", lens_fov_deg=cfg["lens_fov_deg"],
        rectified_horizontal_fov_deg=cfg["rectified_horizontal_fov_deg"],
        slam_new_width=cfg["slam_new_width"], slam_new_height=cfg["slam_new_height"],
        eye_layout=layout_from_profile(layout, profile))
    doc.update(board=asdict(board), package_eyes_swapped=profile["package_eyes_swapped"])
    doc["calibration_source"] = dict(kind=name.split(":")[0], source_session=raw.name,
        intrinsic_package=package.name if package else None, hardware_serial_verified=False,
        extrinsics_policy="per_session_metric_board", legacy_xz=False)
    return doc


def _validate(document, board, size, cfg):
    if tuple(document["image_size"]) != tuple(size):
        raise ValueError("原片尺寸与候选不一致")
    if (document.get("calibration_source") or {}).get("legacy_xz"):
        raise ValueError("不复用历史 XZ 几何")
    _, baseline = qa.validate_board_geometry(document, board)
    rect = document["rectification"]
    if rect["output_size"] != [cfg["slam_new_width"], cfg["slam_new_height"]]:
        raise ValueError("双目整流尺寸不匹配")
    for eye in ("left", "right"):
        r = np.asarray(rect["rotation_" + eye], float)
        if (r.shape != (3, 3) or not np.allclose(r.T @ r, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(r), 1.)):
            raise ValueError("整流旋转无效")
    for eye in ("left", "right"):
        dist = np.asarray(document["intrinsics"][eye]["distortion"], float)
        if dist.size != 4 or not np.isfinite(dist).all():
            raise ValueError("鱼眼畸变参数无效")
    for obj in (rect, document["intrinsics"]["left"], document["intrinsics"]["right"]):
        k = np.asarray(obj["camera_matrix"], float)
        if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError("相机内参无效")
    return baseline


def _baseline(document, board, probe, full, frames, source):
    m = full["board_metric_scale"]
    mode, count = "calibration_prefix", 0
    if probe is not None:
        corners, size = probe
        if tuple(document["image_size"]) != tuple(size):
            raise ValueError("补检图像尺寸不匹配")
        ids = sorted(set(corners[0]) & set(corners[1]))
        half = physical_left_half(document)
        if len(ids) >= LIMITS["views"]:
            test = qa.stereo_board_metric_scale(document, corners[half], corners[1-half], ids, board)
            count = test["views"]
            if count >= LIMITS["views"]:
                frames, m = ids, test
                mode = "session_sample" if source == "parameter" else "held_out"
    passed = (m["views"] >= LIMITS["views"] and np.isfinite(m["relative_error"])
              and m["relative_error"] <= LIMITS["scale"] + 1e-12)
    return dict(source=source, baseline_m=document["extrinsics"]["baseline_m"], validation=mode,
                probe_views=count, common_frames=frames, board_metric_scale=m, passed=bool(passed),
                max_relative_error=LIMITS["scale"], min_views=LIMITS["views"])


def choose(raw, out, board, corners, size, parameter=None, *, cfg=None, probe=None,
           packages=None, rejected_input=None):
    """Evaluate without emitting any candidate geometry into the production output."""
    cfg = sc.RUN if cfg is None else cfg
    out.mkdir(parents=True, exist_ok=True)
    report = dict(policy=POLICY, session=raw.name, board=asdict(board), limits=LIMITS, winner=None,
                  rejected_input=rejected_input, candidates=[], score="min(max(ratios),sum(ratios))")
    def save():
        (out/REPORT).write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    try:
        common = sorted(set(corners[0]) & set(corners[1]))
        stride = [i for i in common if i % int(cfg["view_stride"]) == 0]
        train, held = split_frames(stride if len(stride) >= LIMITS["views"] else common)
        _, layout = sc.identify_left_half(corners, train)
        report.update(train=train, evaluation=held or common, independent_split=bool(held),
                      parameter_training_frames_known=False,
                      all_views=len(common), raw_layout=layout)
    except INVALID as exc:
        report["failure"] = str(exc)
        save()
        raise
    specs = []
    if parameter is not None:
        specs.append(("parameter", None, False, parameter))
        if (isinstance(parameter, dict) and isinstance(parameter.get("image_size"), (list, tuple))
                and tuple(parameter["image_size"]) == tuple(size)
                and isinstance(parameter.get("calibration_source", {}), dict)
                and not parameter.get("calibration_source", {}).get("legacy_xz")):
            specs.append(("parameter_refit", None, False, parameter))
    # The registration label does not establish optical identity. Test both orders.
    for path in sorted(_packages() if packages is None else packages):
        for swap in (False, True):
            specs.append((f"professional:{path.name}:{int(swap)}", path, swap, None))
    specs.append(("session", None, False, None))

    def evaluate(spec):
        name = spec[0]
        record = dict(name=name, passed=False)
        try:
            doc = deepcopy(parameter) if name=="parameter" else _refit(
                raw, spec, corners, size, board, train, layout, cfg)
            # Do not propagate stale non-finite diagnostics into signed JSON.
            json.dumps(doc, allow_nan=False)
            record["baseline_m"] = _validate(doc, board, size, cfg)
            record["left_half"] = physical_left_half(doc)
            full = _score(doc, corners, common, board)
            record["full"] = full
            source = "parameter" if name == "parameter" else "calibrated"
            record["baseline_validation"] = _baseline(doc, board, probe, full, common, source)
            review = _score(doc, corners, held, board) if held else full
            record.update(evaluation=review, score=rank(review))
            failure = qa.calibration_prefix_failure(full) or qa.calibration_prefix_failure(review)
            if failure or not record["baseline_validation"]["passed"]:
                raise ValueError(failure or "额外棋盘视角尺度超限")
            json.dumps(record, allow_nan=False)
            record["passed"] = True
            return record, doc
        except (*INVALID, RuntimeError) as exc:
            try:
                json.dumps(record, allow_nan=False)
            except (ValueError, TypeError):
                record = dict(name=name, passed=False)
            record["reason"] = str(exc)
            return record, None

    def report_scale(record, outcome):
        log_scale(raw.name, "Step02", f"{outcome} {record['name']}",
                  full=record.get("full"), evaluation=record.get("evaluation"),
                  split=bool(held), check=record.get("baseline_validation"), limit=LIMITS["scale"])

    # map preserves priority on exact ties. Limit simultaneous OpenCV solves.
    with ThreadPoolExecutor(max_workers=min(3, sc._step02_workers())) as pool:
        results = []
        for entry in pool.map(evaluate, specs):
            results.append(entry)
            candidate = entry[0]
            if candidate["name"] == "parameter":
                report_scale(candidate, "原参数合格" if candidate["passed"] else "原参数淘汰")
    report["candidates"] = [record for record, _ in results]
    accepted = [(r, d) for r, d in results if d is not None]
    if not accepted:
        for candidate in report["candidates"]:
            if candidate["name"] != "parameter" and "full" in candidate:
                report_scale(candidate, "淘汰")
        report["failure"] = "所有双目标定候选均未通过本场棋盘复核"
        save()
        raise ValueError(report["failure"] + f"，见 {out/REPORT}")
    # 1.05 - 1 rounds up in binary. Break ties consistently at numerical precision.
    record, doc = min(accepted, key=lambda item: tuple(round(v, 12) for v in item[0]["score"]))
    report["winner"] = record["name"]
    save()
    report_scale(record, "选中")
    check = record["baseline_validation"]
    (out/f"baseline_{check['source']}_check.json").write_text(
        json.dumps(check, indent=2, allow_nan=False)+"\n")
    doc["selection"] = dict(policy=POLICY, winner=record["name"], score=record["score"],
                            parameter_training_frames_known=False,
                            limits=LIMITS, evaluation=record["evaluation"], full=record["full"],
                            independent_split=bool(held))
    doc["session_dir"] = str(raw)
    doc.setdefault("processor","session_parameter")
    return doc


def select_session(raw, out, board, parameter, *, cfg=None, rejected_input=None):
    cfg = sc.RUN if cfg is None else cfg
    clocks = sc.load_calibration_frame_utc(raw)
    stride = int(cfg["view_stride"])
    wanted = sc.stereo_detection_frames(clocks, stride, sc.tpose_window_video_frames(out, clocks))
    corners, size, _ = sc.load_or_detect_corners(raw, out, board, wanted, len(clocks), stride,
                                               workers=sc._step02_workers())
    # Use the same off-stride sample for every candidate; never mix it into the fit.
    spare = [i for i in range(2, len(clocks), 4) if i not in wanted]
    indices = np.linspace(0, len(spare)-1, min(48, len(spare)), dtype=int)
    probe = None
    if len(indices) >= LIMITS["views"]:
        detected, dims, _ = sc._parallel_raw_corners(
            raw, board, {spare[i] for i in indices}, len(clocks), sc._step02_workers(), allow_empty=True)
        probe = detected, dims
    doc = choose(raw, out, board, corners, size, parameter, cfg=cfg, probe=probe, rejected_input=rejected_input)
    return sc._save_stereo_document(
        doc, out, slam_settings_id=cfg["slam_settings_id"],
        slam_settings_dir=sc.resolve_slam_settings_dir(out,cfg["slam_settings_dir"]),
        slam_new_width=cfg["slam_new_width"], slam_new_height=cfg["slam_new_height"], slam_fps=cfg["slam_fps"])
