#!/usr/bin/env python3
"""双目标定自检：标定前缀棋盘指标，外加整流极线可视化。

标定前缀是采集时站在已知规格棋盘前的那段。本步不重解内外参，只用已经
写入的 ``stereo_calibration.json``（含专业包）去投影这段角点。标签套错时
重投影和极线会一起变差。

指标（``checks.calibration_prefix``）：

* ``stereo_rms_px``：左眼 PnP 定板姿，右眼由冻结的 ``R``、``T`` 推出，两眼
  重投影 RMS（像素）。
* ``dy_median_px`` / ``dy_p95_px``：整流后同名角点 ``|dy|`` 的中位数与 p95。
* ``board_metric_scale``：双目三角化的棋盘尺寸 / 实际尺寸，检查米制尺度。
* ``corner_coverage``：鱼眼画面 3×3 格子里，角点实际落到的格数。

另外仍输出左右拼接水平线与红绿叠加图。只依赖标定 JSON、角点缓存和
``stereo.mkv``，排在双目标定之后、与 ``camera_calibration`` 并行。

直接运行::

    python -m data.data_process.stereo_calibration_selfcheck
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_WORKSPACE = Path(__file__).resolve().parent.parent.parent
if str(_WORKSPACE) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE))

from data.data_process import config
from data.data_process.camera_calibration import BoardSpec
from data.data_process.hand_eye_layout import physical_left_half
from data.data_process.frames_synced import load_frames_synced
from data.data_process.stereo_calibration import (
    MAX_RECTIFIED_DY_P95_PX,
    MIN_EPIPOLAR_VIEWS,
    _CORNERS_CACHE_NAME,
    _corners_from_cache,
    _parallel_raw_corners,
    _step02_workers,
    build_rectification_maps,
    ensure_stereo_corners_cache,
    load_calibration_frame_utc,
    load_or_detect_corners,
    rectified_corner_dy,
)
from session_config import capture_session_dir, processed_session_dir
from slam_pipeline.orb_slam3_pipeline.compatibility import (
    LEGACY_XZ_PROFILE,
    legacy_xz_enabled as orb_legacy_xz_enabled,
    require_stereo_compatibility,
)

# 冻结内外参投到本场标定前缀上的重投影 RMS 上限。专业包在实验室里重解时大约 0.2px；
# 这里不重解，1px 与极线 p95 同一量级，套错标签会明显超过。
MAX_STEREO_RMS_PX = 1.0
MAX_BOARD_METRIC_SCALE_ERROR = 0.05
# 实验室 QC 要求棋盘中心盖住 3×3 里至少 7 格。单次站立前缀通常只在画面中央，
# 这个数只写进报告，不参与 passed。
LAB_MIN_GRID_CELLS = 7
COVERAGE_GRID = 3


class CalibrationPrefixQaError(RuntimeError):
    """标定前缀指标判定未通过，下游不应使用这份双目标定。"""

RUN = dict(
    session_dir=capture_session_dir(),
    output_dir=processed_session_dir(),
    enabled=True,
    calibration_name=config.STEREO_CALIBRATION_JSON_NAME,
    video_name=config.SESSION_STEREO_VIDEO_NAME,
    report_name=config.STEREO_CALIBRATION_SELFCHECK_JSON_NAME,
    image_dir_name=config.STEREO_CALIBRATION_SELFCHECK_DIR_NAME,
    epipolar_sample_count=4,
    epipolar_line_step_px=40,
)


def _json_default(value: Any) -> Any:
    """numpy / Path JSON 回退。"""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value))


def pick_epipolar_frame_indices(
    frame_count: int,
    prefix_frames: int,
    *,
    sample_count: int = 4,
) -> list[int]:
    """在标定前缀和正式段里均匀抽几帧。

    @param frame_count - ``stereo.mkv`` 解码帧数
    @param prefix_frames - 连续标定前缀长度
    @param sample_count - 最多抽几帧，至少 1
    @returns 升序、去重的解码序号
    """
    count = max(int(frame_count), 0)
    if count <= 0:
        raise ValueError("stereo.mkv 没有可读帧")
    prefix = min(max(int(prefix_frames), 0), count)
    formal = max(count - prefix, 0)
    wanted = max(int(sample_count), 1)
    candidates: list[float] = []
    if prefix > 0:
        candidates.append(0.12 * (prefix - 1))
    if formal > 0:
        start = float(prefix)
        span = float(max(formal - 1, 0))
        fractions = (0.02, 0.33, 0.80) if wanted >= 4 else (0.33,)
        candidates.extend(start + span * float(item) for item in fractions)
    if not candidates:
        candidates.append(0.0)
    indices = [min(max(int(round(item)), 0), count - 1) for item in candidates]
    unique = sorted(dict.fromkeys(indices))
    if len(unique) > wanted:
        unique = unique[:wanted]
    while len(unique) < min(wanted, count):
        extra = min(unique[-1] + max(count // max(wanted, 1), 1), count - 1)
        if extra in unique:
            break
        unique.append(extra)
    return unique


def rectify_stereo_pair(
    packed_bgr: np.ndarray,
    left_half: int,
    map_left: tuple[np.ndarray, np.ndarray],
    map_right: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """拆并排双目并 remap 到整流针孔。

    @param packed_bgr - ``stereo.mkv`` 一帧，左右半幅拼接
    @param left_half - 物理左眼所在半幅，0 或 1
    @param map_left - 左眼 ``(map_x, map_y)``
    @param map_right - 右眼 ``(map_x, map_y)``
    @returns ``(rect_left, rect_right)`` BGR
    """
    if packed_bgr.ndim != 3 or packed_bgr.shape[1] % 2:
        raise ValueError(f"期望并排双目彩色帧，实际 {packed_bgr.shape}")
    middle = packed_bgr.shape[1] // 2
    halves = (packed_bgr[:, :middle], packed_bgr[:, middle:])
    half = int(left_half)
    if half not in (0, 1):
        raise ValueError(f"left_half 必须是 0 或 1，得到 {left_half}")
    left = cv2.remap(halves[half], map_left[0], map_left[1], cv2.INTER_LINEAR)
    right = cv2.remap(halves[1 - half], map_right[0], map_right[1], cv2.INTER_LINEAR)
    return np.ascontiguousarray(left), np.ascontiguousarray(right)


def stitch_with_epipolar_lines(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    *,
    step_px: int = 40,
) -> np.ndarray:
    """左右拼接并画贯穿全宽的水平线。

    @param left_bgr - 整流左目
    @param right_bgr - 整流右目
    @param step_px - 水平线间距
    @returns 拼接后的 BGR
    """
    if left_bgr.shape != right_bgr.shape:
        raise ValueError(f"左右尺寸不同 {left_bgr.shape} vs {right_bgr.shape}")
    height, width = left_bgr.shape[:2]
    canvas = np.concatenate([left_bgr, right_bgr], axis=1)
    gap = max(int(step_px), 8)
    for row in range(gap // 2, height, gap):
        color = (0, 255, 0) if (row // gap) % 2 == 0 else (0, 200, 255)
        cv2.line(canvas, (0, row), (width * 2 - 1, row), color, 1, cv2.LINE_AA)
    cv2.line(canvas, (width, 0), (width, height - 1), (0, 0, 255), 1, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "L rectified", (12, 28), font, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        canvas, "R rectified", (width + 12, 28), font, 0.8, (0, 255, 255), 2, cv2.LINE_AA
    )
    return canvas


def red_green_overlay(left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:
    """左目灰度进红色通道，右目进绿色通道（B=0）。

    @param left_bgr - 整流左目
    @param right_bgr - 整流右目
    @returns BGR 叠图；重合偏黄，水平视差呈红绿边
    """
    if left_bgr.shape != right_bgr.shape:
        raise ValueError(f"左右尺寸不同 {left_bgr.shape} vs {right_bgr.shape}")
    left = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    right = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.merge((np.zeros_like(left), right, left))


def _caption(image: np.ndarray, text: str) -> np.ndarray:
    """在左下角叠一行英文说明。"""
    canvas = image.copy()
    cv2.putText(
        canvas,
        text,
        (12, canvas.shape[0] - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _read_frame(capture: cv2.VideoCapture, index: int) -> np.ndarray:
    """按解码序号读一帧；mjpeg 寻址偏差大时顺序 grab。

    @param capture - 已打开的 VideoCapture
    @param index - 0-based 解码序号
    @returns BGR 帧
    """
    capture.set(cv2.CAP_PROP_POS_FRAMES, float(index))
    ok, frame = capture.read()
    got = int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
    if ok and abs(got - int(index)) <= 8:
        return frame
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
    current = 0
    frame = None
    while current <= int(index):
        ok, frame = capture.read()
        if not ok:
            break
        if current == int(index):
            return frame
        current += 1
    raise RuntimeError(f"读不到 stereo.mkv 第 {index} 帧")


def _write_png(path: Path, image: np.ndarray) -> str:
    """写 PNG，失败则报错。

    @param path - 输出路径
    @param image - BGR
    @returns 文件名
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"写图失败 {path}")
    return path.name


def _contact_sheet(images: list[np.ndarray], scale: float = 0.5) -> np.ndarray:
    """把若干同宽图缩小后纵向拼起来。"""
    if not images:
        raise ValueError("contact sheet 没有图")
    thumbs = [
        cv2.resize(
            item,
            (max(int(item.shape[1] * scale), 1), max(int(item.shape[0] * scale), 1)),
            interpolation=cv2.INTER_AREA,
        )
        for item in images
    ]
    width = max(item.shape[1] for item in thumbs)
    padded = [
        np.pad(item, ((0, 0), (0, width - item.shape[1]), (0, 0))) for item in thumbs
    ]
    return np.concatenate(padded, axis=0)


def run_epipolar_visual_check(
    session_dir: Path,
    output_dir: Path,
    document: dict[str, Any],
    *,
    video_name: str,
    image_dir: Path,
    sample_count: int,
    line_step_px: int,
) -> dict[str, Any]:
    """抽帧输出极线拼接图与红绿叠图。

    @param session_dir - 原始采集目录
    @param output_dir - processed session
    @param document - ``stereo_calibration.json``
    @param video_name - 并排双目文件名
    @param image_dir - 图片输出目录
    @param sample_count - 抽帧数
    @param line_step_px - 水平线间距
    @returns 写入 ``checks.epipolar`` 的诊断
    """
    video_path = Path(session_dir) / video_name
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    slam = document.get("slam") or {}
    layout = document.get("eye_layout") or {}
    left_half = int(slam.get("left_half", layout.get("left_half", 0)))
    map_left, map_right, _, _, _, baseline = build_rectification_maps(document)
    _, prefix = load_frames_synced(session_dir)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开 {video_path}")
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        indices = pick_epipolar_frame_indices(
            frame_count, int(prefix), sample_count=int(sample_count)
        )
        side_by_side: list[str] = []
        anaglyphs: list[str] = []
        side_images: list[np.ndarray] = []
        anaglyph_images: list[np.ndarray] = []
        image_dir.mkdir(parents=True, exist_ok=True)
        for index in indices:
            packed = _read_frame(capture, index)
            left, right = rectify_stereo_pair(packed, left_half, map_left, map_right)
            stitched = stitch_with_epipolar_lines(left, right, step_px=int(line_step_px))
            overlay = red_green_overlay(left, right)
            label = f"frame {index}  left_half={left_half}  {left.shape[1]}x{left.shape[0]}"
            stitched = _caption(stitched, label)
            overlay = _caption(
                overlay, f"frame {index}  L=red  R=green  left_half={left_half}"
            )
            side_name = _write_png(image_dir / f"epipolar_frame_{index:05d}.png", stitched)
            ana_name = _write_png(image_dir / f"anaglyph_rg_frame_{index:05d}.png", overlay)
            side_by_side.append(side_name)
            anaglyphs.append(ana_name)
            side_images.append(stitched)
            anaglyph_images.append(overlay)
            print(f"[stereo-selfcheck] 极线帧 {index} → {side_name} / {ana_name}", flush=True)
    finally:
        capture.release()
    contact = _write_png(image_dir / "epipolar_contact_sheet.png", _contact_sheet(side_images))
    ana_contact = _write_png(
        image_dir / "anaglyph_rg_contact_sheet.png", _contact_sheet(anaglyph_images)
    )
    try:
        rel_dir = str(image_dir.relative_to(output_dir))
    except ValueError:
        rel_dir = str(image_dir)
    return {
        "applied": True,
        "left_half": int(left_half),
        "baseline_m": float(baseline),
        "rectified_size": [int(side_images[0].shape[1] // 2), int(side_images[0].shape[0])],
        "calibration_prefix_frames": int(prefix),
        "video_frame_count": int(frame_count),
        "video_frames": [int(item) for item in indices],
        "image_dir": rel_dir,
        "side_by_side_png": side_by_side,
        "anaglyph_png": anaglyphs,
        "contact_sheet_png": contact,
        "anaglyph_contact_sheet_png": ana_contact,
    }


def corner_grid_coverage(
    points_xy: np.ndarray,
    image_size: tuple[int, int],
    *,
    grid: int = COVERAGE_GRID,
) -> int:
    """统计角点落在画面几格里。

    把鱼眼半幅切成 ``grid×grid``。一格只要有一个角点就算被覆盖。

    @param points_xy - 像素坐标，``[N,2]`` 或 ``[N,1,2]``
    @param image_size - ``(width, height)``
    @param grid - 每边的格数
    @returns 被占格数，0 到 ``grid*grid``
    """
    width, height = (int(image_size[0]), int(image_size[1]))
    if width <= 0 or height <= 0:
        raise ValueError(f"image_size 必须为正，得到 {image_size}")
    cells = max(int(grid), 1)
    xy = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    if xy.size == 0:
        return 0
    col = np.clip(np.floor(xy[:, 0] / float(width) * cells).astype(np.int32), 0, cells - 1)
    row = np.clip(np.floor(xy[:, 1] / float(height) * cells).astype(np.int32), 0, cells - 1)
    return int(len(set(zip(row.tolist(), col.tolist()))))


def stereo_reprojection_rms(
    document: dict[str, Any],
    left_corners: dict[int, np.ndarray],
    right_corners: dict[int, np.ndarray],
    frames: list[int],
    board: BoardSpec,
) -> dict[str, float]:
    """用冻结的 K、D、R、T 计算标定前缀的双目重投影 RMS。

    每一帧只在左眼上解 PnP。右眼位姿由 ``p_right = R @ p_left + t`` 推出，
    不再单独拟合。因此套错的专业包或左右眼标签会直接抬高右眼残差。

    @param document - ``stereo_calibration.json``
    @param left_corners - 物理左眼角点
    @param right_corners - 物理右眼角点
    @param frames - 左右都检出的帧
    @param board - 与角点检测相同的板规格
    @returns ``stereo_rms_px`` 以及左右眼分开的 RMS、实际用上的视角数
    """
    object_points = np.asarray(board.object_points(), dtype=np.float64).reshape(-1, 1, 3)
    expected = int(object_points.shape[0])
    intrinsics = document["intrinsics"]
    cameras = {
        side: (
            np.asarray(intrinsics[side]["camera_matrix"], dtype=np.float64),
            np.asarray(intrinsics[side]["distortion"], dtype=np.float64).reshape(-1, 1),
        )
        for side in ("left", "right")
    }
    rotation = np.asarray(document["extrinsics"]["rotation"], dtype=np.float64).reshape(3, 3)
    translation = np.asarray(document["extrinsics"]["translation_m"], dtype=np.float64).reshape(3, 1)
    per_eye: dict[str, list[np.ndarray]] = {"left": [], "right": []}
    used = 0
    for index in frames:
        observed = {
            "left": np.asarray(left_corners[index], dtype=np.float64).reshape(-1, 1, 2),
            "right": np.asarray(right_corners[index], dtype=np.float64).reshape(-1, 1, 2),
        }
        if observed["left"].shape[0] != expected or observed["right"].shape[0] != expected:
            raise CalibrationPrefixQaError(
                f"帧 {index} 角点数 L{observed['left'].shape[0]} / R{observed['right'].shape[0]}，"
                f"与板规格 {board.inner_cols}×{board.inner_rows}={expected} 不一致"
            )
        try:
            ok, rvec, tvec = cv2.fisheye.solvePnP(
                object_points,
                observed["left"],
                cameras["left"][0],
                cameras["left"][1],
            )
        except cv2.error:
            continue
        if not ok:
            continue
        rotation_left, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
        translation_left = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
        rotation_right = rotation @ rotation_left
        translation_right = rotation @ translation_left + translation
        rvec_right, _ = cv2.Rodrigues(rotation_right)
        projected = {
            "left": cv2.fisheye.projectPoints(
                object_points, rvec, translation_left, cameras["left"][0], cameras["left"][1]
            )[0],
            "right": cv2.fisheye.projectPoints(
                object_points, rvec_right, translation_right, cameras["right"][0], cameras["right"][1]
            )[0],
        }
        for side in ("left", "right"):
            residual = projected[side].reshape(-1, 2) - observed[side].reshape(-1, 2)
            per_eye[side].append(residual.reshape(-1))
        used += 1
    if used == 0:
        raise CalibrationPrefixQaError("标定前缀没有任何一帧能用冻结内参解出棋盘位姿")
    stacked = {
        side: np.concatenate(chunks) for side, chunks in per_eye.items() if chunks
    }
    both = np.concatenate([stacked["left"], stacked["right"]])
    return {
        "stereo_rms_px": float(np.sqrt(np.mean(both ** 2))),
        "left_rms_px": float(np.sqrt(np.mean(stacked["left"] ** 2))),
        "right_rms_px": float(np.sqrt(np.mean(stacked["right"] ** 2))),
        "views": float(used),
    }


def stereo_board_metric_scale(
    document: dict[str, Any],
    left_corners: dict[int, np.ndarray],
    right_corners: dict[int, np.ndarray],
    frames: list[int],
    board: BoardSpec,
) -> dict[str, Any]:
    """Compare triangulated board size with its measured dimensions.

    Epipolar alignment cannot detect an incorrect baseline or a horizontal
    disparity bias. A similarity fit over the whole grid avoids the noise bias
    of measuring individual triangulated edges. No camera motion is required.
    """
    reference = np.asarray(board.object_points(), dtype=np.float64).reshape(-1, 3)
    rotation = np.asarray(document["extrinsics"]["rotation"], dtype=np.float64)
    translation = np.asarray(document["extrinsics"]["translation_m"], dtype=np.float64).reshape(3)
    projections = (np.eye(3, 4), np.column_stack((rotation, translation)))
    scales: list[float] = []
    for frame in frames:
        rays = []
        for side, table in (("left", left_corners), ("right", right_corners)):
            eye = document["intrinsics"][side]
            rays.append(cv2.fisheye.undistortPoints(
                np.asarray(table[frame], dtype=np.float64).reshape(1, -1, 2),
                np.asarray(eye["camera_matrix"], dtype=np.float64),
                np.asarray(eye["distortion"], dtype=np.float64),
            ).reshape(-1, 2))
        if any(len(ray) != len(reference) for ray in rays):
            raise CalibrationPrefixQaError(f"帧 {frame} 角点数与棋盘规格不一致")
        hom = cv2.triangulatePoints(*projections, rays[0].T, rays[1].T)
        with np.errstate(divide="ignore", invalid="ignore"):
            points = (hom[:3] / hom[3]).T
        right_points = points @ rotation.T + translation
        valid = (np.isfinite(points).all(axis=1) & (points[:, 2] > 0)
                 & (right_points[:, 2] > 0))
        if valid.sum() < max(6, int(np.ceil(.9 * len(reference)))):
            continue
        source = reference[valid] - reference[valid].mean(axis=0)
        target = points[valid] - points[valid].mean(axis=0)
        singular_values = np.linalg.svd(source.T @ target, compute_uv=False)
        scales.append(float(singular_values.sum() / np.square(source).sum()))
    if not scales:
        return {"views": 0, "scale_p50": None}
    p05, median, p95 = np.percentile(scales, (5, 50, 95))
    return {
        "views": len(scales), "scale_p05": float(p05), "scale_p50": float(median),
        "scale_p95": float(p95), "relative_error": abs(float(median) - 1.),
        "expected_square_size_m": float(board.square_size_m),
        "reconstructed_square_size_m": float(median * board.square_size_m),
    }


def validate_board_geometry(document: dict, board: BoardSpec) -> tuple[int, float]:
    """Reject conflicting transforms before scoring or generating SLAM settings."""
    half = physical_left_half(document)
    extr = document["extrinsics"]
    pair = np.asarray(extr["T_right_left"], dtype=float)
    baseline = float(extr["baseline_m"])
    if (pair.shape != (4, 4) or not np.isfinite(pair).all()
            or not np.allclose(pair[3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(pair[:3, :3].T @ pair[:3, :3], np.eye(3), atol=1e-6)
            or np.linalg.det(pair[:3, :3]) <= 0 or not np.isfinite(baseline) or baseline <= 0
            or not np.isclose(np.linalg.norm(pair[:3, 3]), baseline, atol=1e-6, rtol=0)
            or not np.allclose(pair[:3, :3], extr["rotation"], atol=1e-6, rtol=0)
            or not np.allclose(pair[:3, 3], extr["translation_m"], atol=1e-6, rtol=0)):
        raise ValueError("基线与双目 R/T 不一致")
    if "T_c1_c2_orbslam3" in extr and not np.allclose(
            np.linalg.inv(pair), extr["T_c1_c2_orbslam3"], atol=1e-6, rtol=0):
        raise ValueError("双目正反变换不一致")
    if not np.isfinite(board.square_size_m) or board.square_size_m <= 0:
        raise ValueError("缺少有效棋盘格长")
    pattern = ("inner_cols", "inner_rows", "square_size_m")
    if document.get("board") and any(document["board"][k] != getattr(board, k) for k in pattern):
        raise ValueError("标定使用的棋盘规格与采集记录冲突")
    return half, baseline


def verify_board_baseline(session_dir: Path, output_dir: Path, document: dict,
                          board: BoardSpec, *, fitted: dict | None = None) -> dict:
    """Check the geometry used by SLAM against the recording's measured grid.

    An old Parameter may not identify its training frames. Only label samples
    held out when we know the full set of views used by this run's eye fits.
    """
    source = "parameter" if fitted is None else "calibrated"
    half, baseline = validate_board_geometry(document, board)
    count = len(load_calibration_frame_utc(session_dir))
    used = set(fitted[0]) | set(fitted[1]) if fitted is not None else set()
    candidates = [i for i in range(2, count, 4) if i not in used]
    # Probe up to 48 off-stride frames, without adding them to the fitting cache.
    indices = np.linspace(0, len(candidates) - 1, min(48, len(candidates)), dtype=int)
    sample = {candidates[i] for i in indices}
    kind = "held_out" if fitted is not None else "session_sample"
    metric = {"views": 0}
    frames = []

    def measure(corners, size):
        if tuple(document["image_size"]) != tuple(size):
            raise ValueError("标定与视频单眼尺寸不一致")
        left, right = corners[half], corners[1 - half]
        common = sorted(left.keys() & right.keys())
        return common, stereo_board_metric_scale(document, left, right, common, board)

    if len(sample) >= MIN_EPIPOLAR_VIEWS:
        observed, size, _ = _parallel_raw_corners(
            session_dir, board, sample, count, _step02_workers(), allow_empty=True)
        frames, metric = measure(observed, size)
    probe_views = metric["views"]
    if probe_views < MIN_EPIPOLAR_VIEWS:
        # Preserve the original Step 03 minimum when the extra frames lack a board.
        kind = "calibration_prefix"
        if fitted is None:
            fitted, size, _ = load_or_detect_corners(
                session_dir, output_dir, board, set(range(0, count, 4)), count, 4,
                workers=_step02_workers())
        else:
            size = document["image_size"]
        frames, metric = measure(fitted, size)
    error = metric.get("relative_error", float("inf"))
    passed = bool(metric["views"] >= MIN_EPIPOLAR_VIEWS and np.isfinite(error)
                  and error <= MAX_BOARD_METRIC_SCALE_ERROR + 1e-12)
    result = dict(source=source, baseline_m=baseline, validation=kind, probe_views=probe_views,
                  common_frames=frames, board_metric_scale=metric, passed=passed,
                  max_relative_error=MAX_BOARD_METRIC_SCALE_ERROR, min_views=MIN_EPIPOLAR_VIEWS)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"baseline_{source}_check.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[stereo] {source} {baseline*1000:.3f} mm, {kind}, "
          f"views={metric['views']}, board error={error:.2%}, passed={passed}", flush=True)
    if not passed:
        raise ValueError(f"棋盘米制尺度未通过，见 {path}")
    return result


def calibration_prefix_failure(
    metrics: dict[str, Any], *, enforce_metric_scale: bool = True,
) -> str | None:
    """重投影、极线与已知棋盘的米制尺度都必须通过。

    3×3 覆盖只记录，不在这里判失败。人站在板前时棋盘通常只占画面中央。

    @param metrics - ``run_calibration_prefix_qa`` 的返回值
    @param enforce_metric_scale - 旧 ORB 复现时，有限的尺度偏差只记录，不中止。
    @returns 失败原因；通过时为 ``None``
    """
    reasons: list[str] = []
    views = int(metrics["views"])
    if views < int(MIN_EPIPOLAR_VIEWS):
        reasons.append(f"共同视角 {views} < {int(MIN_EPIPOLAR_VIEWS)}")
    pnp_views = int(metrics.get("pnp_views", views))
    if pnp_views < MIN_EPIPOLAR_VIEWS:
        reasons.append(f"有效棋盘 PnP 视角 {pnp_views} < {MIN_EPIPOLAR_VIEWS}")
    rms = float(metrics["stereo_rms_px"])
    if not np.isfinite(rms) or rms > float(MAX_STEREO_RMS_PX):
        reasons.append(
            f"stereo RMS={rms:.3f}px > {float(MAX_STEREO_RMS_PX):.1f}px"
            f"（左 {float(metrics['left_rms_px']):.3f} / 右 {float(metrics['right_rms_px']):.3f}）"
        )
    p95 = float(metrics["dy_p95_px"])
    if not np.isfinite(p95) or p95 > float(MAX_RECTIFIED_DY_P95_PX):
        reasons.append(
            f"|dy| p95={p95:.3f}px > {float(MAX_RECTIFIED_DY_P95_PX):.1f}px"
            f"（median {float(metrics['dy_median_px']):.3f}，"
            f"signed median {float(metrics['dy_signed_median_px']):+.3f}）"
        )
    disparity = metrics.get("disparity_p50_px")
    if disparity is not None and (not np.isfinite(float(disparity)) or float(disparity) <= 0):
        reasons.append(f"整流视差中位 {float(disparity):.3f}px 必须为正；请复核左右眼顺序与基线方向")
    metric = metrics.get("board_metric_scale")
    if metric is not None:
        if int(metric["views"]) < int(MIN_EPIPOLAR_VIEWS):
            reasons.append(f"有效棋盘三角化视角 {metric['views']} < {MIN_EPIPOLAR_VIEWS}")
        elif (not np.isfinite(float(metric["relative_error"]))
              or (enforce_metric_scale
                  and float(metric["relative_error"]) > MAX_BOARD_METRIC_SCALE_ERROR + 1e-12)):
            reasons.append(
                f"棋盘米制尺度 {metric['scale_p50']:.4f}：实测格长 "
                f"{metric['expected_square_size_m'] * 1000:.2f} mm 被重建为 "
                f"{metric['reconstructed_square_size_m'] * 1000:.2f} mm，"
                f"偏差超过 {MAX_BOARD_METRIC_SCALE_ERROR * 100:.0f}%；"
                "请复核棋盘尺寸及 K/D/R/T 和光心基线"
            )
    if not reasons:
        return None
    return "标定前缀 QA 未通过：" + "；".join(reasons)


def calibration_prefix_metrics(
    document: dict[str, Any],
    left_corners: dict[int, np.ndarray],
    right_corners: dict[int, np.ndarray],
    frames: list[int],
    board: BoardSpec,
) -> dict[str, Any]:
    """共享标定选择与独立自检的几何指标和通过标准。"""
    reprojection = stereo_reprojection_rms(document, left_corners, right_corners, frames, board)
    epipolar = rectified_corner_dy(document, left_corners, right_corners, frames)
    vertical = epipolar["epipolar_error_px"]
    return {
        "stereo_rms_px": float(reprojection["stereo_rms_px"]),
        "left_rms_px": float(reprojection["left_rms_px"]),
        "right_rms_px": float(reprojection["right_rms_px"]),
        "board_metric_scale": stereo_board_metric_scale(
            document, left_corners, right_corners, frames, board
        ),
        "dy_median_px": float(vertical["median"]),
        "dy_p95_px": float(vertical["p95"]),
        "dy_signed_median_px": float(vertical["signed_median"]),
        "dy_signed_mean_px": float(vertical["signed_mean"]),
        "disparity_p50_px": float(epipolar["disparity_px"]["p50"]),
        "views": int(epipolar["views"]),
        "corners": int(epipolar["corners"]),
        "pnp_views": int(reprojection["views"]),
    }


def run_calibration_prefix_qa(
    session_dir: Path,
    output_dir: Path,
    document: dict[str, Any],
    *,
    view_stride: int = 4,
) -> dict[str, Any]:
    """用本场标定前缀棋盘给已写入的内外参打分。

    @param session_dir - 原始采集目录
    @param output_dir - processed 目录，读写 ``stereo_corners_cache.npz``
    @param document - ``stereo_calibration.json``
    @param view_stride - 角点缓存抽帧间隔，与双目标定一致
    @returns 四项指标、左右覆盖和 ``passed``
    """
    ensure_stereo_corners_cache(session_dir, output_dir, view_stride=int(view_stride))
    corners, image_size, _flipped = _corners_from_cache(
        np.load(output_dir / _CORNERS_CACHE_NAME)
    )
    calib_size = tuple(int(item) for item in document["image_size"])
    if tuple(image_size) != calib_size:
        raise CalibrationPrefixQaError(
            f"角点图尺寸 {image_size} 与 stereo_calibration.json 的 {calib_size} 不一致"
        )
    layout = document.get("eye_layout") or {}
    slam = document.get("slam") or {}
    left_half = int(slam.get("left_half", layout["left_half"]))
    if left_half not in (0, 1):
        raise CalibrationPrefixQaError(f"left_half 必须是 0 或 1，得到 {left_half}")
    left = corners[left_half]
    right = corners[1 - left_half]
    frames = sorted(set(left) & set(right))
    if not frames:
        raise CalibrationPrefixQaError("标定段没有左右共同棋盘视角，无法做标定前缀 QA")
    board = BoardSpec()
    metrics = calibration_prefix_metrics(document, left, right, frames, board)
    left_points = np.concatenate([np.asarray(left[index]).reshape(-1, 2) for index in frames])
    right_points = np.concatenate([np.asarray(right[index]).reshape(-1, 2) for index in frames])
    left_cells = corner_grid_coverage(left_points, calib_size)
    right_cells = corner_grid_coverage(right_points, calib_size)
    cells_total = int(COVERAGE_GRID * COVERAGE_GRID)
    metrics.update({
        "corner_coverage": {
            "grid": f"{COVERAGE_GRID}x{COVERAGE_GRID}",
            "left_cells": int(left_cells),
            "right_cells": int(right_cells),
            "min_cells": int(min(left_cells, right_cells)),
            "cells_total": cells_total,
            "lab_min_cells": int(LAB_MIN_GRID_CELLS),
            "meets_lab_coverage": bool(min(left_cells, right_cells) >= int(LAB_MIN_GRID_CELLS)),
        },
        "board": {
            "inner_cols": int(board.inner_cols),
            "inner_rows": int(board.inner_rows),
            "square_size_m": float(board.square_size_m),
        },
        "thresholds": {
            "max_stereo_rms_px": float(MAX_STEREO_RMS_PX),
            "max_dy_p95_px": float(MAX_RECTIFIED_DY_P95_PX),
            "max_board_metric_scale_error": MAX_BOARD_METRIC_SCALE_ERROR,
            "min_views": int(MIN_EPIPOLAR_VIEWS),
        },
    })
    metrics["passed"] = calibration_prefix_failure(metrics) is None
    return metrics


def run_selfcheck(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """跑标定前缀 QA 和整流极线可视化，并写 JSON。

    指标未通过时报告和极线图都已经落盘，然后抛 ``CalibrationPrefixQaError``。

    @param cfg - 覆盖 ``RUN``
    @returns 诊断字典
    """
    settings = dict(RUN if cfg is None else {**RUN, **cfg})
    output_dir = Path(settings["output_dir"])
    session_dir = Path(settings["session_dir"])
    report_path = output_dir / str(settings.get("report_name") or config.STEREO_CALIBRATION_SELFCHECK_JSON_NAME)
    image_dir = output_dir / str(
        settings.get("image_dir_name") or config.STEREO_CALIBRATION_SELFCHECK_DIR_NAME
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "processor": "data.data_process.stereo_calibration_selfcheck",
        "applied": False,
        "checks": {},
    }
    if not bool(settings.get("enabled", True)):
        report["reason"] = "enabled=False"
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )
        print("[stereo-selfcheck] enabled=False，跳过", flush=True)
        return report

    calib_path = output_dir / str(settings.get("calibration_name") or config.STEREO_CALIBRATION_JSON_NAME)
    if not calib_path.is_file():
        raise FileNotFoundError(
            f"{calib_path} 不存在；请先运行 python -m data.data_process.stereo_calibration"
        )
    document = json.loads(calib_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"{calib_path} 必须是 JSON 对象")
    legacy = orb_legacy_xz_enabled()
    if legacy:
        require_stereo_compatibility(document)

    report["checks"]["calibration_prefix"] = run_calibration_prefix_qa(
        session_dir,
        output_dir,
        document,
        view_stride=int(settings.get("view_stride", 4)),
    )
    report["checks"]["epipolar"] = run_epipolar_visual_check(
        session_dir,
        output_dir,
        document,
        video_name=str(settings.get("video_name") or config.SESSION_STEREO_VIDEO_NAME),
        image_dir=image_dir,
        sample_count=int(settings.get("epipolar_sample_count", 4)),
        line_step_px=int(settings.get("epipolar_line_step_px", 40)),
    )
    report["applied"] = True
    prefix = report["checks"]["calibration_prefix"]
    coverage = prefix["corner_coverage"]
    report["passed"] = bool(prefix["passed"])
    reason = calibration_prefix_failure(prefix, enforce_metric_scale=not legacy)
    if legacy:
        # Preserve the current QA verdict while using the historical blocking policy.
        report.update(
            compatibility_profile=LEGACY_XZ_PROFILE,
            acceptance_policy="legacy_xz_metric_scale_diagnostic",
            accepted=reason is None,
            quality_failure=calibration_prefix_failure(prefix),
            blocking_failure=reason,
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )
    if not legacy:
        from data.data_process.stereo_scale_log import log_scale
        log_scale(session_dir.name, "Step03", "独立自检", full=prefix, limit=MAX_BOARD_METRIC_SCALE_ERROR)
    print(
        "[stereo-selfcheck] "
        f"stereo RMS={prefix['stereo_rms_px']:.3f}px  "
        f"dy median={prefix['dy_median_px']:.3f}px  "
        f"dy p95={prefix['dy_p95_px']:.3f}px  "
        f"board metric scale={prefix['board_metric_scale']['scale_p50']}  "
        f"corner coverage={coverage['min_cells']}/{coverage['cells_total']}"
        f"（L{coverage['left_cells']} R{coverage['right_cells']}）  "
        f"passed={prefix['passed']}",
        flush=True,
    )
    print(f"[stereo-selfcheck] 报告 → {report_path}", flush=True)
    if legacy and reason is None and not report["passed"]:
        print(
            "[stereo-selfcheck] legacy-xz: accepted=True; board metric scale "
            "remains a failed quality check, retained for historical XZ reproduction",
            flush=True,
        )
    if reason is not None:
        raise CalibrationPrefixQaError(reason + f"。报告已写入 {report_path}")
    return report


def main() -> None:
    """按本文件 ``RUN`` 做双目标定自检。"""
    run_selfcheck()


if __name__ == "__main__":
    main()
