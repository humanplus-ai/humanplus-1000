"""用 ORB-SLAM3 原生双目或视觉惯性模式跑 ``stereo.mkv``。

走 ORB-SLAM3 **原生双目**通路（不是 EgoLocate 的 ``SLAM.track_with_tp``）：

* 尺度来自 ``stereo_calibration.py`` 标出的基线，是真实米制，不需要用
  TransPose 轨迹去对齐 Sim3；
* auto 对有独立核验配置的 session 使用 IMU_STEREO，否则使用 STEREO。
  纯视觉对照可设置 EGOGARMENT_ORB_SENSOR=stereo。

处理链路：

1. 按 ``frames_synced.csv`` 自动把连续标定前缀和正式段送进同一张 map；独立标定布局
   才只取正式段，时间轴用曝光中点 UTC；
2. 每帧拆并排双目（**左半幅是物理右眼**，见 ``stereo_calibration.py``），各自 resize
   到 yaml 里声明的输入尺寸；
3. Python 侧先按同一份 Kannala-Brandt 映射完成去畸变与行对齐，再喂
   ``SLAM.track_stereo``；ORB-SLAM3 配置为 ``Rectified``，因此不再重复校正；
4. 落盘逐帧位姿（``slam_trajectory.pt``）、TUM 轨迹、稀疏地图点。

数值防护（长序列）：

* C++ ``libslam.so`` 把 Sophus ENSURE 改成非致命；非法 ``Tcw`` → LOST + ResetActiveMap；
* wrapper / 本脚本再拦一层 NaN，并定期写 checkpoint；
* 纯双目进程异常退出时从 checkpoint 续跑，并拼接重启的 Atlas 子图；
* VI 保留原生地图；不连通的地图按独立局部段输出，跨图变换仅是下游坐标约定。

改文件顶部 ``RUN`` 后直接运行::

    python -m slam_pipeline.orb_slam3_pipeline.slam_stereo
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import torch

_WORKSPACE = Path(__file__).resolve().parents[2]
if str(_WORKSPACE) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE))

from data.data_process import config, hand_rectification
from data.data_process.frames_synced import (
    load_frames_synced,
    os_environ_include_prefix,
)
from data.data_process.stereo_calibration import build_rectification_maps
from slam_pipeline.orb_slam3_pipeline.prefetch import prefetch_pairs
from session_config import capture_session_dir, processed_session_dir
from slam_pipeline.orb_slam3_pipeline.compatibility import (
    legacy_xz_enabled, require_stereo_compatibility, stereo_geometry_signature,
)
from slam_pipeline.orb_slam3_pipeline.vi_slam_settings import resolve_vi_profile, emit_vi_slam_settings
from slam_pipeline.orb_slam3_pipeline.vi_imu_stream import IMUFrameStream, load_imu_for_slam

RUN = dict(
    session_dir=capture_session_dir(),
    output_dir=processed_session_dir(),
    settings_id=6,
    max_frames=0,
    frame_stride=1,
    show_viewer=False,
    progress_every=200,
    include_calibration_prefix="auto",
    checkpoint_every=200,
    isolate_track_process=True,
    max_restarts=32,
)

_VIDEO_NAME = "stereo.mkv"
_STEREO_CALIBRATION_NAME = "stereo_calibration.json"
_RESULT_DIR = "orbslam3"
_TRAJECTORY_NAME = f"{_RESULT_DIR}/slam_trajectory.pt"
_CHECKPOINT_NAME = f"{_RESULT_DIR}/slam_trajectory_checkpoint.pt"
_TRAJECTORY_TUM_NAME = f"{_RESULT_DIR}/slam_trajectory_tum.txt"
_KEYFRAMES_TUM_NAME = f"{_RESULT_DIR}/slam_keyframes_tum.txt"
_MAP_POINTS_NAME = f"{_RESULT_DIR}/slam_map_points.txt"
_MAP_POINTS_DETAIL_NAME = f"{_RESULT_DIR}/slam_map_points_detail.txt"
_KEYFRAME_TABLE_NAME = f"{_RESULT_DIR}/slam_keyframe_table.txt"
_METADATA_NAME = f"{_RESULT_DIR}/slam_metadata.json"
_WORKER_CONFIG_NAME = f"{_RESULT_DIR}/_slam_worker_config.json"
_NATIVE_FRAMES_NAME = f"{_RESULT_DIR}/slam_native_frames.txt"
_TELEMETRY_NAME = f"{_RESULT_DIR}/slam_tracking_diagnostics.csv"

_TRACKING_STATE_NAMES = {
    -1: "SYSTEM_NOT_READY",
    0: "NO_IMAGES_YET",
    1: "NOT_INITIALIZED",
    2: "OK",
    3: "RECENTLY_LOST",
    4: "LOST",
    5: "OK_KLT",
}
_TRACKING_STATE_OK = 2
_TRACKING_STATE_LOST = 4

_ENV_WORKER = "EGOGARMENT_ORB_SLAM_WORKER"
_ENV_START_OFFSET = "EGOGARMENT_ORB_START_OFFSET"
_ENV_WORKER_CONFIG = "EGOGARMENT_ORB_WORKER_CONFIG"


def require_current_native_library(slam_dir: Path) -> None:
    """Prevent running a copied/stale binary against the current wrapper."""
    library = slam_dir / "lib/libslam.so"
    if not library.is_file():
        raise FileNotFoundError(f"Missing ORB library: {library}")
    sources = [*slam_dir.glob("src/*.*"), *slam_dir.glob("include/**/*.h"),
               *slam_dir.glob("Thirdparty/Sophus/sophus/*.hpp")]
    if any(source.stat().st_mtime > library.stat().st_mtime + 1 for source in sources):
        raise RuntimeError("ORB libslam.so is older than its sources; run cmake --build ORB_SLAM3/build --target slam -j 2")
    dynamic = subprocess.run(["readelf", "-d", str(library)], check=True,
                             capture_output=True, text=True).stdout
    runpath = [line for line in dynamic.splitlines() if "RUNPATH" in line or "RPATH" in line]
    if any("FGP-EgoLocate" in line for line in runpath):
        raise RuntimeError("ORB library links the FGP-EgoLocate build; rebuild ORB_SLAM3/build before tracking")


def load_formal_frames(
    session_dir: Path,
    *,
    include_calibration_prefix: bool | str = "auto",
) -> tuple[list[int], np.ndarray]:
    """取将送进 SLAM / 导出的视频帧号与曝光中点 UTC。

    按 ``include_calibration_prefix`` / ``EGOGARMENT_INCLUDE_CALIBRATION_PREFIX``
    决定是否纳入连续标定前缀。
    """
    records, count = load_frames_synced(session_dir)
    include_value = include_calibration_prefix
    env_include = os_environ_include_prefix()
    if env_include != "auto":
        include_value = env_include == "true"
    include = resolve_calibration_prefix(include_value, count)
    selected = records if include else records[count:]
    if not selected:
        raise ValueError(f"{session_dir} 里没有可用帧")
    if include and count <= 0:
        raise ValueError(f"{session_dir} 没有标定前缀，include_calibration_prefix 无效")
    indices = [int(item["video_frame_index"]) for item in selected]
    utc = np.asarray([item["utc_ns"] for item in selected], dtype=np.int64)
    if indices != list(range(indices[0], indices[0] + len(indices))):
        raise ValueError("帧号不连续，无法与视频解码顺序对应")
    return indices, utc


def resolve_calibration_prefix(value: bool | str, calibration_count: int) -> bool:
    """把 auto/true/false 解析为是否纳入连续标定前缀。"""
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized == "auto":
        return int(calibration_count) > 0
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise ValueError(
        f"include_calibration_prefix 必须是 auto/true/false 或 bool，实际为 {value!r}"
    )


def load_stereo_layout(output_dir: Path) -> dict[str, Any]:
    """读 stereo_calibration.json（含 slam 段）。"""
    path = output_dir / _STEREO_CALIBRATION_NAME
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} 不存在；先跑 python -m data.data_process.stereo_calibration"
        )
    document = json.loads(path.read_text(encoding="utf-8"))
    if "slam" not in document:
        raise ValueError(f"{path} 缺少 slam 段，请用当前版本的 stereo_calibration 重跑")
    require_stereo_compatibility(document)
    disparity = document.get("rectification", {}).get("disparity_px", {}).get("p50")
    if not legacy_xz_enabled() and disparity is not None and (
            not np.isfinite(float(disparity)) or float(disparity) <= 0):
        raise ValueError('Rectified stereo requires positive left-minus-right disparity; '
                         'rerun --from stereo_calibration to correct eye order before tracking')
    return document


def iterate_stereo_pairs(
    video_path: Path,
    first_index: int,
    count: int,
    left_half: int,
    map_left: tuple[np.ndarray, np.ndarray],
    map_right: tuple[np.ndarray, np.ndarray],
    frame_stride: int,
    start_offset: int = 0,
    hand_cache=None,
    hand_tail_frames: int = 0,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """顺序解码视频，产出左右眼图像对。"""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")
    index = 0
    writer = None
    if hand_cache and not start_offset and frame_stride == 1 and hand_rectification.enabled():
        output, cal, rows = hand_cache
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if (rows and np.isfinite(fps) and fps > 0 and left_half == cal["eye_layout"]["left_half"]
                    and first_index <= rows[0]["video_frame_index"]
                    and hand_tail_frames >= 0
                    and first_index + count + hand_tail_frames == rows[-1]["video_frame_index"] + 1):
                # Only a confirmed VI coverage trim may extend the cache beyond tracking.
                writer = hand_rectification.HandClipWriter(output, video_path, cal, rows, left_half, fps)
        except Exception as exc:
            print(f"[slam] optional hand clip cache unavailable: {exc}", flush=True)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            offset = index - first_index
            index += 1
            if offset < max(int(start_offset), 0):
                continue
            if offset >= count:
                # The video can outlast the IMU. Rectify only the real left-eye
                # images here. Never yield a pose pair or consume any IMU sample.
                if writer is None or offset >= count + hand_tail_frames or writer.aborted:
                    break
                try:
                    w, h = cal["image_size"]
                    if frame.shape != (h, 2 * w, 3):
                        raise ValueError(f"unexpected tail shape {frame.shape}")
                    x = left_half * w
                    image = cv2.remap(frame[:, x:x+w], *map_left, cv2.INTER_LINEAR)
                    writer.submit(index - 1, image, None)
                except (ValueError, MemoryError, cv2.error) as exc:
                    writer.aborted = True
                    print(f"[slam] optional hand tail skipped: {exc}", flush=True)
                if offset + 1 == count + hand_tail_frames:
                    break
                continue
            if offset % frame_stride:
                continue
            if frame.ndim != 3 or frame.shape[1] % 2:
                raise ValueError(f"期望并排双目彩色帧，实际 {frame.shape}")
            middle = frame.shape[1] // 2
            halves = (frame[:, :middle], frame[:, middle:])
            left = cv2.remap(halves[left_half], map_left[0], map_left[1], cv2.INTER_LINEAR)
            right = cv2.remap(
                halves[1 - left_half], map_right[0], map_right[1], cv2.INTER_LINEAR
            )
            if writer is not None:
                if (middle, frame.shape[0]) != tuple(cal["image_size"]):
                    writer.aborted = True
                writer.submit(index - 1, left, right)
            yield offset, np.ascontiguousarray(left), np.ascontiguousarray(right)
    finally:
        capture.release()
        if writer is not None:
            writer.close()


def _sanitize_pose(pose: torch.Tensor, state: int) -> tuple[np.ndarray, int]:
    """非法位姿改成单位阵并标 LOST。"""
    matrix = pose.detach().cpu().to(dtype=torch.float64)
    if not bool(torch.isfinite(matrix).all()):
        return np.eye(4, dtype=np.float64), _TRACKING_STATE_LOST
    return matrix.numpy(), int(state)


def _load_checkpoint(path: Path) -> dict[str, Any] | None:
    """读已有 checkpoint。"""
    if not path.is_file():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def _save_checkpoint(
    path: Path,
    *,
    offsets: list[int],
    utc: np.ndarray,
    seconds: np.ndarray,
    poses_tcw: list[np.ndarray],
    states: list[int],
    inliers: list[int],
    start_offset: int,
    complete: bool,
) -> None:
    """落盘中间轨迹。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not offsets:
        return
    index = np.asarray(offsets, dtype=np.int64)
    world_camera = np.stack([np.linalg.inv(item) for item in poses_tcw])
    torch.save(
        {
            "video_frame_offset": torch.tensor(offsets, dtype=torch.int64),
            "utc_ns": torch.tensor(utc[index], dtype=torch.int64),
            "time_s": torch.tensor(seconds[index], dtype=torch.float64),
            "camera_world": torch.tensor(world_camera, dtype=torch.float64),
            "tracking_state": torch.tensor(states, dtype=torch.int64),
            "inliers": torch.tensor(inliers, dtype=torch.int64),
            "checkpoint_meta": {
                "start_offset": int(start_offset),
                "last_offset": int(offsets[-1]),
                "frames": int(len(offsets)),
                "complete": bool(complete),
            },
        },
        path,
    )


def _merge_checkpoint_lists(
    existing: dict[str, Any] | None,
    *,
    offsets: list[int],
    poses_tcw: list[np.ndarray],
    states: list[int],
    inliers: list[int],
) -> tuple[list[int], list[np.ndarray], list[int], list[int]]:
    """把本段接到已有 checkpoint 后（按 offset 去重）。"""
    if existing is None or "video_frame_offset" not in existing:
        return offsets, poses_tcw, states, inliers
    prev_offsets = existing["video_frame_offset"].numpy().astype(np.int64).tolist()
    prev_cw = existing["camera_world"].numpy().astype(np.float64)
    prev_states = existing["tracking_state"].numpy().astype(np.int64).tolist()
    prev_inliers = existing["inliers"].numpy().astype(np.int64).tolist()
    prev_tcw = [np.linalg.inv(prev_cw[i]) for i in range(len(prev_offsets))]
    seen = set(prev_offsets)
    out_o, out_p, out_s, out_i = list(prev_offsets), list(prev_tcw), list(prev_states), list(prev_inliers)
    for offset, pose, state, matched in zip(offsets, poses_tcw, states, inliers):
        if offset in seen:
            continue
        seen.add(offset)
        out_o.append(int(offset))
        out_p.append(pose)
        out_s.append(int(state))
        out_i.append(int(matched))
    return out_o, out_p, out_s, out_i


def merge_final_frame_poses(
    trajectory_path: Path,
    keyframe_table_path: Path,
    input_time: np.ndarray,
    online_world_camera: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Use shutdown poses and undo ORB's first-keyframe TUM normalization.

    The map/keyframe exports retain the Atlas world, whereas SaveTrajectoryTUM
    places its first keyframe at the origin. Their shared keyframe timestamps
    provide the constant transform between those frames.
    """
    from scipy.spatial.transform import Rotation

    raw = np.loadtxt(trajectory_path, ndmin=2)
    table = np.loadtxt(keyframe_table_path, ndmin=2)
    if raw.shape[1] != 8 or table.shape[1] != 10 or not len(raw) or not len(table):
        raise ValueError("Invalid final ORB trajectory or keyframe table")
    if not np.isfinite(raw).all() or not np.isfinite(table).all():
        raise ValueError("Non-finite final ORB geometry")
    _, unique = np.unique(raw[:, 0], return_index=True)
    raw = raw[np.sort(unique)]
    if np.any(np.diff(raw[:, 0]) <= 0):
        raise ValueError("Final ORB timestamps must increase")
    poses = np.repeat(np.eye(4)[None], len(raw), axis=0)
    poses[:, :3, :3] = Rotation.from_quat(raw[:, 4:8]).as_matrix()
    poses[:, :3, 3] = raw[:, 1:4]
    def nearest(times, query):
        right = np.clip(np.searchsorted(times, query), 0, len(times) - 1)
        left = np.maximum(right - 1, 0)
        return np.where(abs(times[left] - query) <= abs(times[right] - query), left, right)

    row = nearest(raw[:, 0], table[:, 2])
    keep = abs(raw[row, 0] - table[:, 2]) <= 2e-6
    if not keep.any():
        raise ValueError("Cannot register final TUM poses to the exported map")
    keyframes = np.repeat(np.eye(4)[None], int(keep.sum()), axis=0)
    keyframes[:, :3, :3] = Rotation.from_quat(table[keep, 6:10]).as_matrix()
    keyframes[:, :3, 3] = table[keep, 3:6]
    registrations = keyframes @ np.linalg.inv(poses[row[keep]])
    registration = registrations[0]
    errors = np.linalg.inv(registration)[None] @ registrations
    if (np.max(np.linalg.norm(errors[:, :3, 3], axis=1)) > 0.01
            or np.max(Rotation.from_matrix(errors[:, :3, :3]).magnitude()) > np.radians(1.0)):
        raise ValueError("Final frames and map keyframes have inconsistent geometry")
    source = nearest(np.asarray(input_time), raw[:, 0])
    if np.max(abs(np.asarray(input_time)[source] - raw[:, 0])) > 2e-6:
        raise ValueError("Final ORB trajectory does not match input timestamps")
    updated = np.array(online_world_camera, copy=True)
    updated[source] = registration[None] @ poses
    print(f"[slam] 采用关机优化位姿 {len(source)}/{len(updated)} 帧，已对齐最终地图坐标", flush=True)
    return updated, len(source)


def merge_native_frame_poses(path: Path, input_time: np.ndarray,
                             online_world_camera: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Keep the native final pose and map ID of each matched exposure."""
    from scipy.spatial.transform import Rotation

    raw = np.loadtxt(path, ndmin=2)
    if not len(raw) or raw.shape[1] != 9 or not np.isfinite(raw).all():
        raise ValueError('Invalid final native VI trajectory')
    stamps, first, counts = np.unique(raw[:, 0], return_index=True, return_counts=True)
    for stamp in stamps[counts > 1]:
        copies = raw[raw[:, 0] == stamp]
        if not np.array_equal(copies, np.broadcast_to(copies[0], copies.shape)):
            raise ValueError('Conflicting native poses at one timestamp')
    raw = raw[np.sort(first)]
    if np.any(np.diff(raw[:, 0]) <= 0) or np.any(raw[:, 1] < 0) or np.any(raw[:, 1] != raw[:, 1].astype(int)):
        raise ValueError('Invalid native trajectory time or map IDs')
    right = np.clip(np.searchsorted(input_time, raw[:, 0]), 0, len(input_time)-1)
    left = np.maximum(right-1, 0)
    indices = np.where(abs(input_time[left]-raw[:, 0]) < abs(input_time[right]-raw[:, 0]), left, right)
    if np.max(abs(input_time[indices]-raw[:, 0])) > 2e-6 or len(np.unique(indices)) != len(indices):
        raise ValueError('Native trajectory does not match camera input timestamps')
    if not np.allclose(np.linalg.norm(raw[:, 5:9], axis=1), 1., atol=1e-4):
        raise ValueError('Invalid native trajectory quaternion')
    final = np.array(online_world_camera, copy=True)
    final[indices] = np.eye(4)
    final[indices, :3, :3] = Rotation.from_quat(raw[:, 5:9]).as_matrix()
    final[indices, :3, 3] = raw[:, 2:5]
    map_ids = np.full(len(input_time), -1, dtype=np.int64)
    map_ids[indices] = raw[:, 1].astype(np.int64)
    return final, map_ids, len(indices)


def native_segments(poses, states, labels):
    groups = np.unique(labels[labels >= 0])
    valid = np.flatnonzero((states == _TRACKING_STATE_OK) & (labels >= 0))
    if not len(valid):
        raise RuntimeError('Native VI has no usable final poses')
    if len(groups) == 1:
        return poses, dict(policy='native_final_single_map', n_resets=0, map_transforms={}, used_map_id=True)
    changes = np.flatnonzero(np.diff(labels[valid])) + 1
    transforms = {int(labels[valid[0]]): np.eye(4)}
    for index in changes:
        previous, current = valid[index-1:index+1]
        group = int(labels[current])
        if group not in transforms:
            anchor = transforms[int(labels[previous])] @ poses[previous]
            transforms[group] = anchor @ np.linalg.inv(poses[current])
    aligned = poses.copy()
    for group, transform in transforms.items():
        selected = labels == group
        aligned[selected] = transform @ poses[selected]
    if not np.isfinite(aligned[valid]).all():
        raise ValueError('Non-finite native map transform')
    def max_jump(path):
        return float(np.linalg.norm(np.diff(path[valid, :3, 3], axis=0), axis=1).max(initial=0.))
    return aligned, dict(policy='native_final_segmented', global_registration=False,
                         bridge='first_valid_pose_to_previous_valid_pose', used_map_id=True,
                         n_resets=len(changes), reset_frames=valid[changes].tolist(), map_transforms=transforms,
                         max_ok_jump_m_before=max_jump(poses), max_ok_jump_m_after=max_jump(aligned))


def _write_final_products(
    *,
    session_dir: Path,
    output_dir: Path,
    document: dict[str, Any],
    layout: dict[str, Any],
    input_size: tuple[int, int],
    left_half: int,
    include_calib: bool,
    calibration_count: int,
    indices: list[int],
    count: int,
    frame_stride: int,
    utc: np.ndarray,
    seconds: np.ndarray,
    offsets: list[int],
    poses_tcw: list[np.ndarray],
    states: list[int],
    inliers: list[int],
    elapsed: float,
    slam_cls: Any | None,
    restarts: int,
    vi_profile: dict | None = None,
    imu_audit: dict | None = None,
    diagnostics: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """写最终轨迹 / 地图点 / metadata。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    legacy = legacy_xz_enabled()
    point_count = 0
    if slam_cls is not None:
        # Stop mapping/loop closure before exporting any geometry. The native
        # frame exporter resolves poses through the final reference keyframes.
        if vi_profile is not None:
            slam_cls.shutdown_and_save_native_trajectory(
                frames_path=str(output_dir / _NATIVE_FRAMES_NAME),
                keyframes_path=str(output_dir / _KEYFRAMES_TUM_NAME),
            )
        elif not legacy:
            slam_cls.shutdown_and_save_trajectory(
                frames_path=str(output_dir / _TRAJECTORY_TUM_NAME),
                keyframes_path=str(output_dir / _KEYFRAMES_TUM_NAME),
            )
        map_points_path = output_dir / _MAP_POINTS_NAME
        map_points_path.parent.mkdir(parents=True, exist_ok=True)
        point_count = int(slam_cls.save_map_points_raw(str(map_points_path)))
        print(f"[slam] 稀疏地图点 {point_count} 个 -> {map_points_path}", flush=True)
        map_detail_path = output_dir / _MAP_POINTS_DETAIL_NAME
        keyframe_table_path = output_dir / _KEYFRAME_TABLE_NAME
        map_detail_path.parent.mkdir(parents=True, exist_ok=True)
        keyframe_table_path.parent.mkdir(parents=True, exist_ok=True)
        detail_count = int(
            slam_cls.save_map_for_reconstruction(str(map_detail_path), str(keyframe_table_path))
        )
        print(
            f"[slam] 带属性地图点 {detail_count} 个 -> {map_detail_path}"
            f"（关键帧表 -> {keyframe_table_path}）",
            flush=True,
        )
        if legacy:
            slam_cls.shutdown_and_save_trajectory(
                frames_path=str(output_dir / _TRAJECTORY_TUM_NAME),
                keyframes_path=str(output_dir / _KEYFRAMES_TUM_NAME),
            )

    if not offsets:
        raise RuntimeError("没有任何跟踪结果可落盘")

    world_camera = np.stack([np.linalg.inv(item) for item in poses_tcw])
    state_array = np.asarray(states, dtype=np.int64)
    time_s = np.asarray(seconds, dtype=np.float64)[np.asarray(offsets, dtype=np.int64)]
    optimized_frames = 0
    frame_map_id = None
    if vi_profile is not None:
        world_camera, frame_map_id, optimized_frames = merge_native_frame_poses(
            output_dir / _NATIVE_FRAMES_NAME, time_s, world_camera,
        )
        state_array[frame_map_id < 0] = _TRACKING_STATE_LOST
        if diagnostics is None or not bool(np.asarray(diagnostics)[-1, 1:4].all()):
            raise RuntimeError('Native VI did not finish IMU initialization and BA2; diagnostics retained')
    elif slam_cls is not None and not legacy:
        world_camera, optimized_frames = merge_final_frame_poses(
            output_dir / _TRAJECTORY_TUM_NAME,
            output_dir / _KEYFRAME_TABLE_NAME,
            time_s, world_camera,
        )
    from slam_pipeline.orb_atlas_stitch import (
        serialize_atlas_stitch_stats,
        stitch_atlas_camera_world,
        try_load_trajectory_map_id,
        write_tum_camera_world,
    )

    if vi_profile is None:
        frame_map_id = try_load_trajectory_map_id(output_dir, time_s)
        world_camera, stitch_stats = stitch_atlas_camera_world(
            world_camera, state_array, time_s, map_id=frame_map_id)
    else:
        world_camera, stitch_stats = native_segments(world_camera, state_array, frame_map_id)
        if stitch_stats['policy'] == 'native_final_segmented':
            warning = dict(code='disconnected_native_maps', global_registration=False,
                           resets=stitch_stats['n_resets'])
            vi_profile = dict(vi_profile, validation_warnings=[*vi_profile.get('validation_warnings', []), warning])
    stitch_stats = serialize_atlas_stitch_stats(stitch_stats)
    if int(stitch_stats["n_resets"]) > 0:
        print(
            f"[slam] Atlas 拼接 {stitch_stats['n_resets']} 段从原点重启的子地图："
            f"OK 最大跳变 {stitch_stats['max_ok_jump_m_before']:.2f} m → "
            f"{stitch_stats['max_ok_jump_m_after']:.2f} m"
            f"（map_id={'yes' if frame_map_id is not None else 'no'}）",
            flush=True,
        )
    tracked = state_array == _TRACKING_STATE_OK
    pose_source = (
        "legacy_online_tracking" if legacy
        else "shutdown_reference_keyframes" if optimized_frames else "online_checkpoint"
    )
    positions = world_camera[:, :3, 3]
    travelled = (
        float(np.linalg.norm(np.diff(positions[tracked], axis=0), axis=1).sum())
        if int(tracked.sum()) > 1
        else 0.0
    )
    if stitch_stats.get('policy') == 'native_final_segmented':
        edges = tracked[1:] & tracked[:-1] & (frame_map_id[1:] == frame_map_id[:-1])
        travelled = float(np.linalg.norm(np.diff(positions, axis=0)[edges], axis=1).sum())
    torch.save(
        {
            "video_frame_offset": torch.tensor(offsets, dtype=torch.int64),
            "utc_ns": torch.tensor(utc[np.asarray(offsets, dtype=np.int64)], dtype=torch.int64),
            "time_s": torch.tensor(seconds[np.asarray(offsets, dtype=np.int64)], dtype=torch.float64),
            "camera_world": torch.tensor(world_camera, dtype=torch.float64),
            "tracking_state": torch.tensor(state_array),
            "inliers": torch.tensor(inliers, dtype=torch.int64),
            "atlas_stitch": stitch_stats,
            "pose_source": pose_source,
            "optimized_frames": optimized_frames,
            **({'map_id': torch.tensor(frame_map_id),
                'native_diagnostics': torch.tensor(np.asarray(diagnostics), dtype=torch.float64)}
               if vi_profile is not None else {}),
        },
        output_dir / _TRAJECTORY_NAME,
    )
    print(f"[slam] wrote {output_dir / _TRAJECTORY_NAME}", flush=True)
    # Re-express the final optimized poses in the same map frame as the dense
    # keyframes, then apply Atlas stitching once for every downstream consumer.
    write_tum_camera_world(output_dir / _TRAJECTORY_TUM_NAME, time_s, world_camera)
    print(f"[slam] wrote {output_dir / _TRAJECTORY_TUM_NAME}（Atlas 拼接后）", flush=True)

    metadata = {
        "schema_version": 2,
        "processor": "slam_pipeline.orb_slam3_pipeline.slam_stereo",
        "legacy_xz": legacy,
        "compatibility_profile": (document.get("calibration_source") or {}).get("compatibility_profile"),
        "stereo_geometry_signature": stereo_geometry_signature(document),
        "session_dir": str(session_dir),
        "sensor": "ORB_SLAM3 IMU_STEREO" if vi_profile is not None else "ORB_SLAM3 STEREO",
        "vi": ({**vi_profile, 'input_audit': imu_audit,
                 'initialization_policy': 'stereo_keep_map_on_low_motion_v1',
                 'diagnostics': _TELEMETRY_NAME,
                 'final_map_ids': np.unique(frame_map_id[frame_map_id >= 0]).tolist(),
                 'reset_calls': int(diagnostics[-1][11]),
                 'new_map_calls': int(diagnostics[-1][12]),
                 'final_gyro_bias_rad_s': diagnostics[-1][4:7].tolist(),
                 'final_acc_bias_m_s2': diagnostics[-1][7:10].tolist()}
               if vi_profile is not None else None),
        "settings": str(layout.get("settings_path", "")),
        "input_size": [input_size[0], input_size[1]],
        "left_half": left_half,
        "baseline_m": document["extrinsics"]["baseline_m"],
        "include_calibration_prefix": include_calib,
        "calibration_prefix_frames": int(calibration_count),
        "frames": {
            "formal_segment": len(indices),
            "requested": count,
            "tracked": int(tracked.sum()),
            "written": int(len(offsets)),
            "stride": int(frame_stride),
        },
        "tracking_state_histogram": {
            _TRACKING_STATE_NAMES.get(int(v), str(int(v))): int(np.count_nonzero(state_array == v))
            for v in np.unique(state_array)
        },
        "inliers": {
            "median": float(np.median(inliers)) if inliers else 0.0,
            "p05": float(np.percentile(inliers, 5)) if inliers else 0.0,
        },
        "map_points": int(point_count),
        "trajectory": {
            "pose_source": pose_source,
            "optimized_frames": optimized_frames,
            "travelled_m": travelled,
            "extent_m": np.ptp(positions[tracked], axis=0).tolist() if tracked.any() else None,
        },
        "runtime_minutes": elapsed / 60.0,
        "nan_guard": {"restarts": int(restarts), "checkpoint": _CHECKPOINT_NAME},
        "atlas_stitch": stitch_stats,
    }
    metadata_path = output_dir / _METADATA_NAME
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metadata["tracking_state_histogram"], ensure_ascii=False))
    extent = metadata["trajectory"]["extent_m"]
    print(
        f"[slam] 跟踪成功 {metadata['frames']['tracked']}/{len(offsets)} 帧，"
        f"轨迹长 {travelled:.2f} m，范围 "
        f"{np.round(extent, 2).tolist() if extent is not None else None} m"
        f"（restarts={restarts}）",
        flush=True,
    )
    return metadata


def run_slam_track_segment(
    session_dir: Path,
    output_dir: Path,
    *,
    settings_id: int,
    max_frames: int,
    frame_stride: int,
    show_viewer: bool,
    progress_every: int,
    include_calibration_prefix: bool | str = "auto",
    checkpoint_every: int = 200,
    start_offset: int = 0,
    finalize: bool = True,
    restarts: int = 0,
    sensor: str | None = None,
    vi_profile_path: Path | None = None,
    vi_translation: str | None = None,
) -> dict[str, Any]:
    """从 start_offset 起跟踪一段；可选最终落盘。"""
    document = load_stereo_layout(output_dir)
    layout = document["slam"]
    from data.data_process.hand_eye_layout import physical_left_half
    left_half = physical_left_half(document)
    input_size = (int(layout["input_size"][0]), int(layout["input_size"][1]))
    map_left, map_right, _, _, _, _ = build_rectification_maps(document)

    sync_rows, calibration_count = load_frames_synced(session_dir)
    include_calib = resolve_calibration_prefix(include_calibration_prefix, calibration_count)
    indices, utc = load_formal_frames(session_dir, include_calibration_prefix=include_calib)
    count = len(indices) if max_frames <= 0 else min(len(indices), int(max_frames))
    seconds = (utc - utc[0]) / config.NANOSECONDS_PER_SECOND
    if sensor is not None and sensor != 'imu_stereo':
        raise ValueError('VI-only tracking requires imu_stereo')
    vi_profile = resolve_vi_profile(session_dir, document, sensor='imu_stereo',
                                    profile_path=vi_profile_path, translation=vi_translation)
    imu_stream = None
    requested_count = count
    if vi_profile is not None:
        if start_offset:
            raise RuntimeError('VI cannot resume inertial state from an online checkpoint; rerun from frame zero')
        imu_stream = IMUFrameStream(*load_imu_for_slam(
            session_dir, time_origin_utc_ns=int(utc[0]), time_offset_s=vi_profile['time_offset_s']),
            seconds[:count], frequency_hz=vi_profile['noise']['frequency_hz'])
        count = min(count, imu_stream.covered_frames)
        if imu_stream.warning:
            vi_profile = dict(vi_profile, validation_warnings=[*vi_profile.get('validation_warnings', []),
                                                               imu_stream.warning])
            print('[slam] IMU review:', imu_stream.warning, flush=True)
        settings_path = emit_vi_slam_settings(output_dir, settings_id=settings_id, profile=vi_profile)
        layout = {**layout, 'settings_path': str(settings_path)}
        print(f"[slam] IMU_STEREO: {vi_profile['translation_choice']} translation; "
              f"offset={vi_profile['time_offset_s']*1000:.3f} ms; "
              f"translation_verified={vi_profile.get('translation_verified', False)}, "
              f"noise_verified={vi_profile.get('noise_verified', False)}; "
              f"tail frames excluded={requested_count-count}", flush=True)
    else:
        raise ValueError('VI-only tracking requires a checked VI profile')
    checkpoint_path = output_dir / _CHECKPOINT_NAME
    existing = _load_checkpoint(checkpoint_path) if start_offset > 0 else None

    print(
        f"[slam] {'全段(含标定前缀)' if include_calib else '正式段'} "
        f"{len(indices)} 帧，本次跑 offset[{start_offset}, {count}) "
        f"（stride={frame_stride}）；左眼=half{left_half}，输入 {input_size[0]}x{input_size[1]}",
        flush=True,
    )

    slam_dir = _WORKSPACE / "ORB_SLAM3"
    require_current_native_library(slam_dir)
    if str(slam_dir) not in sys.path:
        sys.path.insert(0, str(slam_dir))
    from wrapper import SLAM

    settings_path = Path(str(layout.get("settings_path") or ""))
    if settings_path.is_file():
        settings_dir = settings_path.parent
        settings_id = int(settings_path.stem)
    else:
        settings_dir = slam_dir / "CameraSettings"
        settings_id = int(settings_id)
    SLAM.set_resource_paths(
        vocab=str(slam_dir / "Vocabulary" / "ORBvoc.txt"),
        settings_dir=str(settings_dir) + "/",
    )
    SLAM.init_imu_stereo(int(settings_id), show_viewer=bool(show_viewer))

    seconds = (utc - utc[0]) / config.NANOSECONDS_PER_SECOND
    offsets: list[int] = []
    poses: list[np.ndarray] = []
    states: list[int] = []
    inliers: list[int] = []
    diagnostics: list[np.ndarray] = []
    telemetry = (output_dir / _TELEMETRY_NAME).open('w', buffering=1)
    telemetry.write('frame,time_s,state,inliers,map_id,initialized,ba1,ba2,bgx,bgy,bgz,bax,bay,baz,keyframes,resets,map_creations\n')
    lost_hits = 0
    started = time.time()
    complete = False
    cycle_start = time.monotonic()
    pairs = prefetch_pairs(
        iterate_stereo_pairs(
            session_dir / _VIDEO_NAME,
            indices[0],
            count,
            left_half,
            map_left,
            map_right,
            frame_stride,
            start_offset=start_offset,
            hand_cache=(output_dir, document, sync_rows[calibration_count:]),
            hand_tail_frames=requested_count - count,
        )
    )
    try:
        for offset, left, right in pairs:
            pose, state, matched = SLAM.track_imu_stereo(
                left, right, float(seconds[offset]), imu_stream.take(float(seconds[offset])))
            diag = SLAM.get_tracking_diagnostics()
            diagnostics.append(diag)
            telemetry.write(','.join(map(str, [offset, seconds[offset], state, matched, *diag])) + '\n')
            pose_np, state = _sanitize_pose(pose, state)
            if state == _TRACKING_STATE_LOST:
                lost_hits += 1
            offsets.append(int(offset))
            poses.append(pose_np)
            states.append(int(state))
            inliers.append(int(matched))
            if checkpoint_every and len(offsets) % int(checkpoint_every) == 0:
                merged_o, merged_p, merged_s, merged_i = _merge_checkpoint_lists(
                    existing, offsets=offsets, poses_tcw=poses, states=states, inliers=inliers
                )
                _save_checkpoint(
                    checkpoint_path,
                    offsets=merged_o,
                    utc=utc,
                    seconds=seconds,
                    poses_tcw=merged_p,
                    states=merged_s,
                    inliers=merged_i,
                    start_offset=start_offset,
                    complete=False,
                )
                print(f"[slam] checkpoint {len(merged_o)} 帧 -> {checkpoint_path}", flush=True)
            if progress_every and len(offsets) % int(progress_every) == 0:
                elapsed = time.time() - started
                recent = np.asarray(states[-progress_every:])
                print(
                    f"[slam] {len(offsets)} 帧 ({len(offsets) / max(elapsed, 1e-6):.1f} fps) "
                    f"state={_TRACKING_STATE_NAMES.get(states[-1], states[-1])} "
                    f"inliers={inliers[-1]} 近 {progress_every} 帧 OK 率 "
                    f"{np.count_nonzero(recent == _TRACKING_STATE_OK) / len(recent) * 100:.0f}%"
                    f"{f' lost={lost_hits}' if lost_hits else ''}",
                    flush=True,
                )
            time.sleep(max(0., frame_stride / 30. - (time.monotonic() - cycle_start)))
            cycle_start = time.monotonic()
        complete = bool(offsets) and offsets[-1] == ((count - 1) // frame_stride) * frame_stride
        if not complete:
            raise RuntimeError('Stereo video ended before all requested frames were tracked')
    finally:
        pairs.close()
        telemetry.close()
        if offsets:
            merged_o, merged_p, merged_s, merged_i = _merge_checkpoint_lists(
                existing, offsets=offsets, poses_tcw=poses, states=states, inliers=inliers
            )
            _save_checkpoint(
                checkpoint_path,
                offsets=merged_o,
                utc=utc,
                seconds=seconds,
                poses_tcw=merged_p,
                states=merged_s,
                inliers=merged_i,
                start_offset=start_offset,
                complete=complete,
            )
            offsets, poses, states, inliers = merged_o, merged_p, merged_s, merged_i

    elapsed = time.time() - started
    print(
        f"[slam] 本段跟踪结束，累计 {len(offsets)} 帧，用时 {elapsed / 60:.1f} 分钟"
        f"{f'，lost 命中 {lost_hits}' if lost_hits else ''}",
        flush=True,
    )
    if not finalize:
        return {
            "complete": complete,
            "last_offset": int(offsets[-1]) if offsets else int(start_offset) - 1,
            "frames": len(offsets),
            "lost_hits": lost_hits,
        }
    return _write_final_products(
        session_dir=session_dir,
        output_dir=output_dir,
        document=document,
        layout=layout,
        input_size=input_size,
        left_half=left_half,
        include_calib=include_calib,
        calibration_count=calibration_count,
        indices=indices,
        count=count,
        frame_stride=frame_stride,
        utc=utc,
        seconds=seconds,
        offsets=offsets,
        poses_tcw=poses,
        states=states,
        inliers=inliers,
        elapsed=elapsed,
        slam_cls=SLAM,
        restarts=restarts,
        vi_profile=vi_profile,
        imu_audit=imu_stream.audit,
        diagnostics=diagnostics,
    )


def _finalize_from_checkpoint(
    *,
    session_dir: Path,
    output_dir: Path,
    include_calibration_prefix: bool | str,
    max_frames: int,
    frame_stride: int,
    restarts: int,
) -> dict[str, Any]:
    """Keep recovery data, but never publish online poses as final geometry."""
    ckpt = _load_checkpoint(output_dir / _CHECKPOINT_NAME)
    if ckpt is None:
        raise RuntimeError(f"缺少 checkpoint：{output_dir / _CHECKPOINT_NAME}")
    if not bool(ckpt.get("checkpoint_meta", {}).get("complete")):
        raise RuntimeError("ORB tracking did not finish; checkpoint retained for recovery, no final geometry published")
    # An online checkpoint cannot recover the reference-keyframe corrections.
    raise RuntimeError("ORB shutdown export is unavailable; online checkpoint retained, rerun SLAM for final optimized geometry")


def run_slam(
    session_dir: Path,
    output_dir: Path,
    *,
    settings_id: int,
    max_frames: int,
    frame_stride: int,
    show_viewer: bool,
    progress_every: int,
    include_calibration_prefix: bool | str = "auto",
    checkpoint_every: int = 200,
    isolate_track_process: bool = True,
    max_restarts: int = 32,
) -> dict[str, Any]:
    """跑一遍双目 SLAM；可选用子进程隔离并在 abort 后续跑。"""
    if frame_stride < 1:
        raise ValueError('frame_stride must be positive')
    vi_profile = resolve_vi_profile(session_dir, load_stereo_layout(output_dir), sensor='imu_stereo')
    checkpoint_path = output_dir / _CHECKPOINT_NAME
    if checkpoint_path.is_file():
        checkpoint_path.unlink()
        print(f"[slam] 清除旧 checkpoint {checkpoint_path}", flush=True)

    if not isolate_track_process:
        return run_slam_track_segment(
            session_dir,
            output_dir,
            settings_id=settings_id,
            max_frames=max_frames,
            frame_stride=frame_stride,
            show_viewer=show_viewer,
            progress_every=progress_every,
            include_calibration_prefix=include_calibration_prefix,
            checkpoint_every=checkpoint_every,
            start_offset=0,
            finalize=True,
            restarts=0,
        )

    worker_cfg = {
        "session_dir": str(session_dir),
        "output_dir": str(output_dir),
        "settings_id": int(settings_id),
        "max_frames": int(max_frames),
        "frame_stride": int(frame_stride),
        "show_viewer": bool(show_viewer),
        "progress_every": int(progress_every),
        "include_calibration_prefix": include_calibration_prefix,
        "checkpoint_every": int(checkpoint_every),
    }
    cfg_path = output_dir / _WORKER_CONFIG_NAME
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(worker_cfg, indent=2), encoding="utf-8")

    _, calibration_count = load_frames_synced(session_dir)
    include_calib = resolve_calibration_prefix(include_calibration_prefix, calibration_count)
    indices, _ = load_formal_frames(session_dir, include_calibration_prefix=include_calib)
    count = len(indices) if max_frames <= 0 else min(len(indices), int(max_frames))
    stride = max(int(frame_stride), 1)

    start_offset = 0
    restarts = 0
    while True:
        env = os.environ.copy()
        env[_ENV_WORKER] = "1"
        env[_ENV_START_OFFSET] = str(start_offset)
        env[_ENV_WORKER_CONFIG] = str(cfg_path)
        print(
            f"[slam] 启动子进程跟踪 start_offset={start_offset} "
            f"(restart={restarts}/{max_restarts})",
            flush=True,
        )
        completed = subprocess.run(
            [sys.executable, "-m", "slam_pipeline.orb_slam3_pipeline.slam_stereo"],
            cwd=str(_WORKSPACE),
            env=env,
            check=False,
        )
        ckpt = _load_checkpoint(checkpoint_path)
        last_offset = (
            int(ckpt["checkpoint_meta"]["last_offset"])
            if ckpt is not None
            else start_offset - stride
        )
        if completed.returncode == 0:
            print("[slam] 子进程正常结束", flush=True)
            if (output_dir / _TRAJECTORY_NAME).is_file() and (output_dir / _METADATA_NAME).is_file():
                return json.loads((output_dir / _METADATA_NAME).read_text(encoding="utf-8"))
            return _finalize_from_checkpoint(
                session_dir=session_dir,
                output_dir=output_dir,
                include_calibration_prefix=include_calibration_prefix,
                max_frames=max_frames,
                frame_stride=frame_stride,
                restarts=restarts,
            )

        print(
            f"[slam] 子进程异常退出 exit={completed.returncode}；"
            f"checkpoint 最后 offset={last_offset}",
            flush=True,
        )
        if vi_profile is not None:
            raise RuntimeError(f'Native VI worker failed (exit={completed.returncode}); '
                               'checkpoint/diagnostics retained, rerun from frame zero')
        next_offset = int(last_offset) + stride
        if next_offset <= start_offset:
            raise RuntimeError(
                f"ORB-SLAM3 在 offset≈{start_offset} 崩溃且 checkpoint 无进展 "
                f"(exit={completed.returncode})"
            )
        if next_offset >= count or restarts >= int(max_restarts):
            print("[slam] 用现有 checkpoint 落盘", flush=True)
            return _finalize_from_checkpoint(
                session_dir=session_dir,
                output_dir=output_dir,
                include_calibration_prefix=include_calibration_prefix,
                max_frames=max_frames,
                frame_stride=frame_stride,
                restarts=restarts + (0 if next_offset >= count else 1),
            )
        restarts += 1
        start_offset = next_offset


def _run_worker_main() -> int:
    """子进程入口。"""
    cfg = json.loads(Path(os.environ[_ENV_WORKER_CONFIG]).read_text(encoding="utf-8"))
    start_offset = int(os.environ.get(_ENV_START_OFFSET, "0"))
    run_slam_track_segment(
        Path(cfg["session_dir"]),
        Path(cfg["output_dir"]),
        settings_id=int(cfg["settings_id"]),
        max_frames=int(cfg["max_frames"]),
        frame_stride=int(cfg["frame_stride"]),
        show_viewer=bool(cfg["show_viewer"]),
        progress_every=int(cfg["progress_every"]),
        include_calibration_prefix=cfg.get("include_calibration_prefix", "auto"),
        checkpoint_every=int(cfg.get("checkpoint_every", 200)),
        start_offset=start_offset,
        finalize=(start_offset == 0),
        restarts=0,
    )
    return 0


def main() -> None:
    """按文件顶部 RUN 配置跑双目 SLAM。"""
    if os.environ.get(_ENV_WORKER) == "1":
        raise SystemExit(_run_worker_main())
    from session_pipeline_runtime import preview_overrides

    cfg = dict(RUN)
    cfg.update(preview_overrides("orb"))
    run_slam(
        Path(cfg["session_dir"]),
        Path(cfg["output_dir"]),
        settings_id=int(cfg["settings_id"]),
        max_frames=int(cfg["max_frames"]),
        frame_stride=int(cfg["frame_stride"]),
        show_viewer=bool(cfg["show_viewer"]),
        progress_every=int(cfg["progress_every"]),
        include_calibration_prefix=cfg.get("include_calibration_prefix", "auto"),
        checkpoint_every=int(cfg.get("checkpoint_every", 200)),
        isolate_track_process=bool(cfg.get("isolate_track_process", True)),
        max_restarts=int(cfg.get("max_restarts", 32)),
    )


if __name__ == "__main__":
    main()
