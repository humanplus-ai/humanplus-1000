"""从标定视频解双目内参与左右相机相对外参，并写出 ORB-SLAM3 的双目配置。

``camera_calibration.py`` 只标单眼内参与「相机 → SMPL root」外参，跑 SLAM 还缺
**左右相机之间**的相对位姿——它决定视差到深度的换算，也就是轨迹的真实尺度。

处理链路：

Step 02 优先复核本场 Parameter。缺失或不可信时只使用本场棋盘及实际格长标定，
不根据设备编号选择参数，也不将双目平移向量缩放到固定长度。

1. 在 ``calibration_stereo.mkv`` 的抽样帧上，对左右半幅各自检棋盘格内角点；
2. **判定哪半幅是物理左眼**：同一个点在右眼成像的 x 更小，所以视差符号能直接定
   左右。本批数据里画面**左半幅其实是右眼**，顺序填反会让立体校正错位；
3. 各眼独立解 Kannala-Brandt ``K``（``k1/k2``）；校正针孔 ``P.cy`` 跟随鱼眼主点，
   避免光心偏上时把上半幅拉塌；
4. ``cv2.stereoCalibrate`` 固定内参解相对位姿 ``R`` / ``T``；
5. **逐帧 PnP 独立复核**该相对位姿——两眼各自对同一块板解 PnP，两者之差就是
   左右相机的相对位姿，与第 4 步互为独立验证；
6. 写出 ``stereo_calibration.json`` 与 ORB-SLAM3 双目 ``*.yaml``；
7. 用本场标定段棋盘角点复核整流极线。``|dy|`` p95 超过 1 px 则报错退出，
   不把这份标定交给下游。

改文件顶部 ``RUN`` 后直接运行（不接受命令行参数）::

    python -m data.data_process.stereo_calibration
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# 支持在 IDE 中直接运行本文件，而不要求预先配置 PYTHONPATH。
_WORKSPACE = Path(__file__).resolve().parent.parent.parent
if str(_WORKSPACE) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE))

from data.data_process import camera_calibration, config
from data.data_process.camera_calibration import (
    BoardSpec,
    detect_corners,
    geodesic_deg,
    inverse_transform,
    load_calibration_frame_utc,
    load_tpose_window_utc,
    mean_rotation,
    transform,
)
from data.data_process.device_config import stereo_rig_for_device
from session_config import capture_session_dir, processed_session_dir
from slam_pipeline.compatibility import legacy_xz_enabled
from slam_pipeline.orb_slam3_pipeline.compatibility import (
    LEGACY_XZ_PROFILE,
    legacy_xz_enabled as orb_legacy_xz_enabled,
    require_stereo_compatibility,
)

# ---------------------------------------------------------------------------
# 运行配置：改这里，然后直接 python -m data.data_process.stereo_calibration
# ---------------------------------------------------------------------------
RUN = dict(
    session_dir=capture_session_dir(),
    output_dir=processed_session_dir(),
    # 抽帧间隔；棋盘只在标定段出现，间隔 4 大约给 300 个视角。
    view_stride=4,
    # 170° 镜头必须用 Kannala-Brandt；现有标定覆盖不足以约束高阶项，只解 k1/k2。
    radial_terms=2,
    lens_fov_deg=dict(horizontal=135.0, vertical=98.0, diagonal=175.0),
    # 预校正成普通 pinhole 双目。110° 留出边缘余量，并与 FoundationStereo 共用。
    rectified_horizontal_fov_deg=110.0,
    # 跳过标定，直接用已有的 stereo_calibration.json 重写 SLAM 配置。
    settings_only=False,
    # ORB-SLAM3 yaml 写到 processed session 的 orbslam3/；None 表示不写。
    slam_settings_id=6,
    slam_settings_dir=None,
    # 喂给 SLAM 的分辨率；0 表示原始 1920x1200。降采样能显著提速。
    slam_new_width=960,
    slam_new_height=600,
    slam_fps=30,
)

_STEREO_CALIBRATION_NAME = "stereo_calibration.json"
_CORNERS_CACHE_NAME = "stereo_corners_cache.npz"
# ORB-SLAM3 用它区分「近点」（双目可定深）与「远点」，单位是基线的倍数。
_STEREO_TH_DEPTH = 40.0
# 棋盘中位宽度低于该比例时，前缀视角不够约束 Kannala-Brandt 主点。
_MIN_BOARD_WIDTH_FRAC_FOR_INTRINSICS = 0.25
# 整流后同名角点垂直残差。与专业包 QC 的 ``rectified_vertical_p95_px <= 1`` 相同。
# 生产 960×600 上，对齐良好的场次约 0.2 px；整幅行错位会到数像素。
MAX_RECTIFIED_DY_P95_PX = 1.0
# 共同视角少于此数时 p95 不可信，同样拒绝继续。
MIN_EPIPOLAR_VIEWS = 12


class EpipolarSelfCheckError(RuntimeError):
    """标定段棋盘的整流垂直残差超过允许值，或视角不够无法判断。"""


def resolve_slam_settings_dir(output_dir: Path, configured: Path | str | None) -> Path:
    """
    解析 ORB-SLAM3 yaml 输出目录。

    Args:
        output_dir: processed session 目录。
        configured: ``RUN['slam_settings_dir']``；``None`` 表示写到
            ``output_dir / "orbslam3"``。

    Returns:
        实际写入 ``<id>.yaml`` 的目录。
    """
    if configured is None or str(configured).strip() in ("", "None"):
        return Path(output_dir) / "orbslam3"
    return Path(configured)


def tpose_window_video_frames(output_dir: Path, frame_utc: np.ndarray) -> set[int]:
    """
    把 imu_process 的 T-pose UTC 窗映射到标定视频帧号。

    Args:
        output_dir: 含 ``imu_metadata.json`` 的 processed 目录。
        frame_utc: 标定视频每帧 UTC（ns）。

    Returns:
        落在 T-pose 窗内的标定视频帧号。缺少 imu 元数据时返回空集。
    """
    try:
        start_ns, end_ns, _ = load_tpose_window_utc(output_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[stereo] 未并入 T-pose 窗：{exc}", flush=True)
        return set()
    return set(
        np.flatnonzero((frame_utc >= start_ns) & (frame_utc <= end_ns)).tolist()
    )


def stereo_detection_frames(
    frame_utc: np.ndarray,
    view_stride: int,
    tpose_frames: set[int],
) -> set[int]:
    """stride 抽样帧并上 T-pose 窗，供双目标定与 SLAM 外参共用。"""
    stride = max(1, int(view_stride))
    return set(range(0, len(frame_utc), stride)) | set(tpose_frames)


def cached_wanted_frames(
    cached: Any,
    view_stride: int,
    expected_frames: int,
) -> set[int]:
    """
    读出缓存当时尝试过的帧号。

    旧缓存没有 ``wanted_frames`` 字段时，按 stride 网格回退——那些帧已经检过，
    增量补检不应再扫一遍。
    """
    names = set(getattr(cached, "files", ()))
    if "wanted_frames" in names:
        return {int(index) for index in np.asarray(cached["wanted_frames"]).reshape(-1)}
    return set(range(0, int(expected_frames), max(1, int(view_stride))))


def _corners_from_cache(
    cached: Any,
) -> tuple[dict[int, dict[int, np.ndarray]], tuple[int, int], dict[int, int]]:
    """把 ``stereo_corners_cache.npz`` 还原成 detect_corners 的三元组。"""
    corners = {
        half: {
            int(index): points.reshape(-1, 1, 2)
            for index, points in zip(cached[f"frames{half}"], cached[f"points{half}"])
        }
        for half in (0, 1)
    }
    image_size = (int(cached["width"]), int(cached["height"]))
    flipped = {half: int(cached[f"flipped{half}"]) for half in (0, 1)}
    return corners, image_size, flipped


def _save_corners_cache(
    cache_path: Path,
    session_dir: Path,
    view_stride: int,
    expected_frames: int,
    wanted: set[int],
    corners: dict[int, dict[int, np.ndarray]],
    image_size: tuple[int, int],
    flipped: dict[int, int],
    board: BoardSpec,
) -> None:
    """把两半幅角点写入 ``stereo_corners_cache.npz``。"""
    payload: dict[str, Any] = {
        "corner_detector": np.str_(
            "sb_normalize_v1" if orb_legacy_xz_enabled() else "sb_classic_fallback_v1"
        ),
        "view_stride": np.int64(view_stride),
        "expected_frames": np.int64(expected_frames),
        "session": np.str_(session_dir.name),
        "width": np.int64(image_size[0]),
        "height": np.int64(image_size[1]),
        "wanted_frames": np.asarray(sorted(wanted), dtype=np.int64),
        "board_inner_cols": np.int64(board.inner_cols),
        "board_inner_rows": np.int64(board.inner_rows),
    }
    n_corners = int(board.inner_cols) * int(board.inner_rows)
    nonempty = [half for half in (0, 1) if corners[half]]
    if not nonempty:
        raise ValueError(
            f"两半幅都没有棋盘角点，无法写入 {cache_path.name}；"
            f"内角规格 {board.inner_cols}×{board.inner_rows}"
        )
    for half in (0, 1):
        frames = sorted(corners[half])
        if not frames:
            # board T_M_S 只用物理左眼；右眼看不见板时仍要落盘，供 world_align 补缓存。
            print(
                f"[stereo] 半幅 {half} 未检出棋盘（内角 "
                f"{board.inner_cols}×{board.inner_rows}），缓存该侧为空",
                flush=True,
            )
            payload[f"frames{half}"] = np.zeros((0,), dtype=np.int64)
            payload[f"points{half}"] = np.zeros((0, n_corners, 2), dtype=np.float32)
            payload[f"flipped{half}"] = np.int64(flipped[half])
            continue
        payload[f"frames{half}"] = np.asarray(frames, dtype=np.int64)
        payload[f"points{half}"] = np.stack(
            [corners[half][index].reshape(-1, 2) for index in frames]
        ).astype(np.float32)
        payload[f"flipped{half}"] = np.int64(flipped[half])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Steps 03, 04 and 07 can request a cache refill concurrently.
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(dir=cache_path.parent, suffix=".npz", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        np.savez(pending, **payload)
        pending.replace(cache_path)
    finally:
        pending.unlink(missing_ok=True)
    print(f"[stereo] 角点缓存写入 {cache_path}", flush=True)


def _assert_cache_matches_board(
    corners: dict[int, dict[int, np.ndarray]],
    board: BoardSpec,
) -> None:
    """缓存角点数必须等于当前板的内角数，否则不能和这次检出的点堆在一起。

    @param corners - ``_corners_from_cache`` 还原的两半幅角点
    @param board - 本次检测使用的板规格
    @raises ValueError - 缓存里某一帧的点数不是 ``inner_cols * inner_rows``
    """
    expected = int(board.inner_cols) * int(board.inner_rows)
    for half in (0, 1):
        for frame_index, points in corners[half].items():
            found = int(np.asarray(points).reshape(-1, 2).shape[0])
            if found != expected:
                raise ValueError(
                    f"角点缓存 half{half} 帧 {frame_index} 有 {found} 个内角，"
                    f"当前板是 {board.inner_cols}×{board.inner_rows}={expected}。"
                    "板型与缓存不一致，不能增量补检；请改用与缓存相同的板，或删掉缓存重检。"
                )


def _step02_workers() -> int:
    """Use at most the tested concurrency and respect a smaller CPU allocation."""
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    allocated = int(os.environ.get("SLURM_CPUS_PER_TASK") or available)
    return max(1, min(12, available, allocated))


def _raw_board_points(gray: np.ndarray, board: BoardSpec):
    found, points = camera_calibration._find_chessboard_corners(
        gray, board.pattern, exhaustive=True
    )
    if not found:
        return None
    return camera_calibration.normalise_corner_order(points.astype(np.float32), board)


def _parallel_raw_corners(session_dir, board, wanted, expected_frames, workers, *, allow_empty=False):
    """Step 02 only. Decode once, bound queued images, then restore frame order."""
    video = session_dir / config.SESSION_CALIBRATION_VIDEO_NAME
    if not video.exists():
        raise FileNotFoundError(video)

    def detect(frames):
        return _detect_raw_frames(frames, video, board, wanted, workers, allow_empty=allow_empty)

    return camera_calibration.detect_on_selected_frames(video, expected_frames, wanted, detect)


def _detect_raw_frames(frames, video, board, wanted, workers, *, allow_empty=False):
    corners = {0: {}, 1: {}}
    flipped = {0: 0, 1: 0}
    pending = {}
    size = None

    def collect():
        for future in wait(pending, return_when=FIRST_COMPLETED).done:
            index, eye = pending.pop(future)
            result = future.result()
            if result is not None:
                points, was_flipped = result
                corners[eye][index] = points
                flipped[eye] += int(was_flipped)

    # OpenCV's thread limit is process-wide. Change it only outside the pool.
    previous = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, frame in frames:
                for eye in (0, 1):
                    while len(pending) >= 2 * workers:
                        collect()
                    gray = camera_calibration.split_eye(frame, eye)
                    if size is None:
                        size = (gray.shape[1], gray.shape[0])
                    pending[pool.submit(_raw_board_points, gray, board)] = (index, eye)
            while pending:
                collect()
    finally:
        cv2.setNumThreads(previous)
    if size is None:
        raise ValueError("no frames were decoded from the calibration video")
    if not allow_empty and not any(corners.values()):
        raise ValueError(
            f"{video} 在 {len(wanted)} 个抽样帧的畸变原图上没有检出棋盘 "
            f"（内角 {board.inner_cols}×{board.inner_rows}）。"
            "常见原因：板太远、被裁出画幅、或 BOARD_INNER_COLS/ROWS 与现场规格不符。"
        )
    return {eye: dict(sorted(rows.items())) for eye, rows in corners.items()}, size, flipped


def load_or_detect_corners(
    session_dir: Path,
    output_dir: Path,
    board: BoardSpec,
    wanted: set[int],
    expected_frames: int,
    view_stride: int,
    *,
    workers: int = 1,
) -> tuple[dict[int, dict[int, np.ndarray]], tuple[int, int], dict[int, int]]:
    """
    检测两个半幅的棋盘角点，并把结果缓存到 ``output_dir``。

    标定段角点计算较慢，而标定参数（内参口径、外参解法）常需反复试，
    所以按 ``view_stride`` 缓存角点。若缓存已有 stride 抽样、但缺 T-pose 窗，
    只补检缺失帧，不整段重扫。

    Args:
        wanted: 需要检测的帧号。
        expected_frames: 标定段帧数，用于校验解码结果。
        view_stride: 抽帧间隔，作为缓存是否命中的判据。

    Returns:
        与 ``camera_calibration.detect_corners`` 相同的三元组。
    """
    cache_path = output_dir / _CORNERS_CACHE_NAME
    detector = "sb_normalize_v1" if orb_legacy_xz_enabled() else "sb_classic_fallback_v1"
    detection_kwargs = {"raw_sb_only": True} if orb_legacy_xz_enabled() else {}
    if cache_path.is_file():
        cached = np.load(cache_path, allow_pickle=False)
        saved_detector = str(cached["corner_detector"]) if "corner_detector" in cached.files else None
        detector_matches = saved_detector == detector or (
            saved_detector is None and not orb_legacy_xz_enabled()
        )
        corners, image_size, flipped = _corners_from_cache(cached)
        try:
            _assert_cache_matches_board(corners, board)
            board_matches = all(
                key not in cached.files or int(cached[key]) == value
                for key, value in (("board_inner_cols", board.inner_cols), ("board_inner_rows", board.inner_rows))
            )
        except ValueError:
            board_matches = False
        if (
            detector_matches
            and board_matches
            and int(cached["view_stride"]) == int(view_stride)
            and int(cached["expected_frames"]) == int(expected_frames)
            and str(cached["session"]) == session_dir.name
        ):
            corners, image_size, flipped = _corners_from_cache(cached)
            attempted = cached_wanted_frames(cached, view_stride, expected_frames)
            missing = set(wanted) - attempted
            if not missing:
                print(f"[stereo] 命中角点缓存 {cache_path}", flush=True)
                return corners, image_size, flipped
            print(
                f"[stereo] 角点缓存缺 {len(missing)} 帧（多为 T-pose 窗），增量补检",
                flush=True,
            )
            _assert_cache_matches_board(corners, board)
            extra, _, extra_flipped = detect_corners(
                session_dir,
                board,
                (0, 1),
                missing,
                expected_frames,
                require_detections=False,
                **detection_kwargs,
            )
            for half in (0, 1):
                for index, points in extra[half].items():
                    corners[half][index] = points
                flipped[half] = int(flipped[half]) + int(extra_flipped[half])
            _save_corners_cache(
                cache_path,
                session_dir,
                view_stride,
                expected_frames,
                attempted | set(wanted),
                corners,
                image_size,
                flipped,
                board,
            )
            return corners, image_size, flipped

    if workers > 1 and not orb_legacy_xz_enabled():
        print(f"[stereo] 角点检测并行线程数 {workers}", flush=True)
        corners, image_size, flipped = _parallel_raw_corners(
            session_dir, board, wanted, expected_frames, workers
        )
    else:
        corners, image_size, flipped = detect_corners(
            session_dir, board, (0, 1), wanted, expected_frames, **detection_kwargs
        )
    _save_corners_cache(
        cache_path,
        session_dir,
        view_stride,
        expected_frames,
        set(wanted),
        corners,
        image_size,
        flipped,
        board,
    )
    return corners, image_size, flipped


def ensure_stereo_corners_cache(
    session_dir: Path,
    output_dir: Path,
    *,
    view_stride: int = 4,
    board: BoardSpec | None = None,
) -> Path:
    """保证本 session 有 ``stereo_corners_cache.npz``。

    复用 ``device_config`` 内参时会跳过 ``stereoCalibrate``，但仍要用本段
    标定视频的棋盘角点做 board ``T_M_S``。缓存已存在且命中则直接返回。

    Args:
        session_dir: 原始采集目录。
        output_dir: processed session 目录。
        view_stride: 与双目标定相同的抽帧间隔。

    Returns:
        角点缓存路径。
    """
    board = board or BoardSpec()
    frame_utc = load_calibration_frame_utc(session_dir)
    tpose_frames = tpose_window_video_frames(output_dir, frame_utc)
    wanted = stereo_detection_frames(frame_utc, view_stride, tpose_frames)
    stride_count = len(range(0, len(frame_utc), max(1, view_stride)))
    extra = len(wanted) - stride_count
    print(
        f"[stereo] 角点缓存：标定段 {len(frame_utc)} 帧，stride 抽 {stride_count} 帧"
        + (f"，并入 T-pose 窗 {extra} 帧" if extra else "")
        + f"，共检 {len(wanted)} 帧",
        flush=True,
    )
    load_or_detect_corners(
        session_dir, output_dir, board, wanted, len(frame_utc), view_stride
    )
    return output_dir / _CORNERS_CACHE_NAME


def _fisheye_intrinsics_flags(radial_terms: int) -> int:
    """构造 Kannala-Brandt 标定 flags；当前数据只足够约束 ``k1/k2``。

    给合理初值（``CALIB_USE_INTRINSIC_GUESS``）。不要 ``FIX_PRINCIPAL_POINT``：
    只放开 k1/k2 时钉死主点，焦距/畸变会炸，``InitExtrinsics`` 也会断言失败。
    上半幅塌陷改在校正针孔 ``P.cy`` 跟随鱼眼主点处处理。
    """
    if radial_terms not in (0, 1, 2):
        raise ValueError("fisheye radial_terms 必须是 0、1 或 2")
    flags = (
        cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
        | cv2.fisheye.CALIB_FIX_SKEW
    )
    if not orb_legacy_xz_enabled():
        flags |= cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
    if radial_terms < 2:
        flags |= cv2.fisheye.CALIB_FIX_K2
    if radial_terms < 1:
        flags |= cv2.fisheye.CALIB_FIX_K1
    return flags | cv2.fisheye.CALIB_FIX_K3 | cv2.fisheye.CALIB_FIX_K4


def initial_fisheye_camera_matrix(image_size: tuple[int, int]) -> np.ndarray:
    """鱼眼标定初值：主点在画幅中心，焦距取长边。

    @param image_size - ``(width, height)`` 半幅像素。
    @returns: ``[3, 3]``。
    """
    width, height = (int(image_size[0]), int(image_size[1]))
    return fisheye_camera_matrix_with_focal(image_size, float(max(width, height)))


def fisheye_camera_matrix_with_focal(
    image_size: tuple[int, int],
    focal_px: float,
) -> np.ndarray:
    """主点在画幅中心、给定焦距的 Kannala-Brandt 初值。

    @param image_size - ``(width, height)`` 半幅像素。
    @param focal_px - 焦距初值（像素）。
    @returns: ``[3, 3]``。
    """
    width, height = (int(image_size[0]), int(image_size[1]))
    focal = float(focal_px)
    return np.array(
        [
            [focal, 0.0, width * 0.5],
            [0.0, focal, height * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def fisheye_intrinsic_guesses(image_size: tuple[int, int]) -> list[np.ndarray]:
    """按优先级给出 ``fisheye.calibrate`` 的 ``K`` 初值。

    长边焦距是历史默认；板远、格子小时 ``InitExtrinsics`` 会断言失败，
    再试约 170° 镜头的 ``0.36·width`` 与折中的 ``0.5·width``。

    @param image_size - ``(width, height)`` 半幅像素。
    @returns: 去重后的 ``K`` 初值列表。
    """
    width = int(image_size[0])
    focals: list[float] = []
    for candidate in (float(max(image_size)), 0.36 * width, 0.5 * width):
        focal = float(candidate)
        if all(abs(focal - seen) > 1.0 for seen in focals):
            focals.append(focal)
    return [fisheye_camera_matrix_with_focal(image_size, focal) for focal in focals]


def median_board_width_px(
    corners: dict[int, np.ndarray],
    frames: list[int],
) -> float:
    """共同视角里棋盘包围盒宽度的中位数（像素）。

    @param corners - ``{frame_index: [N,1,2]}``。
    @param frames - 参与统计的帧号。
    @returns: 中位宽度；没有帧时为 0。
    """
    if not frames:
        return 0.0
    widths = []
    for index in frames:
        points = np.asarray(corners[index], dtype=np.float64).reshape(-1, 2)
        widths.append(float(points[:, 0].max() - points[:, 0].min()))
    return float(np.median(np.asarray(widths, dtype=np.float64)))


def cameras_from_device_profile(
    profile: dict[str, Any],
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """从冻结帽载配置取出左右 ``(K, D)`` 与可落盘的 ``intrinsics`` 段。

    @param profile - ``stereo_rig_for_device`` 的返回值。
    @returns: ``(cameras, intrinsics)``；``cameras[side]`` 为 ``(K, D)``。
    """
    intrinsics = copy.deepcopy(profile["intrinsics"])
    cameras: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for side in ("left", "right"):
        matrix = np.asarray(intrinsics[side]["camera_matrix"], dtype=np.float64)
        distortion = _kannala_brandt_distortion(intrinsics[side]["distortion"])
        intrinsics[side]["camera_matrix"] = matrix.tolist()
        intrinsics[side]["distortion"] = distortion.tolist()
        cameras[side] = (matrix, distortion)
    return cameras, intrinsics


def identify_left_half(
    corners: dict[int, dict[int, np.ndarray]],
    common: list[int],
) -> tuple[int, dict[str, Any]]:
    """
    用视差符号判定哪个半幅是物理左眼。

    相机右移时，场景点在图像里左移，因此同一个点在**右眼**成像的 x 更小。
    对每个共同检出的视角比较两半幅角点 x 的均值即可，不依赖任何标定量。

    Args:
        corners: ``{half: {frame_index: [N,1,2]}}``，half 0 是画面左半幅。
        common: 两个半幅都检出棋盘的帧号。

    Returns:
        ``(left_half, statistics)``；``left_half`` 是物理左眼所在的半幅索引。
    """
    if not common:
        raise ValueError("两个半幅没有共同检出棋盘的帧，无法判定左右眼")
    deltas = np.array(
        [
            float(corners[0][index].reshape(-1, 2)[:, 0].mean()
                  - corners[1][index].reshape(-1, 2)[:, 0].mean())
            for index in common
        ]
    )
    # 全部视角必须给出一致的符号，否则说明检出的不是同一块板
    positive = int(np.count_nonzero(deltas > 0.0))
    consistent = positive in (0, len(deltas))
    left_half = 0 if deltas.mean() > 0.0 else 1
    statistics = {
        "left_half": int(left_half),
        "right_half": int(1 - left_half),
        "criterion": "same_point_has_smaller_x_in_right_eye",
        "disparity_half0_minus_half1_px": {
            "mean": float(deltas.mean()),
            "min": float(deltas.min()),
            "max": float(deltas.max()),
        },
        "views": int(len(deltas)),
        "sign_consistent": bool(consistent),
    }
    if not consistent:
        print(
            "[warn] 视差符号在视角之间不一致，左右眼判定存疑",
            file=sys.stderr,
        )
    return left_half, statistics


def estimate_eye_intrinsics(
    corners: dict[int, np.ndarray],
    frames: list[int],
    image_size: tuple[int, int],
    board: BoardSpec,
    radial_terms: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    在指定视角上解单眼内参。

    Args:
        corners: ``{frame_index: [N,1,2]}``。
        frames: 参与解算的帧号。
        image_size: ``(width, height)``。
        board: 标定板几何。
        radial_terms: 解几个径向项。

    Returns:
        ``(camera_matrix, distortion, rms_px)``。
    """
    object_points = [
        board.object_points().astype(np.float64).reshape(-1, 1, 3)
        for _ in frames
    ]
    image_points = [
        corners[index].astype(np.float64).reshape(-1, 1, 2) for index in frames
    ]
    flags = _fisheye_intrinsics_flags(radial_terms)
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        200,
        1e-8,
    )
    last_error: cv2.error | None = None
    guesses = (
        [np.eye(3, dtype=np.float64)]
        if orb_legacy_xz_enabled()
        else fisheye_intrinsic_guesses(image_size)
    )
    for guess in guesses:
        camera_matrix = guess.copy()
        distortion = np.zeros((4, 1), dtype=np.float64)
        try:
            rms, camera_matrix, distortion, _, _ = cv2.fisheye.calibrate(
                object_points,
                image_points,
                image_size,
                camera_matrix,
                distortion,
                flags=flags,
                criteria=criteria,
            )
        except cv2.error as exc:
            last_error = exc
            print(
                f"[stereo] fisheye.calibrate 初值 f={guess[0, 0]:.1f} 失败（{exc}），换下一组",
                flush=True,
            )
            continue
        return camera_matrix, distortion.reshape(-1), float(rms)
    if last_error is not None:
        raise last_error
    raise RuntimeError("fisheye.calibrate 没有可用的内参初值")


def cross_check_by_pnp(
    left_corners: dict[int, np.ndarray],
    right_corners: dict[int, np.ndarray],
    frames: list[int],
    left_camera: tuple[np.ndarray, np.ndarray],
    right_camera: tuple[np.ndarray, np.ndarray],
    board: BoardSpec,
) -> dict[str, Any]:
    """
    用逐帧 PnP 独立复核左右相机的相对位姿。

    两眼各自对同一块板解 PnP 得到 ``T_camera←board``，两者相除即左右相对位姿。
    这条路径不经过 ``stereoCalibrate`` 的联合优化，可用来判断解出的平移
    （尤其是沿光轴的 ``t_z``，它在板距变化不大时可观测性最差）是否可信。

    Args:
        left_corners: 左眼角点 ``{frame_index: [N,1,2]}``。
        right_corners: 右眼角点。
        frames: 两眼共同检出的帧号。
        left_camera: 左眼 ``(camera_matrix, distortion)``。
        right_camera: 右眼 ``(camera_matrix, distortion)``。
        board: 标定板几何。

    Returns:
        逐帧相对位姿的均值与离散度。
    """
    object_points = board.object_points()
    rotations: list[np.ndarray] = []
    translations: list[np.ndarray] = []
    for index in frames:
        poses = []
        for corners, (matrix, distortion) in (
            (left_corners[index], left_camera),
            (right_corners[index], right_camera),
        ):
            normalised = cv2.fisheye.undistortPoints(
                corners.astype(np.float64).reshape(1, -1, 2),
                matrix,
                distortion,
                R=np.eye(3),
                P=np.eye(3),
            ).reshape(-1, 1, 2)
            ok, rvec, tvec = cv2.solvePnP(
                object_points,
                normalised,
                np.eye(3),
                np.zeros(5),
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not ok:
                break
            poses.append(transform(cv2.Rodrigues(rvec)[0], tvec.reshape(3)))
        if len(poses) != 2:
            continue
        # T_right←left = T_right←board · T_board←left
        relative = poses[1] @ inverse_transform(poses[0])
        rotations.append(relative[:3, :3])
        translations.append(relative[:3, 3])
    if len(rotations) < config.PNP_MIN_FRAMES:
        raise ValueError(f"PnP 复核只拿到 {len(rotations)} 帧，少于 {config.PNP_MIN_FRAMES}")

    stacked_rotation = np.stack(rotations)
    stacked_translation = np.stack(translations)
    average_rotation = mean_rotation(stacked_rotation)
    spread = np.array([geodesic_deg(average_rotation, item) for item in stacked_rotation])
    return {
        "method": "per_frame_pnp_of_fisheye_undistorted_points",
        "frames": int(len(rotations)),
        "rotation": average_rotation.tolist(),
        "translation_m": stacked_translation.mean(axis=0).tolist(),
        "translation_std_m": stacked_translation.std(axis=0).tolist(),
        "baseline_m": float(np.linalg.norm(stacked_translation.mean(axis=0))),
        "baseline_std_m": float(np.linalg.norm(stacked_translation, axis=1).std()),
        "rotation_spread_deg": {
            "p50": float(np.percentile(spread, 50)),
            "p95": float(np.percentile(spread, 95)),
        },
    }


def rectification_rotations(
    rotation_right_left: np.ndarray, translation_right_left: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """求一对共享水平基线的校正旋转，不使用会在超广角下产生病态 ``P`` 的 API。"""
    rotation_vector, _ = cv2.Rodrigues(rotation_right_left)
    half_rotation, _ = cv2.Rodrigues(rotation_vector * 0.5)
    baseline_middle = half_rotation @ translation_right_left.reshape(3)
    x_axis = baseline_middle / np.linalg.norm(baseline_middle)
    if x_axis[0] < 0:
        x_axis = -x_axis
    z_axis = np.cross(x_axis, np.array([0.0, 1.0, 0.0]))
    z_axis /= np.linalg.norm(z_axis)
    y_axis = np.cross(z_axis, x_axis)
    rectified_middle = np.stack([x_axis, y_axis, z_axis])
    return (
        rectified_middle @ half_rotation,
        rectified_middle @ half_rotation @ rotation_right_left.T,
    )


def _valid_map_roi(
    map_x: np.ndarray, map_y: np.ndarray, source_size: tuple[int, int]
) -> list[int]:
    """返回 remap 落在源图内部的像素包围矩形。"""
    width, height = source_size
    valid = (
        (map_x >= 0.0)
        & (map_x <= width - 1)
        & (map_y >= 0.0)
        & (map_y <= height - 1)
    )
    points = cv2.findNonZero(valid.astype(np.uint8))
    if points is None:
        return [0, 0, 0, 0]
    return [int(item) for item in cv2.boundingRect(points)]


def rectified_projection_matrix(
    image_size: tuple[int, int],
    output_size: tuple[int, int],
    horizontal_fov_deg: float,
    left_camera_matrix: np.ndarray,
    right_camera_matrix: np.ndarray,
) -> np.ndarray:
    """鱼眼 → 校正针孔的 ``P``：水平 FOV 固定，垂直主点跟随鱼眼主点。

    旧实现把 ``cy`` 放在输出图正中。鱼眼光心若偏在画面上方（pi7 约 ``y=280/1200``），
    校正图上半就会用很少的源像素去填半幅高度，诊断图出现顶部黑边和上半幅塌陷。
    水平 ``cx`` 仍取宽度一半，保证左右目行对齐后主点一致。

    @param image_size - 鱼眼半幅 ``(width, height)``。
    @param output_size - 校正图 ``(width, height)``。
    @param horizontal_fov_deg - 目标针孔水平视场。
    @param left_camera_matrix - 左眼 KB ``K``。
    @param right_camera_matrix - 右眼 KB ``K``。
    @returns: ``[3, 3]`` 针孔投影。
    """
    width, height = (int(output_size[0]), int(output_size[1]))
    source_h = float(image_size[1])
    if width <= 0 or height <= 0 or source_h <= 0:
        raise ValueError(f"非法输出/源尺寸：{output_size} / {image_size}")
    focal = float((width * 0.5) / np.tan(np.deg2rad(float(horizontal_fov_deg) * 0.5)))
    scale_y = float(height) / source_h
    left_k = np.asarray(left_camera_matrix, dtype=np.float64).reshape(3, 3)
    right_k = np.asarray(right_camera_matrix, dtype=np.float64).reshape(3, 3)
    cy = 0.5 * (float(left_k[1, 2]) + float(right_k[1, 2])) * scale_y
    cy = float(np.clip(cy, 1.0, height - 1.0))
    if legacy_xz_enabled():
        cy = height * 0.5
    return np.array(
        [[focal, 0.0, width * 0.5], [0.0, focal, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def build_rectification_maps(
    document: dict[str, Any],
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    np.ndarray,
    tuple[int, int, int, int],
    tuple[int, int, int, int],
    float,
]:
    """从 JSON 复算鱼眼→校正 pinhole 的统一映射，供 SLAM、取色与稠密深度共用。"""
    rectification = document["rectification"]
    source_size = tuple(int(item) for item in document["image_size"])
    output_size = tuple(int(item) for item in rectification["output_size"])
    projection = np.asarray(rectification["camera_matrix"], dtype=np.float64)
    maps: list[tuple[np.ndarray, np.ndarray]] = []
    rois: list[tuple[int, int, int, int]] = []
    for side, rotation_key in (
        ("left", "rotation_left"),
        ("right", "rotation_right"),
    ):
        matrix = np.asarray(
            document["intrinsics"][side]["camera_matrix"], dtype=np.float64
        )
        distortion = np.asarray(
            document["intrinsics"][side]["distortion"], dtype=np.float64
        )
        rotation = np.asarray(rectification[rotation_key], dtype=np.float64)
        map_x, map_y = cv2.fisheye.initUndistortRectifyMap(
            matrix,
            distortion,
            rotation,
            projection,
            output_size,
            cv2.CV_32FC1,
        )
        maps.append((map_x, map_y))
        rois.append(tuple(_valid_map_roi(map_x, map_y, source_size)))
    return (
        maps[0],
        maps[1],
        projection,
        rois[0],
        rois[1],
        float(document["extrinsics"]["baseline_m"]),
    )


def rectification_report(
    left_camera: tuple[np.ndarray, np.ndarray],
    right_camera: tuple[np.ndarray, np.ndarray],
    rotation: np.ndarray,
    translation: np.ndarray,
    image_size: tuple[int, int],
    output_size: tuple[int, int],
    horizontal_fov_deg: float,
    left_corners: dict[int, np.ndarray],
    right_corners: dict[int, np.ndarray],
    frames: list[int],
) -> dict[str, Any]:
    """构造目标 pinhole；有共同角点时再报告鱼眼预校正后的极线残差。"""
    (matrix_left, distortion_left) = left_camera
    (matrix_right, distortion_right) = right_camera
    rect_left, rect_right = rectification_rotations(rotation, translation)
    width, height = output_size
    projection = rectified_projection_matrix(
        image_size,
        output_size,
        horizontal_fov_deg,
        matrix_left,
        matrix_right,
    )
    focal = float(projection[0, 0])
    baseline = float(np.linalg.norm(translation))
    temporary = {
        "image_size": list(image_size),
        "intrinsics": {
            "left": {
                "camera_matrix": matrix_left.tolist(),
                "distortion": distortion_left.tolist(),
            },
            "right": {
                "camera_matrix": matrix_right.tolist(),
                "distortion": distortion_right.tolist(),
            },
        },
        "extrinsics": {"baseline_m": baseline},
        "rectification": {
            "output_size": list(output_size),
            "camera_matrix": projection.tolist(),
            "rotation_left": rect_left.tolist(),
            "rotation_right": rect_right.tolist(),
        },
    }
    _, _, _, roi_left, roi_right, _ = build_rectification_maps(temporary)
    report: dict[str, Any] = {
        "method": "fisheye_kannala_brandt_to_rectified_pinhole",
        "output_size": [int(width), int(height)],
        "horizontal_fov_deg": float(horizontal_fov_deg),
        "camera_matrix": projection.tolist(),
        "rotation_left": rect_left.tolist(),
        "rotation_right": rect_right.tolist(),
        "focal_px": focal,
        "principal_point_px": [float(projection[0, 2]), float(projection[1, 2])],
        "baseline_from_projection_m": baseline,
        "valid_roi_left": [int(v) for v in roi_left],
        "valid_roi_right": [int(v) for v in roi_right],
        "epipolar_error_px": None,
        "disparity_px": None,
        "board_distance_from_disparity_m": None,
    }
    if not frames:
        return report

    vertical: list[np.ndarray] = []
    disparity: list[np.ndarray] = []
    for index in frames:
        left = cv2.fisheye.undistortPoints(
            left_corners[index].reshape(1, -1, 2),
            matrix_left,
            distortion_left,
            R=rect_left,
            P=projection,
        ).reshape(-1, 2)
        right = cv2.fisheye.undistortPoints(
            right_corners[index].reshape(1, -1, 2),
            matrix_right,
            distortion_right,
            R=rect_right,
            P=projection,
        ).reshape(-1, 2)
        vertical.append(np.abs(left[:, 1] - right[:, 1]))
        disparity.append(left[:, 0] - right[:, 0])
    vertical_error = np.concatenate(vertical)
    disparity_px = np.concatenate(disparity)
    positive = disparity_px[disparity_px > 1e-3]
    report["epipolar_error_px"] = {
        "mean": float(vertical_error.mean()),
        "p95": float(np.percentile(vertical_error, 95)),
        "max": float(vertical_error.max()),
    }
    report["disparity_px"] = {
        "p05": float(np.percentile(disparity_px, 5)),
        "p50": float(np.median(disparity_px)),
        "p95": float(np.percentile(disparity_px, 95)),
    }
    report["board_distance_from_disparity_m"] = (
        float(focal * baseline / np.median(positive)) if len(positive) else None
    )
    return report


def rectified_corner_dy(
    document: dict[str, Any],
    left_corners: dict[int, np.ndarray],
    right_corners: dict[int, np.ndarray],
    frames: list[int],
) -> dict[str, Any]:
    """把同名棋盘角点投到已写入的整流图上，统计垂直残差。

    ``dy`` 是整流左目 y 减右目 y。极线对齐时它应接近 0；``p95`` 取绝对值。

    @param document - 已落盘的 ``stereo_calibration.json``
    @param left_corners - 物理左眼鱼眼像素角点，``frame -> [N,1,2]`` 或 ``[N,2]``
    @param right_corners - 物理右眼角点，帧号与左眼对齐
    @param frames - 左右都检出的标定视频帧号
    @returns 含 ``epipolar_error_px`` 与 ``disparity_px`` 的统计
    """
    if not frames:
        raise EpipolarSelfCheckError("标定段没有左右共同棋盘视角，无法做极线自检")
    rectification = document["rectification"]
    projection = np.asarray(rectification["camera_matrix"], dtype=np.float64)
    vertical_parts: list[np.ndarray] = []
    disparity_parts: list[np.ndarray] = []
    for index in frames:
        mapped: dict[str, np.ndarray] = {}
        for side, table, rotation_key in (
            ("left", left_corners, "rotation_left"),
            ("right", right_corners, "rotation_right"),
        ):
            matrix = np.asarray(
                document["intrinsics"][side]["camera_matrix"], dtype=np.float64
            )
            distortion = np.asarray(
                document["intrinsics"][side]["distortion"], dtype=np.float64
            )
            rotation = np.asarray(rectification[rotation_key], dtype=np.float64)
            mapped[side] = cv2.fisheye.undistortPoints(
                np.asarray(table[index], dtype=np.float64).reshape(1, -1, 2),
                matrix,
                distortion,
                R=rotation,
                P=projection,
            ).reshape(-1, 2)
        vertical_parts.append(mapped["left"][:, 1] - mapped["right"][:, 1])
        disparity_parts.append(mapped["left"][:, 0] - mapped["right"][:, 0])
    vertical = np.concatenate(vertical_parts)
    disparity = np.concatenate(disparity_parts)
    absolute = np.abs(vertical)
    return {
        "views": int(len(frames)),
        "corners": int(absolute.size),
        "epipolar_error_px": {
            "mean": float(absolute.mean()),
            "median": float(np.median(absolute)),
            "p95": float(np.percentile(absolute, 95)),
            "max": float(absolute.max()),
            "signed_mean": float(vertical.mean()),
            "signed_median": float(np.median(vertical)),
            "views": int(len(frames)),
            "corners": int(absolute.size),
            "limit_p95_px": float(MAX_RECTIFIED_DY_P95_PX),
        },
        "disparity_px": {
            "p05": float(np.percentile(disparity, 5)),
            "p50": float(np.median(disparity)),
            "p95": float(np.percentile(disparity, 95)),
        },
    }


def epipolar_selfcheck_failure(
    stats: dict[str, Any],
    *,
    limit_px: float = MAX_RECTIFIED_DY_P95_PX,
    min_views: int = MIN_EPIPOLAR_VIEWS,
) -> str | None:
    """极线自检不通过时返回原因；通过则 ``None``。

    @param stats - ``rectified_corner_dy`` 的返回值
    @param limit_px - ``|dy|`` p95 上限（像素）
    @param min_views - 最少共同视角
    @returns 失败原因；通过时为 ``None``
    """
    views = int(stats["views"])
    if views < int(min_views):
        return (
            f"标定段共同棋盘视角 {views} < {int(min_views)}，"
            "极线 p95 不可信，拒绝继续"
        )
    epipolar = stats["epipolar_error_px"]
    p95 = float(epipolar["p95"])
    if p95 > float(limit_px):
        return (
            f"标定段棋盘整流 |dy| p95={p95:.3f}px，超过 {float(limit_px):.1f}px，"
            f"拒绝继续。signed mean={float(epipolar['signed_mean']):+.3f}px，"
            f"{views} 视角 {int(stats['corners'])} 角点。"
            "下游视差假定极线已对齐，这份 stereo_calibration.json 不能用。"
        )
    return None


def enforce_epipolar_selfcheck(
    session_dir: Path,
    output_dir: Path,
    document: dict[str, Any],
    *,
    view_stride: int = 4,
    limit_px: float = MAX_RECTIFIED_DY_P95_PX,
    min_views: int = MIN_EPIPOLAR_VIEWS,
) -> dict[str, Any]:
    """用本场标定段棋盘复核刚写出的整流，超限则抛 ``EpipolarSelfCheckError``。

    统计写回 ``rectification.epipolar_error_px`` 后再判断，失败时 JSON 里仍留着
    实测值。门槛与专业包 QC 一致：``|dy|`` p95 不得超过 ``limit_px``。

    @param session_dir - 原始采集目录，含 ``calibration_stereo.mkv``
    @param output_dir - 已写出 ``stereo_calibration.json`` 的 processed 目录
    @param document - 内存中的标定文档，会被补上极线统计
    @param view_stride - 角点缓存抽帧间隔
    @param limit_px - ``|dy|`` p95 上限（像素）
    @param min_views - 至少要有这么多共同视角
    @returns 更新后的文档
    """
    ensure_stereo_corners_cache(session_dir, output_dir, view_stride=int(view_stride))
    corners, image_size, _flipped = _corners_from_cache(
        np.load(output_dir / _CORNERS_CACHE_NAME)
    )
    calib_size = tuple(int(item) for item in document["image_size"])
    if tuple(image_size) != calib_size:
        raise EpipolarSelfCheckError(
            f"角点图尺寸 {image_size} 与 stereo_calibration.json 的 {calib_size} 不一致"
        )
    layout = document.get("eye_layout") or {}
    slam = document.get("slam") or {}
    left_half = int(slam.get("left_half", layout["left_half"]))
    if left_half not in (0, 1):
        raise EpipolarSelfCheckError(f"left_half 必须是 0 或 1，得到 {left_half}")
    left = corners[left_half]
    right = corners[1 - left_half]
    frames = sorted(set(left) & set(right))
    stats = rectified_corner_dy(document, left, right, frames)
    epipolar = stats["epipolar_error_px"]
    document.setdefault("rectification", {})
    document["rectification"]["epipolar_error_px"] = epipolar
    document["rectification"]["disparity_px"] = stats["disparity_px"]
    path = output_dir / _STEREO_CALIBRATION_NAME
    path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    p95 = float(epipolar["p95"])
    print(
        f"[stereo] 标定段极线自检：{stats['views']} 视角 {stats['corners']} 角点，"
        f"|dy| mean={epipolar['mean']:.3f}px p95={p95:.3f}px "
        f"max={epipolar['max']:.3f}px signed_mean={epipolar['signed_mean']:+.3f}px "
        f"（上限 {float(limit_px):.1f}px）",
        flush=True,
    )
    reason = epipolar_selfcheck_failure(
        stats, limit_px=float(limit_px), min_views=int(min_views)
    )
    if reason is not None:
        raise EpipolarSelfCheckError(reason)
    return document


def refine_relative_rotation(
    left_camera: tuple[np.ndarray, np.ndarray],
    right_camera: tuple[np.ndarray, np.ndarray],
    rotation: np.ndarray,
    translation: np.ndarray,
    image_size: tuple[int, int],
    output_size: tuple[int, int],
    horizontal_fov_deg: float,
    left_corners: dict[int, np.ndarray],
    right_corners: dict[int, np.ndarray],
    frames: list[int],
    *,
    max_geodesic_deg: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """冻结平移，用棋盘整流极线微调相对旋转。

    前缀板覆盖不够时 ``stereoCalibrate`` 会走到视差翻号的局部解。这里只允许
    相对冻结 ``R`` 转 ``max_geodesic_deg`` 以内，并要求整流视差中位为正。

    @param left_camera - 左眼 ``(K, D)``。
    @param right_camera - 右眼 ``(K, D)``。
    @param rotation - 冻结的 ``R_right_left``。
    @param translation - 冻结的平移（米），优化中保持不变。
    @param image_size - 鱼眼半幅 ``(width, height)``。
    @param output_size - 整流输出尺寸。
    @param horizontal_fov_deg - 整流水平 FOV。
    @param left_corners - 左眼角点。
    @param right_corners - 右眼角点。
    @param frames - 共同视角。
    @param max_geodesic_deg - 相对冻结 ``R`` 的最大转角。
    @returns: ``(R_refined, stats)``。
    """
    from scipy.optimize import minimize

    rotation_ref = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64).reshape(3)

    def evaluate(candidate: np.ndarray) -> dict[str, Any]:
        return rectification_report(
            left_camera,
            right_camera,
            candidate,
            translation,
            image_size,
            output_size,
            horizontal_fov_deg,
            left_corners,
            right_corners,
            frames,
        )

    baseline_report = evaluate(rotation_ref)
    baseline_p95 = float(baseline_report["epipolar_error_px"]["p95"])

    def cost(rvec: np.ndarray) -> float:
        delta, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
        candidate = delta @ rotation_ref
        report = evaluate(candidate)
        disparity_p50 = float(report["disparity_px"]["p50"])
        p95 = float(report["epipolar_error_px"]["p95"])
        if disparity_p50 < 1.0:
            return 100.0 + abs(disparity_p50)
        extra = 0.0
        geodesic = geodesic_deg(candidate, rotation_ref)
        if geodesic > max_geodesic_deg:
            extra += 5.0 * (geodesic - max_geodesic_deg)
        return p95 + extra

    result = minimize(
        cost,
        np.zeros(3, dtype=np.float64),
        method="Nelder-Mead",
        options={"maxiter": 80, "xatol": 1e-5, "fatol": 1e-4},
    )
    delta, _ = cv2.Rodrigues(np.asarray(result.x, dtype=np.float64))
    refined = delta @ rotation_ref
    refined_report = evaluate(refined)
    refined_p95 = float(refined_report["epipolar_error_px"]["p95"])
    geodesic = geodesic_deg(refined, rotation_ref)
    accepted = (
        bool(result.success)
        and refined_p95 < baseline_p95 - 1e-3
        and float(refined_report["disparity_px"]["p50"]) >= 1.0
        and geodesic <= max_geodesic_deg + 1e-3
    )
    chosen = refined if accepted else rotation_ref
    chosen_report = refined_report if accepted else baseline_report
    stats = {
        "method": "nelder_mead_epipolar_p95",
        "accepted": accepted,
        "max_geodesic_deg": float(max_geodesic_deg),
        "delta_rvec_deg": np.degrees(np.asarray(result.x, dtype=np.float64)).tolist(),
        "geodesic_to_prior_deg": float(geodesic_deg(chosen, rotation_ref)),
        "baseline_epipolar_p95_px": baseline_p95,
        "refined_epipolar_p95_px": refined_p95,
        "chosen_epipolar_p95_px": float(chosen_report["epipolar_error_px"]["p95"]),
        "chosen_disparity_p50_px": float(chosen_report["disparity_px"]["p50"]),
        "optimizer_success": bool(result.success),
    }
    return chosen, stats


def rewrite_rectification_projection(document: dict[str, Any]) -> dict[str, Any]:
    """按当前鱼眼 ``K`` 重写校正针孔 ``P`` 与 valid ROI，不改 ``K/D/R/T``。

    ``build_rectification_maps`` 读 JSON 里缓存的 ``rectification.camera_matrix``，
    旧文件把 ``cy`` 写死在输出图正中时必须显式刷新，DROID / ORB 才会一起修好。
    """
    rectification = dict(document["rectification"])
    image_size = tuple(int(item) for item in document["image_size"])
    output_size = tuple(int(item) for item in rectification["output_size"])
    projection = rectified_projection_matrix(
        image_size,
        output_size,
        float(rectification["horizontal_fov_deg"]),
        document["intrinsics"]["left"]["camera_matrix"],
        document["intrinsics"]["right"]["camera_matrix"],
    )
    rectification["camera_matrix"] = projection.tolist()
    rectification["focal_px"] = float(projection[0, 0])
    rectification["principal_point_px"] = [
        float(projection[0, 2]),
        float(projection[1, 2]),
    ]
    updated = dict(document)
    updated["rectification"] = rectification
    _, _, _, roi_left, roi_right, _ = build_rectification_maps(updated)
    rectification["valid_roi_left"] = [int(v) for v in roi_left]
    rectification["valid_roi_right"] = [int(v) for v in roi_right]
    updated["rectification"] = rectification
    return updated


def refresh_session_rectification_projection(
    output_dir: Path,
    *,
    slam_settings_dir: Path | None = None,
    fps: int = 30,
) -> dict[str, Any]:
    """刷新 processed session 的校正 ``P``，并同步 ORB-SLAM3 yaml（若已有）。"""
    path = Path(output_dir) / _STEREO_CALIBRATION_NAME
    document = json.loads(path.read_text(encoding="utf-8"))
    document = rewrite_rectification_projection(document)
    slam = document.get("slam") or {}
    settings_id = slam.get("settings_id")
    input_size = tuple(int(item) for item in slam.get("input_size") or [])
    if settings_id is None or len(input_size) != 2:
        path.write_text(
            json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return document
    settings_path = Path(str(slam.get("settings_path") or ""))
    settings_dir = slam_settings_dir or (
        settings_path.parent
        if settings_path.name
        else Path(output_dir) / "orbslam3"
    )
    return emit_slam_settings(
        document,
        Path(output_dir),
        settings_id=int(settings_id),
        settings_dir=settings_dir,
        input_size=(int(input_size[0]), int(input_size[1])),
        fps=int(fps),
    )


def _real(value: float) -> str:
    """
    序列化成 OpenCV FileStorage 认得的实数字面量。

    ``Settings::readParameter<float>`` 会调 ``node.isReal()``，而 ``cx: 480`` 会被
    解析成整数并直接 abort，所以必须保证有小数点。
    """
    text = f"{float(value):.10g}"
    if not any(mark in text for mark in (".", "e", "E", "n", "i")):
        text += ".0"
    return text


def _matrix_yaml(name: str, value: np.ndarray) -> str:
    """按 OpenCV FileStorage 的 ``!!opencv-matrix`` 格式序列化矩阵。"""
    rows, cols = value.shape
    data = ", ".join(_real(item) for item in value.reshape(-1))
    return (
        f"{name}: !!opencv-matrix\n"
        f"  rows: {rows}\n"
        f"  cols: {cols}\n"
        f"  dt: f\n"
        f"  data: [{data}]\n"
    )


def write_slam_settings(
    path: Path,
    *,
    camera_matrix: np.ndarray,
    baseline_m: float,
    input_size: tuple[int, int],
    fps: int,
    source: str,
    imu: dict[str, Any] | None = None,
) -> None:
    """写 ORB-SLAM3 ``Rectified`` 配置；输入已在 Python 侧完成鱼眼立体校正。

    @param imu - 若提供，追加 ``IMU.*`` 段（``noise_gyro``、``T_b_c1`` 等键）。
    """
    width, height = input_size
    lines = [
        "%YAML:1.0\n",
        "\n",
        'File.version: "1.0"\n',
        "\n",
        f"# 由 {source} 自动生成，请勿手改。\n",
        "# 帽载并排双目：画面左半幅是物理右眼，Camera1 填的是真实左眼。\n",
        "# 输入是 Python 侧已完成 Kannala-Brandt 去畸变和行对齐的 pinhole 图对。\n",
        "\n",
        'Camera.type: "Rectified"\n',
        "\n",
        f"Camera1.fx: {_real(camera_matrix[0, 0])}\n",
        f"Camera1.fy: {_real(camera_matrix[1, 1])}\n",
        f"Camera1.cx: {_real(camera_matrix[0, 2])}\n",
        f"Camera1.cy: {_real(camera_matrix[1, 2])}\n",
        "\n",
        f"Camera.width: {width}\n",
        f"Camera.height: {height}\n",
        "\n",
        f"Camera.fps: {fps}\n",
        "# 喂进来的是 cv2 的 BGR。\n",
        "Camera.RGB: 0\n",
        "\n",
        f"Stereo.b: {_real(baseline_m)}\n",
        f"Stereo.ThDepth: {_STEREO_TH_DEPTH:.1f}\n",
        "\n",
        "# 0=静默；库里的默认值是 VERBOSITY_DEBUG，会给每帧打十几行。\n",
        "VerboseLevel: 0\n",
        "\n",
        "ORBextractor.nFeatures: 1200\n",
        "ORBextractor.scaleFactor: 1.2\n",
        "ORBextractor.nLevels: 8\n",
        "ORBextractor.iniThFAST: 20\n",
        "ORBextractor.minThFAST: 7\n",
        "\n",
        "Viewer.KeyFrameSize: 0.05\n",
        "Viewer.KeyFrameLineWidth: 1.0\n",
        "Viewer.GraphLineWidth: 0.9\n",
        "Viewer.PointSize: 2.0\n",
        "Viewer.CameraSize: 0.08\n",
        "Viewer.CameraLineWidth: 3.0\n",
        "Viewer.ViewpointX: 0.0\n",
        "Viewer.ViewpointY: -0.7\n",
        "Viewer.ViewpointZ: -1.8\n",
        "Viewer.ViewpointF: 500.0\n",
    ]
    if imu is not None:
        t_b_c1 = np.asarray(imu["T_b_c1"], dtype=np.float64).reshape(4, 4)
        lines.extend(
            [
                "\n",
                "# Visual-Inertial: parameter provenance is recorded by the caller.\n",
                f"IMU.NoiseGyro: {_real(float(imu['noise_gyro']))}\n",
                f"IMU.NoiseAcc: {_real(float(imu['noise_acc']))}\n",
                f"IMU.GyroWalk: {_real(float(imu['gyro_walk']))}\n",
                f"IMU.AccWalk: {_real(float(imu['acc_walk']))}\n",
                f"IMU.Frequency: {_real(float(imu['frequency_hz']))}\n",
                "IMU.InsertKFsWhenLost: 1\n",
                _matrix_yaml("IMU.T_b_c1", t_b_c1),
            ]
        )
    path.write_text("".join(lines), encoding="utf-8")


def emit_slam_settings(
    document: dict[str, Any],
    output_dir: Path,
    *,
    settings_id: int,
    settings_dir: Path,
    input_size: tuple[int, int],
    fps: int,
) -> dict[str, Any]:
    """
    按标定结果写 ORB-SLAM3 配置，并把 SLAM 侧约定回写进 ``document``。

    JSON 已保存目标校正 pinhole 内参；SLAM 必须使用同一输出尺寸，不再二次缩放。

    Args:
        document: ``stereo_calibration.json`` 的内容，会被就地补上 ``slam`` 段。
        input_size: 实际喂给 SLAM 的单眼 ``(width, height)``。

    Returns:
        更新后的 ``document``。
    """
    rectification = document["rectification"]
    calibrated_size = tuple(int(item) for item in rectification["output_size"])
    if input_size != calibrated_size:
        raise ValueError(
            f"SLAM 输入 {input_size} 必须等于预校正输出 {calibrated_size}；"
            "请重跑完整 stereo_calibration"
        )
    camera_matrix = np.asarray(rectification["camera_matrix"], dtype=np.float64)
    settings_path = Path(settings_dir) / f"{int(settings_id)}.yaml"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    write_slam_settings(
        settings_path,
        camera_matrix=camera_matrix,
        baseline_m=float(document["extrinsics"]["baseline_m"]),
        input_size=input_size,
        fps=int(fps),
        source=f"{document['processor']} on {Path(document['session_dir']).name}",
    )
    document["slam"] = {
        "settings_path": str(settings_path),
        "settings_id": int(settings_id),
        # 运行脚本必须把原始鱼眼 remap 到该尺寸
        "input_size": [int(input_size[0]), int(input_size[1])],
        "left_half": int(document["eye_layout"]["left_half"]),
        "right_half": int(document["eye_layout"]["right_half"]),
        "pre_rectified": True,
        "camera_model": "Rectified",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / _STEREO_CALIBRATION_NAME).write_text(
        json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[stereo] wrote {settings_path}（SLAM 输入 {input_size[0]}x{input_size[1]}）",
        flush=True,
    )
    return document


def _kannala_brandt_distortion(values: Any) -> np.ndarray:
    """把畸变系数补齐到 Kannala-Brandt 的 4 项。"""
    distortion = np.asarray(values, dtype=np.float64).reshape(-1)
    if distortion.size < 4:
        distortion = np.pad(distortion, (0, 4 - int(distortion.size)))
    return distortion[:4]


def _rectification_output_size(
    image_size: tuple[int, int], slam_new_width: int, slam_new_height: int
) -> tuple[int, int]:
    """SLAM 预校正输出尺寸；宽或高为 0 时沿用原图。"""
    if slam_new_width > 0 and slam_new_height > 0:
        return (int(slam_new_width), int(slam_new_height))
    return (int(image_size[0]), int(image_size[1]))


def session_eye_layout(output_dir: Path) -> dict[str, Any] | None:
    """读取本 session 已有标定里、符号一致的半幅左右。

    冻结路径不再用它覆盖设备 ``left_half``；只用来对照旧 JSON 是否和设备不一致。

    @param output_dir: processed session 目录。
    @returns: 旧标定半幅；没有可信半幅则 ``None``。
    """
    path = Path(output_dir) / _STEREO_CALIBRATION_NAME
    if not path.is_file():
        return None
    document = json.loads(path.read_text(encoding="utf-8"))
    layout = document.get("eye_layout")
    if not isinstance(layout, dict) or "left_half" not in layout:
        return None
    if not layout.get("sign_consistent", False):
        return None
    left_half = int(layout["left_half"])
    right_half = int(layout.get("right_half", 1 - left_half))
    if left_half not in (0, 1) or right_half != 1 - left_half:
        return None
    return {
        "left_half": left_half,
        "right_half": right_half,
        "criterion": "session_chessboard_sign_consistent",
        "views": layout.get("views"),
        "disparity_half0_minus_half1_px": layout.get(
            "disparity_half0_minus_half1_px"
        ),
        "sign_consistent": True,
    }


def document_from_device_stereo(
    session_dir: Path,
    profile: dict[str, Any],
    *,
    device_id: str,
    lens_fov_deg: dict[str, float],
    rectified_horizontal_fov_deg: float,
    slam_new_width: int,
    slam_new_height: int,
    eye_layout: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    用 ``device_config`` 冻结几何组装本 session 的 ``stereo_calibration.json``。

    内参、``T_right_left`` 与半幅都跟设备走；校正旋转 / 目标针孔按当前 SLAM
    输出尺寸现算。无棋盘角点时不写极线残差。

    Args:
        session_dir: 当前采集 session。
        profile: ``stereo_rig_for_device`` 返回的配置副本。
        device_id: 帽载编号。
        lens_fov_deg: 镜头规格 FOV。
        rectified_horizontal_fov_deg: 预校正 pinhole 水平 FOV。
        slam_new_width: SLAM 输入宽；0 表示原图宽。
        slam_new_height: SLAM 输入高；0 表示原图高。
        eye_layout: 仅测试覆盖半幅；``None`` 用 ``profile``。

    Returns:
        可落盘的 ``stereo_calibration.json`` 内容（尚无 ``slam`` 段）。
    """
    image_size = (
        int(profile["image_size"][0]),
        int(profile["image_size"][1]),
    )
    if eye_layout is not None and "left_half" in eye_layout:
        left_half = int(eye_layout["left_half"])
        right_half = int(eye_layout.get("right_half", 1 - left_half))
        layout_out = dict(eye_layout)
        layout_out["left_half"] = left_half
        layout_out["right_half"] = right_half
    else:
        left_half = int(profile["left_half"])
        right_half = int(profile.get("right_half", 1 - left_half))
        layout_out = {
            "left_half": left_half,
            "right_half": right_half,
            "criterion": "device_config",
        }
    intrinsics = copy.deepcopy(profile["intrinsics"])
    cameras: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for side in ("left", "right"):
        matrix = np.asarray(
            intrinsics[side]["camera_matrix"], dtype=np.float64
        )
        distortion = _kannala_brandt_distortion(intrinsics[side]["distortion"])
        intrinsics[side]["camera_matrix"] = matrix.tolist()
        intrinsics[side]["distortion"] = distortion.tolist()
        cameras[side] = (matrix, distortion)

    extrinsics = copy.deepcopy(profile["extrinsics"])
    rotation = np.asarray(extrinsics["rotation"], dtype=np.float64)
    translation = np.asarray(extrinsics["translation_m"], dtype=np.float64).reshape(3)
    right_to_left = transform(rotation, translation)
    left_to_right = inverse_transform(right_to_left)
    extrinsics["T_right_left"] = right_to_left.tolist()
    extrinsics["T_c1_c2_orbslam3"] = left_to_right.tolist()
    if "baseline_m" not in extrinsics:
        extrinsics["baseline_m"] = float(np.linalg.norm(translation))

    output_size = _rectification_output_size(
        image_size, slam_new_width, slam_new_height
    )
    rectification = rectification_report(
        cameras["left"],
        cameras["right"],
        rotation,
        translation,
        image_size,
        output_size,
        float(rectified_horizontal_fov_deg),
        {},
        {},
        [],
    )
    return {
        "schema_version": 2,
        "processor": "data.data_process.stereo_calibration",
        "session_dir": str(session_dir),
        "image_size": [int(image_size[0]), int(image_size[1])],
        "camera_model": str(profile.get("camera_model", "kannala_brandt_fisheye")),
        "lens_fov_deg": {key: float(value) for key, value in lens_fov_deg.items()},
        "calibration_source": {
            "kind": "device_config",
            "device_id": str(device_id),
            "source_session": profile.get("source_session"),
            "eye_layout_source": str(layout_out.get("criterion", "device_config")),
            "legacy_xz": legacy_xz_enabled(),
        },
        "eye_layout": layout_out,
        "intrinsics": intrinsics,
        "extrinsics": extrinsics,
        "rectification": rectification,
    }


def _save_stereo_document(
    document: dict[str, Any],
    output_dir: Path,
    *,
    slam_settings_id: int | None,
    slam_settings_dir: Path,
    slam_new_width: int,
    slam_new_height: int,
    slam_fps: int,
) -> dict[str, Any]:
    """写出 ``stereo_calibration.json``，并按需生成 ORB-SLAM3 yaml。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / _STEREO_CALIBRATION_NAME).write_text(
        json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[stereo] wrote {output_dir / _STEREO_CALIBRATION_NAME}", flush=True)
    if slam_settings_id is None:
        return document
    image_size = tuple(int(item) for item in document["image_size"])
    input_size = _rectification_output_size(
        image_size, slam_new_width, slam_new_height
    )
    return emit_slam_settings(
        document,
        output_dir,
        settings_id=int(slam_settings_id),
        settings_dir=Path(slam_settings_dir),
        input_size=input_size,
        fps=int(slam_fps),
    )


def try_device_stereo_calibration(
    session_dir: Path,
    output_dir: Path,
    *,
    lens_fov_deg: dict[str, float],
    rectified_horizontal_fov_deg: float,
    slam_settings_id: int | None,
    slam_settings_dir: Path,
    slam_new_width: int,
    slam_new_height: int,
    slam_fps: int,
    view_stride: int = 4,
) -> dict[str, Any] | None:
    """
    若开关打开且该帽载已有冻结内参，则写入本 session 标定文件。

    ``K/D/R/T`` 与半幅 ``left_half`` 都跟 ``device_config`` 走；旧 JSON 半幅不一致
    时只打警告，不覆盖设备值。

    Args:
        session_dir: 采集 session 目录。
        output_dir: processed session 目录。
        lens_fov_deg: 镜头规格 FOV。
        rectified_horizontal_fov_deg: 预校正 pinhole 水平 FOV。
        slam_settings_id: ORB-SLAM3 配置编号；``None`` 表示不写 yaml。
        slam_settings_dir: yaml 输出目录。
        slam_new_width: SLAM 输入宽。
        slam_new_height: SLAM 输入高。
        slam_fps: SLAM 假设帧率。
        view_stride: 写角点缓存时的抽帧间隔。

    Returns:
        复用成功则返回文档；开关关闭或该设备尚未填入则 ``None``。
    """
    if orb_legacy_xz_enabled():
        print("[stereo] legacy-xz: bypass device geometry; solve this session", flush=True)
        return None
    device_choice = os.environ.get(config.HEAD_DEVICE_ID_ENV, "").strip().lower()
    auto_device = device_choice == "auto"
    explicit_vi_device = (os.environ.get('EGOGARMENT_ORB_SENSOR', '').strip().lower() == 'imu_stereo'
                          and device_choice in {f'pi{i}' for i in range(1, 10)})
    if not config.use_device_stereo_calibration() and not auto_device and not explicit_vi_device:
        print(
            "[stereo] USE_DEVICE_STEREO=false，按本 session 棋盘现算",
            flush=True,
        )
        return None
    if auto_device or explicit_vi_device:
        from dataclasses import asdict
        from data.data_process.session_device_matching import match_session_stereo, REPORT_NAME

        board = BoardSpec()
        profile, metrics, layout, identity = match_session_stereo(
            session_dir, output_dir, board, view_stride,
            device_id=device_choice if explicit_vi_device else None)
        device_id = profile["device_id"]
        document = document_from_device_stereo(
            session_dir, profile, device_id=device_id, lens_fov_deg=lens_fov_deg,
            rectified_horizontal_fov_deg=rectified_horizontal_fov_deg,
            slam_new_width=slam_new_width, slam_new_height=slam_new_height,
            eye_layout=layout,
        )
        selected_package = profile["source_session"]
        document.update(board=asdict(board), calibration_validation=metrics,
                        package_eyes_swapped=profile["package_eyes_swapped"])
        document["calibration_source"].update(
            kind="device_intrinsics_session_extrinsics", selected_package=selected_package,
            extrinsics_policy="per_session_metric_board", physical_device_candidate=device_id,
            device_selection="explicit" if explicit_vi_device else "auto",
            identity=identity, match_report=str(output_dir / REPORT_NAME),
        )
        return _save_stereo_document(
            document, output_dir, slam_settings_id=slam_settings_id,
            slam_settings_dir=slam_settings_dir, slam_new_width=slam_new_width,
            slam_new_height=slam_new_height, slam_fps=slam_fps,
        )
    device_id = config.expected_head_device_id(session_dir, output_dir)
    from data.data_process.device_config import shared_calibration_for_device

    shared = shared_calibration_for_device(device_id)
    if shared is not None:
        from data.data_process.match_device_calibration import estimate_session_stereo
        from dataclasses import asdict

        board = BoardSpec()
        profile, metrics, layout = estimate_session_stereo(
            session_dir, output_dir, shared, board, view_stride
        )
        document = document_from_device_stereo(
            session_dir, profile, device_id=device_id, lens_fov_deg=lens_fov_deg,
            rectified_horizontal_fov_deg=rectified_horizontal_fov_deg,
            slam_new_width=slam_new_width, slam_new_height=slam_new_height,
            eye_layout={"left_half": profile["left_half"], "right_half": profile["right_half"],
                        "criterion": "session_disparity_and_package_QA", **layout},
        )
        document.update(board=asdict(board), calibration_validation=metrics,
                        package_eyes_swapped=profile["package_eyes_swapped"])
        document["calibration_source"].update(
            kind="device_intrinsics_session_extrinsics", selected_package=shared["selected_package"],
            extrinsics_policy="per_session_metric_board", physical_device_candidate=shared["device_id"],
        )
        print(f"[stereo] {device_id}: fixed {shared['selected_package']} K/D; "
              f"session left=half{profile['left_half']}, baseline={profile['extrinsics']['baseline_m']*1000:.3f}mm", flush=True)
        return _save_stereo_document(
            document, output_dir, slam_settings_id=slam_settings_id,
            slam_settings_dir=slam_settings_dir, slam_new_width=slam_new_width,
            slam_new_height=slam_new_height, slam_fps=slam_fps,
        )
    profile = stereo_rig_for_device(device_id)
    if profile is None:
        print(
            f"[stereo] device_config 尚无 {device_id} 内参，按本 session 棋盘现算",
            flush=True,
        )
        return None
    source = profile.get("source_session") or "device_config"
    frozen_half = int(profile["left_half"])
    print(
        f"[stereo] 使用 device_config[{device_id}] 冻结内参"
        f"（来源 {source}），跳过 stereoCalibrate / PnP；"
        f"半幅用设备 left_half={frozen_half}",
        flush=True,
    )
    previous = session_eye_layout(output_dir)
    if previous is not None:
        session_half = int(previous["left_half"])
        if session_half != frozen_half:
            print(
                f"[stereo] 本条旧标定 left_half={session_half}，"
                "device_id 可信，改跟设备走",
                flush=True,
            )
    document = document_from_device_stereo(
        session_dir,
        profile,
        device_id=device_id,
        lens_fov_deg=lens_fov_deg,
        rectified_horizontal_fov_deg=rectified_horizontal_fov_deg,
        slam_new_width=slam_new_width,
        slam_new_height=slam_new_height,
    )
    epipolar = document["rectification"].get("epipolar_error_px")
    print(
        f"[stereo] 校正后 f={document['rectification']['focal_px']:.1f} "
        f"主点={np.round(document['rectification']['principal_point_px'], 1).tolist()}"
        + (
            f" 极线误差 mean={epipolar['mean']:.3f}px"
            if epipolar
            else "（无角点，未算极线残差）"
        ),
        flush=True,
    )
    saved = _save_stereo_document(
        document,
        output_dir,
        slam_settings_id=slam_settings_id,
        slam_settings_dir=slam_settings_dir,
        slam_new_width=slam_new_width,
        slam_new_height=slam_new_height,
        slam_fps=slam_fps,
    )
    try:
        ensure_stereo_corners_cache(
            session_dir, output_dir, view_stride=view_stride
        )
    except (FileNotFoundError, ValueError) as exc:
        print(
            f"[stereo] 未写角点缓存（board 对齐时会补检）：{exc}",
            flush=True,
        )
    return saved


def _read_session_parameter(session_dir: Path) -> tuple[dict | None, str | None]:
    """Check ownership before exposing any intrinsics to candidate selection."""
    folder = session_dir / "Parameter"
    path = folder / _STEREO_CALIBRATION_NAME
    if not path.is_file():
        return None, "Parameter missing"
    try:
        manifest = folder / "reconstruction_parameters.json"
        if folder.is_symlink() or path.is_symlink() or manifest.is_symlink():
            raise ValueError("外部参数链接")
        payload = path.read_bytes()
        doc = json.loads(payload)
        if not isinstance(doc, dict):
            raise ValueError("无效双目参数")
        if manifest.is_file():
            binding = json.loads(manifest.read_bytes())
            if (Path(binding["session_path"]).name != session_dir.name
                    or binding["files_sha256"][path.name] != hashlib.sha256(payload).hexdigest()):
                raise ValueError("Parameter 的会话或文件摘要不符")
        elif Path(doc.get("session_dir", "")).name != session_dir.name:
            raise ValueError("无法确认双目参数所属的会话")
        return doc, None
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        return None, str(exc)


def calibrate_stereo(
    session_dir: Path,
    output_dir: Path,
    *,
    view_stride: int,
    radial_terms: int,
    lens_fov_deg: dict[str, float],
    rectified_horizontal_fov_deg: float,
    slam_settings_id: int | None,
    slam_settings_dir: Path,
    slam_new_width: int,
    slam_new_height: int,
    slam_fps: int,
) -> dict[str, Any]:
    """
    解双目内外参并落盘。

    只按本 session 棋盘现算，设备编号不参与选参。
    ORB ``--legacy-xz`` 用 SB NORMALIZE 重检并只拟合 stride 帧；K/D/R/T 都现算，
    T-pose 补检只供 PnP 使用，跳过设备复用与小板冻结。

    Args:
        session_dir: 采集 session 目录。
        output_dir: 输出目录（与 ``imu_process`` / ``camera_calibration`` 同一个）。
        view_stride: 标定段抽帧间隔。
        radial_terms: 每只眼解几个 Kannala-Brandt 径向项。
        lens_fov_deg: 镜头规格的水平、垂直、对角 FOV。
        rectified_horizontal_fov_deg: 输出 pinhole 图的水平 FOV。
        slam_settings_id: 要写的 ORB-SLAM3 配置编号；``None`` 表示不写。

    Returns:
        写入 ``stereo_calibration.json`` 的内容。
    """
    config.assert_processed_dir_matches_session(
        session_dir, output_dir, check_stereo_device=False
    )
    board = BoardSpec()
    frame_utc = load_calibration_frame_utc(session_dir)
    tpose_frames = tpose_window_video_frames(output_dir, frame_utc)
    wanted = stereo_detection_frames(frame_utc, view_stride, tpose_frames)
    stride_count = len(range(0, len(frame_utc), max(1, view_stride)))
    extra = len(wanted) - stride_count
    print(
        f"[stereo] 标定段 {len(frame_utc)} 帧，stride 抽 {stride_count} 帧"
        + (f"，并入 T-pose 窗 {extra} 帧" if extra else "")
        + f"，共检 {len(wanted)} 帧",
        flush=True,
    )

    workers = 1 if orb_legacy_xz_enabled() else _step02_workers()
    corners, image_size, flipped = load_or_detect_corners(
        session_dir, output_dir, board, wanted, len(frame_utc), view_stride,
        workers=workers,
    )
    if orb_legacy_xz_enabled():
        # T-pose views remain cached for PnP; the old intrinsic fit used only the stride grid.
        fit_frames = set(range(0, len(frame_utc), max(1, int(view_stride))))
        corners = {
            half: {index: points for index, points in views.items() if index in fit_frames}
            for half, views in corners.items()
        }
    common = sorted(set(corners[0]) & set(corners[1]))
    print(
        f"[stereo] half0 检出 {len(corners[0])}，half1 检出 {len(corners[1])}，"
        f"共同 {len(common)}；角点顺序归一 {flipped}",
        flush=True,
    )

    left_half, handedness = identify_left_half(corners, common)
    right_half = 1 - left_half
    print(
        f"[stereo] 物理左眼 = half{left_half}（视差 half0-half1 均值 "
        f"{handedness['disparity_half0_minus_half1_px']['mean']:+.1f} px）",
        flush=True,
    )

    left_corners, right_corners = corners[left_half], corners[right_half]
    median_width = median_board_width_px(left_corners, common)
    width_frac = (
        median_width / float(image_size[0]) if image_size[0] else 0.0
    )
    calibration_source = {
        "kind": "session_chessboard",
        "legacy_xz": legacy_xz_enabled(),
    }
    if orb_legacy_xz_enabled():
        calibration_source.update(
            compatibility_profile=LEGACY_XZ_PROFILE,
            intrinsic_initialization="opencv_default_without_intrinsic_guess",
            corner_detector="sb_normalize_v1",
            fit_frame_policy="stride_only",
            view_stride=int(view_stride),
            radial_terms=int(radial_terms),
            detection_frames=sorted(wanted),
            fit_frames={str(half): sorted(views) for half, views in corners.items()},
        )
        print("[stereo] legacy-xz: solve session K/D/R/T with historical initialization", flush=True)
    if width_frac < _MIN_BOARD_WIDTH_FRAC_FOR_INTRINSICS:
        print(
            f"[stereo] 前缀棋盘中位宽度 {median_width:.0f}px"
            f"（{width_frac:.1%} 画幅），且无冻结内参，仍尝试本场解 K",
            flush=True,
        )
    intrinsics = {}
    cameras = {}
    sides = {"left": left_corners, "right": right_corners}

    def solve_eye(side):
        views = sides[side]
        return estimate_eye_intrinsics(views, sorted(views), image_size, board, radial_terms)

    if workers > 1:
        print("[stereo] 左右眼内参并行求解", flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            solutions = list(pool.map(solve_eye, sides))
    else:
        solutions = map(solve_eye, sides)
    for side, (matrix, distortion, rms) in zip(sides, solutions):
        frames = sorted(sides[side])
        cameras[side] = (matrix, distortion)
        intrinsics[side] = {
            "model": "kannala_brandt_fisheye",
            "camera_matrix": matrix.tolist(),
            "distortion": distortion.tolist(),
            "views": len(frames),
            "rms_reprojection_px": rms,
            "fitted_radial_terms": int(radial_terms),
        }
        print(
            f"[stereo] {side:5s} f=({matrix[0, 0]:.1f},{matrix[1, 1]:.1f})px "
            f"k=({distortion[0]:+.4f},{distortion[1]:+.4f}) "
            f"rms={rms:.3f}px（{len(frames)} 视角）",
            flush=True,
        )

    object_points = [
        board.object_points().astype(np.float64).reshape(-1, 1, 3)
        for _ in common
    ]
    stereo_result = cv2.fisheye.stereoCalibrate(
        object_points,
        [left_corners[index].astype(np.float64) for index in common],
        [right_corners[index].astype(np.float64) for index in common],
        cameras["left"][0],
        cameras["left"][1],
        cameras["right"][0],
        cameras["right"][1],
        image_size,
        flags=(
            cv2.fisheye.CALIB_FIX_INTRINSIC
            | cv2.fisheye.CALIB_FIX_SKEW
            | cv2.fisheye.CALIB_FIX_K3
            | cv2.fisheye.CALIB_FIX_K4
        ),
        criteria=(
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            200,
            1e-8,
        ),
    )
    rms = float(stereo_result[0])
    rotation = np.asarray(stereo_result[5], dtype=np.float64)
    # BoardSpec.object_points() is already in metres. Preserve the entire fitted vector.
    translation = np.asarray(stereo_result[6], dtype=np.float64).reshape(3)
    baseline = float(np.linalg.norm(translation))
    if not np.isfinite(baseline) or baseline <= 0:
        raise ValueError("双目标定未得到有限、非零的光心间距")
    tilt_deg = float(
        np.degrees(np.arctan2(abs(translation[2]), abs(translation[0])))
    )
    print(
        f"[stereo] fisheye stereoCalibrate rms={rms:.3f}px，棋盘标定基线 "
        f"{baseline * 1000:.2f}mm，"
        f"T={translation.round(4)}，偏离光轴垂面 {tilt_deg:.1f}°",
        flush=True,
    )

    pnp = cross_check_by_pnp(
        left_corners, right_corners, common, cameras["left"], cameras["right"], board
    )
    pnp_translation = np.asarray(pnp["translation_m"])
    print(
        f"[stereo] PnP 复核 baseline={pnp['baseline_m'] * 1000:.2f}mm "
        f"T={pnp_translation.round(4)} ±{np.asarray(pnp['translation_std_m']).round(4)}",
        flush=True,
    )
    disagreement = {
        "rotation_deg": geodesic_deg(rotation, np.asarray(pnp["rotation"])),
        "translation_m": (pnp_translation - translation).tolist(),
        "baseline_m": float(pnp["baseline_m"] - baseline),
    }
    print(
        f"[stereo] 两法差异：旋转 {disagreement['rotation_deg']:.3f}°，"
        f"基线 {disagreement['baseline_m'] * 1000:+.2f}mm",
        flush=True,
    )

    rectification = rectification_report(
        cameras["left"], cameras["right"], rotation, translation,
        image_size,
        (int(slam_new_width), int(slam_new_height)),
        float(rectified_horizontal_fov_deg),
        left_corners,
        right_corners,
        common,
    )
    epipolar = rectification.get("epipolar_error_px") or {}
    print(
        f"[stereo] 校正后 f={rectification['focal_px']:.1f} "
        f"主点={np.round(rectification['principal_point_px'], 1).tolist()} "
        + (
            f"极线误差 mean={epipolar['mean']:.3f}px "
            f"p95={epipolar['p95']:.3f}px max={epipolar['max']:.3f}px"
            if epipolar
            else "（无角点，未算极线残差）"
        ),
        flush=True,
    )

    # ORB-SLAM3 的 Tlr 把右相机系点变到左相机系，与 stereoCalibrate 的 (R,T) 互逆
    right_to_left = transform(rotation, translation)
    left_to_right = inverse_transform(right_to_left)

    document = {
        "schema_version": 2,
        "processor": "data.data_process.stereo_calibration",
        "session_dir": str(session_dir),
        "image_size": [int(image_size[0]), int(image_size[1])],
        "camera_model": "kannala_brandt_fisheye",
        "lens_fov_deg": {
            key: float(value) for key, value in lens_fov_deg.items()
        },
        "calibration_source": calibration_source,
        "eye_layout": handedness,
        "intrinsics": intrinsics,
        "extrinsics": {
            "convention": "T_right_left maps a point from the left camera frame to the right",
            "method": "fisheye_stereo_calibrate_metric_board",
            "views": len(common),
            "rms_reprojection_px": float(rms),
            "rotation": rotation.tolist(),
            "translation_m": translation.tolist(),
            "baseline_m": baseline,
            "estimated_translation_m": translation.tolist(),
            "estimated_baseline_m": baseline,
            "baseline_source": "session_chessboard",
            "baseline_tilt_from_optical_plane_deg": tilt_deg,
            "T_right_left": right_to_left.tolist(),
            "T_c1_c2_orbslam3": left_to_right.tolist(),
        },
        "cross_check_pnp": pnp,
        "disagreement_stereo_calibrate_vs_pnp": disagreement,
        "rectification": rectification,
        "board": asdict(board),
    }
    if not orb_legacy_xz_enabled():
        from data.data_process.stereo_calibration_selfcheck import verify_board_baseline
        verify_board_baseline(session_dir, output_dir, document, board, fitted=corners)
    saved = _save_stereo_document(
        document,
        output_dir,
        slam_settings_id=slam_settings_id,
        slam_settings_dir=slam_settings_dir,
        slam_new_width=slam_new_width,
        slam_new_height=slam_new_height,
        slam_fps=slam_fps,
    )
    return enforce_epipolar_selfcheck(
        session_dir, output_dir, saved, view_stride=int(view_stride)
    )


def main(*, use_parameter: bool = True) -> None:
    """按文件顶部 ``RUN`` 配置执行双目标定。"""
    cfg = RUN
    output_dir = Path(cfg["output_dir"])
    settings_dir = resolve_slam_settings_dir(output_dir, cfg["slam_settings_dir"])
    if cfg["settings_only"]:
        # 只想改 SLAM 侧参数（分辨率、ORB 阈值）时不必重解标定
        document = json.loads(
            (output_dir / _STEREO_CALIBRATION_NAME).read_text(encoding="utf-8")
        )
        if orb_legacy_xz_enabled():
            require_stereo_compatibility(document)
        emit_slam_settings(
            document,
            output_dir,
            settings_id=int(cfg["slam_settings_id"]),
            settings_dir=settings_dir,
            input_size=(int(cfg["slam_new_width"]), int(cfg["slam_new_height"])),
            fps=int(cfg["slam_fps"]),
        )
        return
    if not orb_legacy_xz_enabled():
        from data.data_process.stereo_parameter_selection import select_session
        session_dir = Path(cfg["session_dir"])
        config.assert_processed_dir_matches_session(session_dir, output_dir, check_stereo_device=False)
        parameter, reason = _read_session_parameter(session_dir) if use_parameter else (None, "disabled")
        select_session(session_dir, output_dir, BoardSpec(), parameter, cfg=cfg, rejected_input=reason)
        return
    document = calibrate_stereo(
        Path(cfg["session_dir"]),
        Path(cfg["output_dir"]),
        view_stride=int(cfg["view_stride"]),
        radial_terms=int(cfg["radial_terms"]),
        lens_fov_deg={
            str(key): float(value) for key, value in cfg["lens_fov_deg"].items()
        },
        rectified_horizontal_fov_deg=float(
            cfg["rectified_horizontal_fov_deg"]
        ),
        slam_settings_id=cfg["slam_settings_id"],
        slam_settings_dir=settings_dir,
        slam_new_width=int(cfg["slam_new_width"]),
        slam_new_height=int(cfg["slam_new_height"]),
        slam_fps=int(cfg["slam_fps"]),
    )
    print(json.dumps(document["extrinsics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
