"""从标定环节的双目视频估计 ``smpl_root_camera`` 外参。

处理链路：

1. 按 ``frames_synced.csv`` 的标定前缀给 ``calibration_stereo.mkv``
   的每一帧配上统一 UTC；
2. 默认 ``extrinsics_camera_model="fisheye"``：内参直接复用
   ``stereo_calibration.json``（Step 02 结果），
   **不再**用本 session 棋盘解 K。   T-pose 窗先按 KB 把半幅去畸变并做 CLAHE
   再检棋盘：先 ``P=K``（板完整时格子更大），失败再换
   ``estimateNewCameraMatrixForUndistortRectify(balance=0)``（板贴上沿时
   ``P=K`` 会裁掉一行）。角点映回原鱼眼像素做 PnP。
   ``extrinsics_camera_model="pinhole"``
   才走历史路径：在畸变原图上抽样解针孔内参；
3. 在 **V1 用过的同一个 T-pose 标定窗口**内做 PnP，得到板→相机外参；
   主眼检出不足时，用另一只眼的 PnP 经 ``stereo_calibration.json`` 的
   ``T_right_left`` 刚体变换到主眼（窗口仍是 IMU T-pose 窗，不改用结尾静止）；
4. 按棋盘/脚跟/SMPL 约定写出 ``camera_smpl_calibration.json``
   （含 ``smpl_root_camera``，与历史在线标定同一套几何）。

第 3 步是整条链路的关键：``imu_process`` 的 T-pose 窗口与本视频落在同一段静止站立上，
所以解出的 ``smpl_root_camera`` 与 ``imu_calibration.pt`` 定义的 SMPL root 系自洽。

几何真值只维护 ``stereo_calibration.json`` 的 Kannala-Brandt；PnP 与
HaMeR 虚拟针孔同口径。``camera_smpl_calibration.json`` 里的
``camera_matrix`` 在鱼眼路径下就是这份 KB，不再另解针孔近似。

改文件顶部 ``RUN`` 后直接运行（不接受命令行参数）::

    python -m data.data_process.camera_calibration
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from contextlib import closing
from dataclasses import dataclass
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from threading import local
from typing import Any, Iterator

import cv2
import numpy as np

# 支持在 IDE 中直接运行本文件，而不要求预先配置 PYTHONPATH。
_WORKSPACE = Path(__file__).resolve().parent.parent.parent
if str(_WORKSPACE) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE))

from data.data_process import config
from data.data_process.calibration_mjpeg import SelectionUnavailable, selected_mjpeg
from data.data_process.fisheye_intrinsics import (
    FisheyeIntrinsics,
    load_fisheye_intrinsics,
    physical_eye_for_half,
)
from data.data_process.frames_synced import load_calibration_segment_utc
from session_config import capture_session_dir, processed_session_dir

# ---------------------------------------------------------------------------
# 运行配置：改这里，然后直接 python -m data.data_process.camera_calibration
# ---------------------------------------------------------------------------
RUN = dict(
    session_dir=capture_session_dir(),
    output_dir=processed_session_dir(),
    # 落盘的是这只眼；另一只眼只算来做一致性抽检。
    eye=config.STEREO_EYE_INDEX,
    cross_check_other_eye=True,
    intrinsics_view_stride=config.INTRINSICS_VIEW_STRIDE,
    intrinsics_radial_terms=config.INTRINSICS_RADIAL_TERMS,
    # 落盘几张重投影叠加图供目视抽检；0 表示不出图。
    overlay_frames=3,
    # 解板外参用哪套相机模型。"fisheye" 复用 stereo_calibration.json 的
    # Kannala-Brandt 内参，与 HaMeR 虚拟针孔同口径，smpl_root_camera 才和 HaMeR
    # 的相机系对得上；"pinhole" 是历史路径，针孔近似的标定 rms 约为 KB 的三倍，
    # 模型误差会直接进到外参旋转里。
    extrinsics_camera_model="fisheye",
)

_STEREO_CALIBRATION_NAME = "stereo_calibration.json"


def _json_default(value: Any) -> Any:
    """让 ``json.dumps`` 能序列化 numpy 标量与数组。"""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


@dataclass(frozen=True)
class BoardSpec:
    """标定板几何。

    板坐标系：``+X`` 向右、``+Y`` 沿板向上、``+Z`` 指向板面外；原点在首内角。
    平放时首行在远离受试者的一边，``+Y`` 指向远端、``+Z`` 朝天。
    OpenCV 的像素行向下，所以物点的行方向取负 ``Y``。
    """

    inner_cols: int = config.BOARD_INNER_COLS
    inner_rows: int = config.BOARD_INNER_ROWS
    square_size_m: float = config.BOARD_SQUARE_SIZE_M
    first_inner_corner_height_m: float = config.BOARD_FIRST_INNER_CORNER_HEIGHT_M
    heel_midpoint_wall_distance_m: float = config.BOARD_HEEL_MIDPOINT_WALL_DISTANCE_M
    placement: str = config.BOARD_PLACEMENT
    heel_midpoint_board_center_distance_m: float = config.BOARD_HEEL_MIDPOINT_BOARD_CENTER_DISTANCE_M

    def __post_init__(self) -> None:
        if self.placement not in ("vertical", "floor"):
            raise ValueError(f"unknown board placement {self.placement!r}")
        if self.placement == "floor" and (
            not np.isfinite(self.heel_midpoint_board_center_distance_m)
            or self.heel_midpoint_board_center_distance_m <= 0.0
        ):
            raise ValueError("floor board requires a positive heel-to-centre distance")

    @classmethod
    def from_dict(cls, board: dict[str, Any], *, pattern_only: bool = False) -> BoardSpec:
        """Restore geometry; PnP may read a grid without mounting information."""
        pattern = dict(
            inner_cols=int(board["inner_cols"]),
            inner_rows=int(board["inner_rows"]),
            square_size_m=float(board["square_size_m"]),
        )
        if pattern_only:
            return cls(**pattern)
        return cls(
            **pattern,
            first_inner_corner_height_m=float(board["first_inner_corner_height_m"]),
            heel_midpoint_wall_distance_m=(0.0 if board.get("placement") == "floor"
                                           else float(board["heel_midpoint_wall_distance_m"])),
            placement=str(board.get("placement", "vertical")),
            heel_midpoint_board_center_distance_m=(float(board["heel_midpoint_board_center_distance_m"])
                                                   if board.get("placement") == "floor" else 0.0),
        )

    def gravity_up_axis(self) -> np.ndarray:
        return np.array([0.0, 0.0, 1.0] if self.placement == "floor" else [0.0, 1.0, 0.0])

    def geometric_center(self) -> np.ndarray:
        return np.array([
            (self.inner_cols - 1) * self.square_size_m / 2.0,
            -(self.inner_rows - 1) * self.square_size_m / 2.0,
            0.0,
        ])

    @property
    def pattern(self) -> tuple[int, int]:
        """``findChessboardCornersSB`` 要的 ``(cols, rows)``，单位是**内角**不是方格。"""
        return self.inner_cols, self.inner_rows

    @property
    def squares(self) -> tuple[int, int]:
        """板面的方格数；比内角数各多 1，现场规格表通常报的是这个。"""
        return self.inner_cols + 1, self.inner_rows + 1

    def object_points(self) -> np.ndarray:
        """
        生成板坐标系下的内角点。

        Returns:
            ``[inner_cols*inner_rows, 3]`` float32，行优先，与角点检测顺序一致。
        """
        cols, rows = np.meshgrid(np.arange(self.inner_cols), np.arange(self.inner_rows))
        points = np.column_stack(
            (cols.ravel(), -rows.ravel(), np.zeros(self.inner_cols * self.inner_rows))
        )
        return (points * self.square_size_m).astype(np.float32)

    def board_foot_transform(self) -> np.ndarray:
        """
        脚跟中点系 → 板系的刚体变换 ``T_B_F``。

        竖板时受试者前向/右向与板的 ``+Z`` / ``+X`` 相反，即绕 ``Y`` 转 180°。
        平放时脚跟系的上向为板 ``+Z``、前向为板 ``+Y``，站位正对几何中心。

        Returns:
            ``[4,4]`` float64。
        """
        if self.placement == "floor":
            heel = self.geometric_center()
            heel[1] -= self.heel_midpoint_board_center_distance_m
            heel[2] = -self.first_inner_corner_height_m
            # Foot +Y is board +Z; foot forward +Z points towards the far row.
            return transform(
                [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
                heel,
            )
        return transform(
            np.diag((-1.0, 1.0, -1.0)),
            (0.0, -self.first_inner_corner_height_m, self.heel_midpoint_wall_distance_m),
        )


def transform(rotation=None, translation=None) -> np.ndarray:
    """把旋转与平移组装成齐次变换。"""
    value = np.eye(4, dtype=np.float64)
    if rotation is not None:
        value[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    if translation is not None:
        value[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return value


def inverse_transform(value: np.ndarray) -> np.ndarray:
    """求齐次变换的逆，不走通用矩阵求逆。"""
    value = np.asarray(value, dtype=np.float64).reshape(4, 4)
    rotation = value[:3, :3]
    return transform(rotation.T, -rotation.T @ value[:3, 3])


def mean_rotation(rotations: np.ndarray) -> np.ndarray:
    """
    对一组旋转做 chordal 均值并投影回 SO(3)。

    Args:
        rotations: ``[N,3,3]``。

    Returns:
        ``[3,3]`` 右手正交矩阵。
    """
    rotations = np.asarray(rotations, dtype=np.float64).reshape(-1, 3, 3)
    if len(rotations) == 0:
        raise ValueError("at least one rotation is required")
    left, _, right = np.linalg.svd(rotations.mean(axis=0))
    result = left @ right
    if np.linalg.det(result) < 0.0:
        left[:, -1] *= -1.0
        result = left @ right
    return result


def geodesic_deg(first: np.ndarray, second: np.ndarray) -> float:
    """两个旋转之间的测地角（度）。"""
    relative = np.asarray(first, dtype=np.float64).T @ np.asarray(second, dtype=np.float64)
    return float(np.degrees(np.arccos(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))))


def load_calibration_frame_utc(session_dir: Path) -> np.ndarray:
    """
    读取与 ``calibration_stereo.mkv`` 对齐的逐帧 UTC。

    兼容两种布局：
    * 旧：``frames_synced`` 前缀即标定段；
    * 新：标定视频独立，UTC 来自 ``calibration_frames.csv``。
    """
    return load_calibration_segment_utc(session_dir)


def load_tpose_window_utc(output_dir: Path) -> tuple[int, int, dict[str, Any]]:
    """
    读取 V1 用过的 T-pose 标定窗口的绝对时间。

    Args:
        output_dir: ``imu_process`` 的输出目录。

    Returns:
        ``(start_utc_ns, end_utc_ns, tpose_selection)``。
    """
    path = output_dir / config.IMU_METADATA_NAME
    if not path.exists():
        raise FileNotFoundError(
            f"{path} 不存在；请先跑 python -m data.data_process.imu_process"
        )
    metadata = json.loads(path.read_text(encoding="utf-8"))
    selection = metadata.get("tpose_selection")
    if not isinstance(selection, dict) or "window_start_utc_ns" not in selection:
        raise ValueError(
            f"{path} 的 tpose_selection 缺少 window_start_utc_ns；"
            "请重跑 python -m data.data_process.imu_process 以补写绝对时间"
        )
    return (
        int(selection["window_start_utc_ns"]),
        int(selection["window_end_utc_ns"]),
        selection,
    )


def split_eye(frame: np.ndarray, eye: int) -> np.ndarray:
    """从并排双目帧里取出一只眼的灰度图。"""
    if frame.ndim != 3 or frame.shape[1] % 2 != 0:
        raise ValueError(f"expected a side-by-side colour frame, got {frame.shape}")
    half = frame.shape[1] // 2
    image = frame[:, :half] if eye == 0 else frame[:, half:]
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def iterate_frames(video_path: Path, expected_frames: int) -> Iterator[tuple[int, np.ndarray]]:
    """
    顺序解码视频。

    ``CAP_PROP_FRAME_COUNT`` 对本批 MJPEG 是按时长估的（偏大），因此按实际解码数校验。

    Args:
        video_path: 视频路径。
        expected_frames: 期望帧数，与 CSV 行数对齐。

    Yields:
        ``(frame_index, bgr_frame)``。
    """
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield index, frame
            index += 1
    finally:
        capture.release()
    if index != expected_frames:
        raise ValueError(
            f"{video_path} 解出 {index} 帧，但 frames_synced.csv 标定段有 "
            f"{expected_frames} 行；两者必须一一对应"
        )


def detect_on_selected_frames(video, expected_frames, wanted, detect):
    """Run a fresh detector on fallback, never mixing results of two decoders."""
    if wanted and len(wanted) < expected_frames:
        try:
            with closing(selected_mjpeg(video, expected_frames, wanted)) as frames:
                result = detect(frames)
            print(f"[cal] MJPEG 选择性解码 {len(wanted)}/{expected_frames} 帧", flush=True)
            return result
        except SelectionUnavailable as exc:
            print(f"[cal] MJPEG 选择性解码不可用，改为全解码重检：{exc}", flush=True)
    with closing(iterate_frames(video, expected_frames)) as frames:
        return detect((i, frame) for i, frame in frames if i in wanted)


def normalise_corner_order(corners: np.ndarray, board: BoardSpec) -> tuple[np.ndarray, bool]:
    """
    把角点顺序归一到「物点首行出现在画面上方」。

    ``findChessboardCornersSB`` 对棋盘格只能定到绕板法向 180° 的歧义（本板
    ``inner_cols != inner_rows``，不存在转置歧义）。帽载相机正立时，竖板的上边或
    平放板的远端首行应在画面上方，否则整串角点倒序，等价于把板系
    绕法向转 180°，会让 ``board_foot`` 约定里的「上」变成「下」，最终外参错约 180°。

    Args:
        corners: ``[N,1,2]`` 检出角点，行优先。
        board: 标定板几何。

    Returns:
        ``(corners, flipped)``。
    """
    rows = corners.reshape(board.inner_rows, board.inner_cols, 2)
    if rows[0, :, 1].mean() > rows[-1, :, 1].mean():
        return corners[::-1].copy(), True
    return corners, False


def fisheye_detect_projection_matrix(
    fisheye: FisheyeIntrinsics,
    *,
    balance: float = 0.0,
) -> np.ndarray:
    """
    计算检测用去畸变的新针孔 ``P``。

    直接 ``P=K`` 会保留标定焦距、把有效视野裁出画幅。帽载 T-pose 里墙板贴着
    鱼眼画面上沿时，顶上一行方格会消失，``11×8`` 内角整段 0 检出。
    ``balance=0`` 会略缩小焦距，把有效鱼眼视野装进同一画幅。

    Args:
        fisheye: 该半幅的 KB 内参。
        balance: ``0`` 只保留有效内接矩形，``1`` 保留全部源像素。

    Returns:
        ``3×3`` 去畸变投影矩阵。
    """
    return cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        fisheye.camera_matrix,
        fisheye.distortion,
        fisheye.image_size,
        np.eye(3),
        balance=float(balance),
        new_size=fisheye.image_size,
    )


def fisheye_undistort_maps(
    fisheye: FisheyeIntrinsics,
    *,
    projection_matrix: np.ndarray | None = None,
    balance: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    构造检测用鱼眼去畸变 remap。

    默认不用 ``P=K``，见 :func:`fisheye_detect_projection_matrix`。角点必须用
    同一套 ``P`` 映回原鱼眼像素后再做 KB PnP。

    Args:
        fisheye: 该半幅的 KB 内参。
        projection_matrix: 去畸变投影 ``P``；``None`` 时按 ``balance`` 估计。
        balance: 仅在未给 ``projection_matrix`` 时生效。

    Returns:
        ``(map_x, map_y, projection_matrix)``，供 ``cv2.remap`` 与角点回映。
    """
    projection = (
        np.asarray(projection_matrix, dtype=np.float64).reshape(3, 3)
        if projection_matrix is not None
        else fisheye_detect_projection_matrix(fisheye, balance=balance)
    )
    map_x, map_y = cv2.fisheye.initUndistortRectifyMap(
        fisheye.camera_matrix,
        fisheye.distortion,
        np.eye(3),
        projection,
        fisheye.image_size,
        cv2.CV_16SC2,
    )
    return map_x, map_y, projection


def fisheye_detection_undistort_maps(
    fisheye: FisheyeIntrinsics,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    准备检测用的去畸变 remap 候选。

    ``P=K`` 棋盘更大，板完全落在画幅内时更稳（如 pi1 / 175248）。板贴鱼眼
    上沿时 ``P=K`` 会裁掉一行，这时必须换 ``balance=0`` 的更宽视野
    （如 pi2 / 174102）。两套 ``P`` 焦距差不到 2% 时只保留 ``P=K``。

    Args:
        fisheye: 该半幅的 KB 内参。

    Returns:
        ``[(map_x, map_y, P), ...]``，按尝试顺序排列。
    """
    primary = fisheye_undistort_maps(
        fisheye, projection_matrix=fisheye.camera_matrix
    )
    variants = [primary]
    wide = fisheye_undistort_maps(fisheye, balance=0.0)
    primary_fx = float(primary[2][0, 0])
    wide_fx = float(wide[2][0, 0])
    if primary_fx > 0.0 and abs(wide_fx - primary_fx) / primary_fx > 0.02:
        variants.append(wide)
    return variants


def undistorted_pixels_to_fisheye(
    points: np.ndarray,
    fisheye: FisheyeIntrinsics,
    projection_matrix: np.ndarray | None = None,
) -> np.ndarray:
    """
    把去畸变图上的像素映回原鱼眼像素。

    ``cv2.fisheye.distortPoints`` 假定输入已在归一化平面，因此先乘 ``P^{-1}``。
    未给 ``projection_matrix`` 时按历史口径 ``P=K``。

    Args:
        points: 去畸变图上的角点，``[N,1,2]`` 或 ``[N,2]``。
        fisheye: 用于去畸变的同一套 KB 内参。
        projection_matrix: 检测 remap 用的 ``P``；``None`` 表示 ``P=K``。

    Returns:
        ``[N,1,2]`` float32 原图像素。
    """
    pixels = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    projection = (
        np.asarray(projection_matrix, dtype=np.float64).reshape(3, 3)
        if projection_matrix is not None
        else np.asarray(fisheye.camera_matrix, dtype=np.float64).reshape(3, 3)
    )
    homogeneous = np.column_stack((pixels, np.ones(len(pixels))))
    normalized = (np.linalg.inv(projection) @ homogeneous.T).T[:, :2]
    distorted = cv2.fisheye.distortPoints(
        normalized.reshape(-1, 1, 2),
        fisheye.camera_matrix,
        fisheye.distortion,
    )
    return distorted.reshape(-1, 1, 2).astype(np.float32)


def _step07_workers(frame_count: int) -> int:
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    allocation = int(os.environ.get("SLURM_CPUS_PER_TASK") or available)
    requested = int(os.environ.get("EGOGARMENT_STEP07_WORKERS") or 12)
    return max(1, min(12, requested, available, allocation, frame_count))


def _ordered_detections(frames, detect, workers):
    """Bound retained video frames and merge worker results in decode order."""
    if workers == 1:
        yield from map(detect, frames)
        return
    previous = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = deque()
            for frame in frames:
                pending.append(pool.submit(detect, frame))
                if len(pending) >= 2 * workers:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
    finally:
        cv2.setNumThreads(previous)


def detect_corners(
    session_dir: Path,
    board: BoardSpec,
    eyes: tuple[int, ...],
    wanted: set[int],
    expected_frames: int,
    *,
    require_detections: bool = True,
    fisheye_by_eye: dict[int, FisheyeIntrinsics] | None = None,
    raw_sb_only: bool = False,
) -> tuple[dict[int, dict[int, np.ndarray]], tuple[int, int], dict[int, int]]:
    """
    在指定帧上检测棋盘格内角点，并归一化角点顺序。

    对 MJPEG 只解码指定帧，两眼共用同一帧。未给 ``fisheye_by_eye``
    时在畸变原图上检（双目标定解 K 必须如此）。给了 KB 时先 ``P=K`` 去畸变 +
    CLAHE，失败再换 ``balance=0`` 宽视野；角点映回原鱼眼像素，后续 PnP 仍走
    Kannala-Brandt。2 m T-pose 只去畸变经常仍 0 检出。

    Args:
        session_dir: 采集 session 目录。
        board: 标定板几何。
        eyes: 要处理的眼别索引。
        wanted: 需要检测的帧号。
        expected_frames: 标定段帧数。
        require_detections: 为真时，所有请求半幅都 0 检出则报错。增量补检
            T-pose 窗时应为假，因为某一半幅在静止窗内可能本来就看不见板。
        fisheye_by_eye: 半幅 → KB 内参；``None`` 表示不去畸变。
        raw_sb_only: 原鱼眼只跑历史 SB NORMALIZE；用于复现旧双目标定采样。

    Returns:
        ``({eye: {frame_index: [N,1,2] float32}}, (width, height), {eye: flipped_count})``。
        角点始终是**原鱼眼半幅**像素。
    """
    video_path = session_dir / config.SESSION_CALIBRATION_VIDEO_NAME
    if not video_path.exists():
        raise FileNotFoundError(video_path)
    undistort_maps: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    state = local()
    if fisheye_by_eye:
        for eye, fisheye in fisheye_by_eye.items():
            undistort_maps[eye] = fisheye_detection_undistort_maps(fisheye)

    def detect_frame(item):
        index, frame = item
        if undistort_maps and not hasattr(state, "clahe"):
            state.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        clahe = getattr(state, "clahe", None)
        detections = []
        for eye in eyes:
            gray = split_eye(frame, eye)
            fallback = False
            found = False
            points: np.ndarray | None = None
            used_projection: np.ndarray | None = None
            if eye in undistort_maps:
                variants = undistort_maps[eye]
                for i, (map_x, map_y, projection) in enumerate(variants):
                    detect_gray = cv2.remap(
                        gray, map_x, map_y, interpolation=cv2.INTER_LINEAR
                    )
                    if clahe is not None:
                        detect_gray = clahe.apply(detect_gray)
                    found, points = _find_chessboard_corners(
                        detect_gray,
                        board.pattern,
                        exhaustive=(i == len(variants) - 1),
                    )
                    if found:
                        used_projection = projection
                        break
                # 2 m 静止窗去畸变后棋盘变小，11×8 经常整段 0 检出，原图仍能检到。
                if not found:
                    found, points = _find_chessboard_corners(
                        gray, board.pattern, exhaustive=True
                    )
                    if found:
                        fallback = True
            else:
                if raw_sb_only:
                    found, points = cv2.findChessboardCornersSB(
                        gray, board.pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE
                    )
                else:
                    found, points = _find_chessboard_corners(
                        gray, board.pattern, exhaustive=True
                    )
            if found:
                ordered, was_flipped = normalise_corner_order(
                    points.astype(np.float32), board
                )
                if (
                    fisheye_by_eye is not None
                    and eye in fisheye_by_eye
                    and used_projection is not None
                ):
                    ordered = undistorted_pixels_to_fisheye(
                        ordered,
                        fisheye_by_eye[eye],
                        projection_matrix=used_projection,
                    )
                detections.append((eye, ordered, was_flipped, fallback))
        return index, (gray.shape[1], gray.shape[0]), detections

    # Keep the raw Step 02 path serial here. Step 07 uses its own KB detections.
    workers = _step07_workers(len(wanted)) if undistort_maps else 1
    if undistort_maps:
        print(f"[cal] Step 07 逐帧角点检测 workers={workers}", flush=True)

    def collect(frames):
        corners: dict[int, dict[int, np.ndarray]] = {eye: {} for eye in eyes}
        flipped: dict[int, int] = {eye: 0 for eye in eyes}
        raw_fallback_frames: dict[int, int] = {eye: 0 for eye in eyes}
        image_size: tuple[int, int] | None = None
        for index, size, detections in _ordered_detections(frames, detect_frame, workers):
            if image_size is None:
                image_size = size
            for eye, ordered, was_flipped, fallback in detections:
                corners[eye][index] = ordered
                flipped[eye] += int(was_flipped)
                raw_fallback_frames[eye] += int(fallback)
        return corners, image_size, flipped, raw_fallback_frames

    corners, image_size, flipped, raw_fallback_frames = detect_on_selected_frames(
        video_path, expected_frames, wanted, collect
    )
    if any(raw_fallback_frames.values()):
        summary = ", ".join(
            f"{config.STEREO_EYE_NAMES[eye]} {count}"
            for eye, count in raw_fallback_frames.items()
            if count and eye < len(config.STEREO_EYE_NAMES)
        )
        print(f"[cal] 去畸变未检出、改在鱼眼原图检出的帧：{summary}", flush=True)
    if image_size is None:
        raise ValueError("no frames were decoded from the calibration video")
    if require_detections and all(not corners[eye] for eye in eyes):
        where = "去畸变+CLAHE 图" if fisheye_by_eye else "畸变原图"
        raise ValueError(
            f"{video_path} 在 {len(wanted)} 个抽样帧的{where}上没有检出棋盘 "
            f"（内角 {board.inner_cols}×{board.inner_rows}）。"
            "常见原因：板太远、被裁出画幅、或 BOARD_INNER_COLS/ROWS 与现场规格不符。"
        )
    return corners, image_size, flipped


def _chessboard_sb_flags() -> int:
    """鱼眼远距棋盘只用 ``NORMALIZE`` 经常 0 检出，必须开 exhaustive 搜索。"""
    return int(cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE)


def _find_chessboard_corners(
    gray: np.ndarray,
    pattern: tuple[int, int],
    *,
    exhaustive: bool = True,
) -> tuple[bool, np.ndarray | None]:
    """
    在灰度图上检棋盘内角。

    先走 SB ``NORMALIZE``（远距完整板通常足够），失败再 classic，最后才
    exhaustive SB。多套去畸变候选时，只在最后一套上开 exhaustive。

    Args:
        gray: 单通道检测图。
        pattern: ``(inner_cols, inner_rows)``。
        exhaustive: 为假时跳过 exhaustive SB。

    Returns:
        ``(found, corners)``，``corners`` 为 ``[N,1,2]`` 或 ``None``。
    """
    found, points = cv2.findChessboardCornersSB(
        gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if found:
        return True, points
    found, points = cv2.findChessboardCorners(
        gray,
        pattern,
        flags=(
            cv2.CALIB_CB_ADAPTIVE_THRESH
            | cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_FILTER_QUADS
        ),
    )
    if found:
        return True, points
    if not exhaustive:
        return False, points
    found, points = cv2.findChessboardCornersSB(
        gray, pattern, flags=_chessboard_sb_flags()
    )
    return bool(found), points


def _intrinsics_flags(radial_terms: int) -> int:
    """按可解的径向项数拼 ``calibrateCamera`` 的 flags。"""
    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_PRINCIPAL_POINT
        | cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_ZERO_TANGENT_DIST
    )
    for term, flag in enumerate(
        (cv2.CALIB_FIX_K1, cv2.CALIB_FIX_K2, cv2.CALIB_FIX_K3), start=1
    ):
        if term > radial_terms:
            flags |= flag
    return flags


def coverage_statistics(
    corners: dict[int, np.ndarray],
    image_size: tuple[int, int],
) -> dict[str, Any]:
    """
    统计角点在画幅里的分布，用来判断内参（尤其畸变）到底可不可信。

    Args:
        corners: ``{frame_index: [N,1,2]}``。
        image_size: ``(width, height)``。

    Returns:
        覆盖度诊断字段。
    """
    points = np.concatenate([value.reshape(-1, 2) for value in corners.values()], axis=0)
    width, height = image_size
    low = points.min(axis=0)
    high = points.max(axis=0)
    centre = np.asarray((width, height), dtype=np.float64) * 0.5
    radius = np.linalg.norm(points - centre, axis=-1)
    corner_radius = float(np.linalg.norm(centre))
    return {
        "corner_count": int(len(points)),
        "bounding_box_px": [float(low[0]), float(low[1]), float(high[0]), float(high[1])],
        "image_width_fraction": float((high[0] - low[0]) / width),
        "image_height_fraction": float((high[1] - low[1]) / height),
        "radius_max_fraction_of_corner": float(radius.max() / corner_radius),
        "distortion_extrapolates_beyond_samples": bool(radius.max() / corner_radius < 0.75),
    }


def estimate_intrinsics(
    corners: dict[int, np.ndarray],
    image_size: tuple[int, int],
    board: BoardSpec,
    radial_terms: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    从多个视角解相机内参。

    主点固定在画幅中心、纵横比固定、切向畸变置零，只解 ``f`` 与前 ``radial_terms``
    个径向项——本批数据里板始终位于画幅中心，更多参数无法辨识、只会过拟合。

    Args:
        corners: ``{frame_index: [N,1,2]}``。
        image_size: ``(width, height)``。
        board: 标定板几何。
        radial_terms: 解 1~3 个径向项。

    Returns:
        ``(camera_matrix, distortion, statistics)``。
    """
    if not 1 <= radial_terms <= 3:
        raise ValueError("radial_terms must be 1, 2 or 3")
    if len(corners) < 8:
        raise ValueError(f"内参至少需要 8 个视角，只有 {len(corners)} 个")
    width, height = image_size
    object_points = [board.object_points()] * len(corners)
    image_points = [corners[index] for index in sorted(corners)]
    guess = np.array(
        [[float(width) * 0.5, 0.0, width * 0.5], [0.0, float(width) * 0.5, height * 0.5], [0.0, 0.0, 1.0]]
    )
    rms, camera_matrix, distortion, _, _ = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        guess,
        np.zeros(5),
        flags=_intrinsics_flags(radial_terms),
    )
    statistics = {
        "model": "pinhole_radial",
        "radial_terms": int(radial_terms),
        "fixed": ["principal_point_at_image_centre", "aspect_ratio", "zero_tangential"],
        "views": int(len(corners)),
        "rms_reprojection_px": float(rms),
        "horizontal_fov_deg": float(
            np.degrees(2.0 * np.arctan(width * 0.5 / camera_matrix[0, 0]))
        ),
        "coverage": coverage_statistics(corners, image_size),
    }
    return camera_matrix, distortion.reshape(-1), statistics


def diagnostic_intrinsics_from_fisheye(
    fisheye: FisheyeIntrinsics,
    detected_frames: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    把 ``stereo_calibration.json`` 的 KB 内参填进 ``camera_smpl_calibration`` 字段。

    鱼眼路径不再用本 session 棋盘解针孔 K；这些字段只是把已冻结的几何抄过来，
    供日志 / JSON 与遗留读取路径使用。

    Args:
        fisheye: 已从双目标定读出的 KB 内参。
        detected_frames: 本眼检出角点的帧数（只反映外参观测，不是解 K 的视角数）。

    Returns:
        ``(camera_matrix, distortion, statistics)``。
    """
    camera_matrix = np.asarray(fisheye.camera_matrix, dtype=np.float64).reshape(3, 3)
    distortion = np.asarray(fisheye.distortion, dtype=np.float64).reshape(-1)
    statistics = {
        "model": "kannala_brandt_fisheye",
        "source": "stereo_calibration.json",
        "physical_eye": fisheye.physical_eye,
        "views": int(detected_frames),
        "rms_reprojection_px": float(fisheye.rms_reprojection_px),
        "note": "内参未在 camera_calibration 重解，复用 Step 02 双目标定",
    }
    return camera_matrix, distortion, statistics


def load_extrinsics_fisheye(
    output_dir: Path,
    eye: int,
    image_size: tuple[int, int],
) -> FisheyeIntrinsics | None:
    """按 ``RUN`` 取解外参用的 KB 内参；选了针孔模型则返回 ``None``。

    Args:
        output_dir: 处理输出目录，``stereo_calibration.json`` 所在处。
        eye: 画面半幅索引。
        image_size: 当前标定图幅，用于校验与双目标定一致。

    Returns:
        ``FisheyeIntrinsics`` 或 ``None``。
    """
    model = str(RUN.get("extrinsics_camera_model", "fisheye"))
    if model == "pinhole":
        return None
    if model != "fisheye":
        raise ValueError(
            f"extrinsics_camera_model 只能是 'fisheye' 或 'pinhole'，实际 {model!r}"
        )
    path = output_dir / _STEREO_CALIBRATION_NAME
    if not path.is_file():
        raise FileNotFoundError(
            f"extrinsics_camera_model='fisheye' 需要双目标定：{path}\n"
            "请先运行 python -m data.data_process.stereo_calibration，"
            "或把 RUN['extrinsics_camera_model'] 改成 'pinhole'"
        )
    document = json.loads(path.read_text(encoding="utf-8"))
    intrinsics = load_fisheye_intrinsics(document, eye, expected_image_size=image_size)
    print(
        f"[cal] {config.STEREO_EYE_NAMES[eye]:5s} 外参走 KB 鱼眼："
        f"画面 half{eye} = 物理 {intrinsics.physical_eye} 眼，"
        f"标定 rms={intrinsics.rms_reprojection_px:.3f}px",
        flush=True,
    )
    return intrinsics


def estimate_board_camera(
    corners: dict[int, np.ndarray],
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    board: BoardSpec,
    max_reprojection_px: float,
    fisheye: FisheyeIntrinsics | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """
    在静止窗口内逐帧 PnP，再取鲁棒平均得到板→相机外参。

    给了 ``fisheye`` 就改用 Kannala-Brandt 模型：先把角点反投影成归一化射线，
    再以单位内参解 PnP，重投影校验也走鱼眼投影。这条路径与 HaMeR 的虚拟针孔
    共用同一套 KB 内参，因此解出的 ``smpl_root_camera`` 与 HaMeR 的相机系口径一致。
    针孔近似只在画幅中心勉强成立（标定 rms 约为 KB 的三倍），用它解 PnP 会把
    模型误差直接吃进外参旋转。

    Args:
        corners: 窗口内的 ``{frame_index: [N,1,2]}``。
        camera_matrix: ``[3,3]`` 针孔内参；``fisheye`` 给定时忽略。
        distortion: 针孔畸变系数；``fisheye`` 给定时忽略。
        board: 标定板几何。
        max_reprojection_px: 单帧重投影上限，超过即丢弃。
        fisheye: KB 内参；``None`` 表示沿用针孔路径。

    Returns:
        ``(board_camera 4x4, statistics)``，``board_camera`` 是相机在板系下的位姿；
        窗口内没有任何帧通过时 ``board_camera`` 为 ``None``。帧数是否达到
        ``PNP_MIN_FRAMES`` 由 ``resolve_stereo_transfer`` 在两只眼都算完后判定。
    """
    object_points = board.object_points()
    rotations: list[np.ndarray] = []
    translations: list[np.ndarray] = []
    accepted_errors: list[float] = []
    all_errors: list[float] = []
    rejected = 0
    for index in sorted(corners):
        image_points = corners[index]
        if fisheye is None:
            ok, rvec, tvec = cv2.solvePnP(
                object_points, image_points, camera_matrix, distortion,
                flags=cv2.SOLVEPNP_IPPE,
            )
        else:
            ok, rvec, tvec = cv2.solvePnP(
                object_points,
                fisheye.undistort_points(image_points),
                np.eye(3),
                np.zeros(5),
                flags=cv2.SOLVEPNP_IPPE,
            )
        if not ok:
            rejected += 1
            continue
        if fisheye is None:
            projected, _ = cv2.projectPoints(
                object_points, rvec, tvec, camera_matrix, distortion
            )
        else:
            projected = fisheye.project_points(object_points, rvec, tvec)
        error = float(
            np.sqrt(
                np.mean(
                    np.square(projected.reshape(-1, 2) - image_points.reshape(-1, 2))
                )
            )
        )
        all_errors.append(error)
        if error > max_reprojection_px:
            rejected += 1
            continue
        rotation_cb, _ = cv2.Rodrigues(rvec)
        pose = inverse_transform(transform(rotation_cb, tvec.reshape(3)))
        rotations.append(pose[:3, :3])
        translations.append(pose[:3, 3])
        accepted_errors.append(error)

    statistics: dict[str, Any] = {
        "source": "direct",
        "accepted_frames": int(len(rotations)),
        "rejected_frames": int(rejected),
        "camera_model": "pinhole_radial" if fisheye is None else "kannala_brandt_fisheye",
        "fisheye_intrinsics": None if fisheye is None else fisheye.describe(),
    }
    if not rotations:
        statistics["reprojection_error_px"] = None
        statistics["rotation_spread_deg"] = None
        statistics["translation_std_m"] = None
        statistics["board_distance_m"] = None
        statistics["physical_check"] = None
        return None, statistics
    rotation = mean_rotation(np.stack(rotations))
    translation = np.median(np.stack(translations), axis=0)
    spread = np.asarray([geodesic_deg(rotation, item) for item in rotations])
    pose = transform(rotation, translation)
    statistics.update(
        {
            "reprojection_error_px": {
                "mean": float(np.mean(accepted_errors)),
                "p95": float(np.quantile(accepted_errors, 0.95)),
                "max": float(np.max(accepted_errors)),
            },
            "rotation_spread_deg": {
                "p50": float(np.median(spread)),
                "p95": float(np.quantile(spread, 0.95)),
                "max": float(spread.max()),
            },
            "translation_std_m": np.std(np.stack(translations), axis=0).tolist(),
            "board_distance_m": float(np.linalg.norm(translation)),
            "physical_check": physical_check(pose, board),
        }
    )
    return pose, statistics


def physical_check(board_camera: np.ndarray, board: BoardSpec) -> dict[str, Any]:
    """
    把解出的相机位姿翻译成可以拿尺子比对的物理量。

    板系 ``+Y`` 是否真的竖直、受试者是否正对板，这两条约定 PnP 本身查不出来；
    但「相机离地多高、朝下多少度」是能直接对着现场比的，用来发现板倾斜或
    ``first_inner_corner_height_m`` 填错。

    Args:
        board_camera: 相机在板系下的位姿 ``[4,4]``。
        board: 标定板几何。

    Returns:
        物理量诊断字段。
    """
    position = board_camera[:3, 3]
    optical_axis = board_camera[:3, 2]
    up = board.gravity_up_axis()
    return {
        "camera_above_first_inner_corner_m": float(position @ up),
        "camera_height_if_board_upright_m": float(
            position[1] + board.first_inner_corner_height_m
        ),
        "camera_distance_from_board_plane_m": float(position[2]),
        "camera_lateral_offset_m": float(position[0]),
        "placement": board.placement,
        "camera_height_if_board_matches_placement_m": float(
            position @ up + board.first_inner_corner_height_m
        ),
        "optical_axis_pitch_deg": float(np.degrees(np.arcsin(np.clip(optical_axis @ up, -1, 1)))),
        "note": (
            "pitch 为负表示相机朝下；camera_height_if_board_upright_m 只有在板确实竖直、"
            "且 first_inner_corner_height_m 填对时才等于真实相机离地高度"
        ),
    }


def _heel_vertex_ids(vertices: np.ndarray, side: int) -> list[int]:
    """挑出一侧脚跟的顶点。"""
    indices = np.flatnonzero(vertices[:, 0] * side > 0.0)
    if len(indices) < 20:
        raise ValueError("could not split mesh into left/right sides")
    points = vertices[indices]
    low = np.quantile(points[:, 1], 0.035)
    candidates = indices[points[:, 1] <= low + 0.012]
    rear = vertices[candidates, 2]
    return [int(index) for index in candidates[rear <= np.quantile(rear, 0.18)][:16]]


class _ChumpyStub:
    """占位对象，吃掉 chumpy 的构造参数与状态，不做任何计算。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        # The standard shapedirs field is a Chumpy object whose pickled `x` is
        # already the dense [V,3,10] shape basis we need.
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.__dict__["_pickle_state"] = state


class _SmplUnpickler(pickle.Unpickler):
    """把 ``chumpy`` 类换成占位对象的 Unpickler。"""

    def find_class(self, module: str, name: str) -> Any:
        if module.split(".")[0] == "chumpy":
            return type(f"ChumpyStub_{name}", (_ChumpyStub,), {})
        return super().find_class(module, name)


def load_smpl_pickle(model_path: Path) -> dict[str, Any]:
    """
    读 ``SMPL_*.pkl``，但不真的导入 chumpy。

    模型里 ``shapedirs`` / ``posedirs`` 等字段是 chumpy 对象，直接 ``pickle.load``
    会去 import chumpy——那个包停更在 Python 3.7 / numpy 1.x，在当前环境里必崩
    （``inspect.getargspec`` 与 ``np.bool`` 都已被移除）。本函数用可承载 pickle
    状态的轻量 stub 替代 chumpy 类；其中 ``shapedirs.x`` 的 ndarray 会保留下来。

    Args:
        model_path: ``SMPL_*.pkl``。

    Returns:
        原始字典；需要数值化时由 ``_smpl_numeric_array`` 提取 stub 中的数据。
    """
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    with model_path.open("rb") as source:
        return _SmplUnpickler(source, encoding="latin1").load()


def _smpl_numeric_array(value: Any, field: str) -> np.ndarray:
    """Extract ndarray payloads from scipy sparse or legacy Chumpy fields."""
    if hasattr(value, "toarray"):
        value = value.toarray()
    elif not isinstance(value, np.ndarray):
        for attribute in ("r", "x"):
            candidate = getattr(value, attribute, None)
            if candidate is not None:
                value = candidate.toarray() if hasattr(candidate, "toarray") else candidate
                break
    try:
        return np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"SMPL field {field!r} is not numeric: {type(value).__name__}") from exc


def selected_smpl_betas(
    profile_name: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the selected 10-D beta vector and its preset metadata."""
    profile = config.load_smpl_beta_profile(profile_name)
    betas = np.asarray(profile["betas"], dtype=np.float64).reshape(-1)
    if not np.isfinite(betas).all():
        raise ValueError(
            f"SMPL beta profile {profile['name']!r} contains non-finite values"
        )
    return betas, profile


def smpl_shaped_geometry(
    data: dict[str, Any], betas: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Apply SMPL shape blend shapes and regress the matching shaped joints."""
    vertices = _smpl_numeric_array(data["v_template"], "v_template").reshape(-1, 3)
    directions = _smpl_numeric_array(data["shapedirs"], "shapedirs")
    if directions.ndim != 3 or directions.shape[:2] != vertices.shape:
        raise ValueError(
            f"SMPL shapedirs must be [V,3,B] matching {vertices.shape}, got {directions.shape}"
        )
    beta = np.asarray(betas, dtype=np.float64).reshape(-1)
    if beta.size > directions.shape[2]:
        raise ValueError(f"{beta.size} betas exceed model capacity {directions.shape[2]}")
    shaped = vertices + np.einsum("vck,k->vc", directions[:, :, :beta.size], beta)
    regressor = data.get("J_regressor")
    if regressor is None:
        raise KeyError("SMPL model is missing J_regressor required for shaped joints")
    joints = _smpl_numeric_array(
        regressor @ shaped, "J_regressor @ vertices"
    ).reshape(-1, 3)
    return shaped, joints


def smpl_foot_reference(
    model_path: Path, profile_name: str | None = None
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    取 SMPL 规范 T-pose 下、**相对 root 关节**的脚跟中点。

    标定时受试者摆 T-pose；先按所选 beta 对 ``v_template`` 做 shape blend，
    再从同一个 shaped mesh 定位脚跟。旋转恒为单位阵——脚跟中点只定义位置，
    姿态沿用 SMPL 规范轴向。

    下游 body FK / 蒙皮把骨盆放在坐标系原点（``rest_bone_offsets`` 根关节为 0，
    或 ``vertices - J[0]``）。脚跟参考必须落在同一 root-centred 约定里；若直接对
    原始 ``v_template`` 取脚跟，会少减 ``J[0]``，把 T-pose root 抬高约
    ``|J[0].y| ≈ 0.241 m``，表现为 body 相对地面/点云悬空。

    Args:
        model_path: ``SMPL_*.pkl``。

    Returns:
        ``(smpl_foot 4x4, statistics)``；平移是 root-centred 脚跟中点。
    """
    data = load_smpl_pickle(model_path)
    betas, profile = selected_smpl_betas(profile_name)
    expected_asset = str(profile.get("model_asset") or "").strip()
    if expected_asset and Path(model_path).name != expected_asset:
        raise ValueError(
            f"SMPL beta profile {profile['name']!r} targets {expected_asset}, "
            f"but model path is {Path(model_path).name}"
        )
    vertices, joints = smpl_shaped_geometry(data, betas)
    root_joint = joints[0].copy()
    # 与 FK / ParametricModel 一致：先把模板移到骨盆原点再取脚跟。
    vertices = vertices - root_joint
    heel_vertex_ids = {
        "negative_x": _heel_vertex_ids(vertices, -1),
        "positive_x": _heel_vertex_ids(vertices, 1),
    }
    indices = heel_vertex_ids["negative_x"] + heel_vertex_ids["positive_x"]
    midpoint = vertices[np.asarray(indices, dtype=np.int64)].mean(axis=0)
    statistics = {
        "model_path": str(model_path),
        "pose": "smpl_v_template_beta_shaped_zero_pose",
        "smpl_beta_profile": profile["name"],
        "smpl_betas": betas.tolist(),
        "body_height_m": float(np.ptp(vertices[:, 1])),
        "coordinate_frame": "root_centred",
        "pelvis_joint_template_m": root_joint.tolist(),
        "heel_vertex_ids": heel_vertex_ids,
        "heel_midpoint_smpl_m": midpoint.tolist(),
        "tpose_root_height_m": float(-midpoint[1]),
    }
    return transform(np.eye(3), midpoint), statistics


def compose_smpl_root_camera(
    board_camera: np.ndarray,
    board_foot: np.ndarray,
    smpl_foot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    把板外参折算成 ``smpl_root_camera``。

    与 ``external_calibration.LiveExternalCalibrator.finalize`` 逐项一致。因为
    ``smpl_foot`` 的旋转恒为单位阵，最终旋转其实只由板→相机的旋转和「受试者面向板」
    这条约定决定：``R_smpl_root_camera = R_board_foot^T @ R_board_camera``。

    Args:
        board_camera: 相机在板系下的位姿 ``[4,4]``。
        board_foot: 板系 → 脚跟中点系 ``[4,4]``。
        smpl_foot: SMPL 系 → 脚跟中点系 ``[4,4]``。

    Returns:
        ``(smpl_root_camera, board_smpl_root)``。
    """
    board_smpl_root = board_foot @ inverse_transform(smpl_foot)
    return inverse_transform(board_smpl_root) @ board_camera, board_smpl_root


def load_stereo_document(output_dir: Path) -> dict[str, Any]:
    """读取 ``stereo_calibration.json``。

    Args:
        output_dir: 处理输出目录。

    Returns:
        解析后的 JSON 对象。
    """
    path = output_dir / _STEREO_CALIBRATION_NAME
    if not path.is_file():
        raise FileNotFoundError(
            f"立体传递需要双目标定：{path}\n"
            "请先运行 python -m data.data_process.stereo_calibration"
        )
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"{path} 必须是 JSON 对象")
    return document


def transfer_board_camera_between_eyes(
    source_board_camera: np.ndarray,
    source_physical: str,
    target_physical: str,
    t_right_left: np.ndarray,
) -> np.ndarray:
    """把一只物理眼的 ``board_camera`` 刚体变换到另一只。

    ``T_right_left`` 把左相机系的点变到右相机系（``p_right = T_right_left @ p_left``）。
    ``board_camera`` 是相机系点到板系的变换，因此

    ``T_board_right = T_board_left @ inv(T_right_left)``。

    Args:
        source_board_camera: 源眼相机在板系下的位姿 ``[4,4]``。
        source_physical: 源眼物理名，``"left"`` 或 ``"right"``。
        target_physical: 目标眼物理名。
        t_right_left: ``stereo_calibration.json`` 的 ``T_right_left``。

    Returns:
        目标眼的 ``board_camera`` ``[4,4]``。
    """
    if source_physical not in ("left", "right") or target_physical not in ("left", "right"):
        raise ValueError(
            f"physical eye 只能是 left/right，实际 {source_physical!r} → {target_physical!r}"
        )
    source = np.asarray(source_board_camera, dtype=np.float64).reshape(4, 4)
    relative = np.asarray(t_right_left, dtype=np.float64).reshape(4, 4)
    if source_physical == target_physical:
        return source.copy()
    if source_physical == "left" and target_physical == "right":
        return source @ inverse_transform(relative)
    return source @ relative


def _accepted_pnp_frames(result: dict[str, Any]) -> int:
    """读取一只眼直接 PnP 通过的帧数；无位姿时为 0。"""
    if result.get("board_camera") is None:
        return 0
    return int(result["extrinsics"].get("accepted_frames", 0))


def _pose_delta(first: np.ndarray, second: np.ndarray) -> dict[str, Any]:
    """两个 ``board_camera`` 之间的旋转测地角与平移差。"""
    first = np.asarray(first, dtype=np.float64).reshape(4, 4)
    second = np.asarray(second, dtype=np.float64).reshape(4, 4)
    translation = first[:3, 3] - second[:3, 3]
    return {
        "rotation_deg": geodesic_deg(first[:3, :3], second[:3, :3]),
        "translation_m": translation.tolist(),
        "translation_norm_m": float(np.linalg.norm(translation)),
    }


def apply_board_camera(
    result: dict[str, Any],
    board_camera: np.ndarray,
    board: BoardSpec,
    smpl_foot: np.ndarray,
    *,
    extrinsics_update: dict[str, Any],
) -> None:
    """就地写入 ``board_camera`` 并重算 ``smpl_root_camera``。

    Args:
        result: ``calibrate_eye`` 的返回值。
        board_camera: 相机在板系下的位姿。
        board: 标定板几何。
        smpl_foot: SMPL 脚跟中点变换。
        extrinsics_update: 合并进 ``extrinsics`` 的字段。
    """
    board_foot = board.board_foot_transform()
    smpl_root_camera, board_smpl_root = compose_smpl_root_camera(
        board_camera, board_foot, smpl_foot
    )
    result["board_camera"] = board_camera
    result["board_foot"] = board_foot
    result["board_smpl_root"] = board_smpl_root
    result["smpl_root_camera"] = smpl_root_camera
    merged = dict(result["extrinsics"])
    merged.update(extrinsics_update)
    merged["physical_check"] = physical_check(board_camera, board)
    merged["board_distance_m"] = float(np.linalg.norm(board_camera[:3, 3]))
    result["extrinsics"] = merged


def record_stereo_transfer_check(
    results: dict[int, dict[str, Any]],
    target_eye: int,
    stereo_document: dict[str, Any],
) -> dict[str, Any] | None:
    """在两只眼都有足够直接 PnP 时，用立体外参复核主眼（不改结果）。

    Args:
        results: 半幅索引到 ``calibrate_eye`` 结果。
        target_eye: 主眼半幅索引。
        stereo_document: ``stereo_calibration.json``。

    Returns:
        复核字典；另一只眼不够则 ``None``。
    """
    donor_eye = 1 - target_eye
    if donor_eye not in results:
        return None
    target = results[target_eye]
    donor = results[donor_eye]
    if (
        _accepted_pnp_frames(target) < config.PNP_MIN_FRAMES
        or _accepted_pnp_frames(donor) < config.PNP_MIN_FRAMES
        or target.get("board_camera") is None
        or donor.get("board_camera") is None
    ):
        return None
    transferred = transfer_board_camera_between_eyes(
        donor["board_camera"],
        physical_eye_for_half(stereo_document, donor_eye),
        physical_eye_for_half(stereo_document, target_eye),
        stereo_document["extrinsics"]["T_right_left"],
    )
    check = _pose_delta(target["board_camera"], transferred)
    check["from_eye"] = config.STEREO_EYE_NAMES[donor_eye]
    check["from_physical_eye"] = physical_eye_for_half(stereo_document, donor_eye)
    target["extrinsics"]["stereo_transfer_check"] = check
    print(
        f"[cal] 立体传递复核（未采用）：相对 {check['from_eye']} 眼 "
        f"旋转 {check['rotation_deg']:.2f}° "
        f"平移 {check['translation_norm_m'] * 100:.1f}cm",
        flush=True,
    )
    return check


def resolve_stereo_transfer(
    results: dict[int, dict[str, Any]],
    target_eye: int,
    stereo_document: dict[str, Any],
    board: BoardSpec,
    smpl_foot: np.ndarray,
) -> None:
    """主眼静止窗 PnP 不够时，用另一只眼经 ``T_right_left`` 传递。

    两只眼都够则只做复核、不改主眼结果。主眼完全没有直接解时无法做一致性校验，
    仍允许传递（另一只眼已经过 ``PNP_MIN_FRAMES``）。主眼若有少量直接解，与传递
    结果超过 ``STEREO_TRANSFER_MAX_*`` 则拒绝，防止立体外参方向用反。

    Args:
        results: 半幅索引到 ``calibrate_eye`` 结果，就地修改主眼。
        target_eye: 落盘用的半幅索引。
        stereo_document: ``stereo_calibration.json``。
        board: 标定板几何。
        smpl_foot: SMPL 脚跟中点变换。
    """
    target = results[target_eye]
    accepted = int(target["extrinsics"].get("accepted_frames", 0))
    if accepted >= config.PNP_MIN_FRAMES and target.get("board_camera") is not None:
        target["extrinsics"]["source"] = "direct"
        record_stereo_transfer_check(results, target_eye, stereo_document)
        return

    donor_eye = 1 - target_eye
    donor_name = config.STEREO_EYE_NAMES[donor_eye]
    target_name = config.STEREO_EYE_NAMES[target_eye]
    if donor_eye not in results:
        raise ValueError(
            f"静止窗口内 {target_name} 眼只有 {accepted} 帧通过 PnP，少于 "
            f"{config.PNP_MIN_FRAMES} 帧；另一只眼未计算，无法立体传递。"
            "请保持 cross_check_other_eye=True"
        )
    donor = results[donor_eye]
    donor_accepted = _accepted_pnp_frames(donor)
    if donor.get("board_camera") is None or donor_accepted < config.PNP_MIN_FRAMES:
        raise ValueError(
            f"静止窗口内 {target_name} 眼只有 {accepted} 帧通过 PnP，"
            f"{donor_name} 眼只有 {donor_accepted} 帧，都少于 "
            f"{config.PNP_MIN_FRAMES} 帧，无法立体传递"
        )

    source_physical = physical_eye_for_half(stereo_document, donor_eye)
    target_physical = physical_eye_for_half(stereo_document, target_eye)
    transferred = transfer_board_camera_between_eyes(
        donor["board_camera"],
        source_physical,
        target_physical,
        stereo_document["extrinsics"]["T_right_left"],
    )
    comparison: dict[str, Any] | None = None
    if target.get("board_camera") is not None and accepted > 0:
        comparison = _pose_delta(target["board_camera"], transferred)
        comparison["direct_accepted_frames"] = accepted
        if comparison["rotation_deg"] > config.STEREO_TRANSFER_MAX_ROTATION_DEG:
            raise ValueError(
                f"{target_name} 眼直接 PnP（{accepted} 帧）与立体传递相差 "
                f"{comparison['rotation_deg']:.2f}°，超过 "
                f"{config.STEREO_TRANSFER_MAX_ROTATION_DEG:.2f}°；拒绝传递"
            )
        if comparison["translation_norm_m"] > config.STEREO_TRANSFER_MAX_TRANSLATION_M:
            raise ValueError(
                f"{target_name} 眼直接 PnP（{accepted} 帧）与立体传递平移相差 "
                f"{comparison['translation_norm_m'] * 100:.1f}cm，超过 "
                f"{config.STEREO_TRANSFER_MAX_TRANSLATION_M * 100:.1f}cm；拒绝传递"
            )

    apply_board_camera(
        target,
        transferred,
        board,
        smpl_foot,
        extrinsics_update={
            "source": "stereo_transfer",
            "accepted_frames": donor_accepted,
            "direct_accepted_frames": accepted,
            "rejected_frames": int(target["extrinsics"].get("rejected_frames", 0)),
            "reprojection_error_px": donor["extrinsics"].get("reprojection_error_px"),
            "rotation_spread_deg": donor["extrinsics"].get("rotation_spread_deg"),
            "translation_std_m": donor["extrinsics"].get("translation_std_m"),
            "camera_model": target["extrinsics"].get("camera_model"),
            "fisheye_intrinsics": target["extrinsics"].get("fisheye_intrinsics"),
            "stereo_transfer": {
                "from_eye": donor_name,
                "from_eye_index": int(donor_eye),
                "from_physical_eye": source_physical,
                "to_physical_eye": target_physical,
                "from_accepted_frames": donor_accepted,
                "direct_vs_transfer": comparison,
                "max_rotation_deg": float(config.STEREO_TRANSFER_MAX_ROTATION_DEG),
                "max_translation_m": float(config.STEREO_TRANSFER_MAX_TRANSLATION_M),
                "note": (
                    "主眼静止窗棋盘检出不足，用另一只眼的 PnP 经 "
                    "stereo_calibration.json 的 T_right_left 变换到主眼。"
                    "窗口仍是 imu_process 的 T-pose 窗。"
                ),
            },
        },
    )
    print(
        f"[cal] {target_name} 眼静止窗只有 {accepted} 帧直接 PnP，"
        f"改用 {donor_name}（物理 {source_physical}）的 {donor_accepted} 帧 "
        f"经 T_right_left 传递到物理 {target_physical}",
        flush=True,
    )
    if comparison is not None:
        print(
            f"[cal] 传递 vs 主眼直接解：旋转 {comparison['rotation_deg']:.2f}° "
            f"平移 {comparison['translation_norm_m'] * 100:.1f}cm",
            flush=True,
        )


def write_overlays(
    session_dir: Path,
    output_dir: Path,
    eye: int,
    board: BoardSpec,
    corners: dict[int, np.ndarray],
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    board_camera: np.ndarray,
    count: int,
    fisheye: FisheyeIntrinsics | None = None,
) -> list[str]:
    """
    落盘几张「检出角点 vs 平均外参重投影」叠加图，供 V2.4 目视抽检。

    绿色是检出的角点，红色是用平均外参投影回来的角点；两者应当基本重合。

    Args:
        session_dir: 采集 session 目录。
        output_dir: 输出目录。
        eye: 眼别索引。
        board: 标定板几何。
        corners: 窗口内的角点。
        camera_matrix: 针孔内参；``fisheye`` 给定时忽略。
        distortion: 针孔畸变；``fisheye`` 给定时忽略。
        board_camera: 平均外参。
        count: 出图张数。
        fisheye: KB 内参；须与解外参时用的模型一致，否则叠加图会误导。

    Returns:
        写出的文件名列表。
    """
    if count <= 0 or not corners:
        return []
    indices = sorted(corners)
    chosen = {indices[round(i * (len(indices) - 1) / max(1, count - 1))] for i in range(count)}
    camera_board = inverse_transform(board_camera)
    rvec, _ = cv2.Rodrigues(camera_board[:3, :3])
    tvec = camera_board[:3, 3]
    if fisheye is None:
        projected, _ = cv2.projectPoints(
            board.object_points(), rvec, tvec, camera_matrix, distortion
        )
    else:
        projected = fisheye.project_points(board.object_points(), rvec, tvec)
    projected = projected.reshape(-1, 2)

    written: list[str] = []
    video_path = session_dir / config.SESSION_CALIBRATION_VIDEO_NAME
    capture = cv2.VideoCapture(str(video_path))
    try:
        index = 0
        while chosen:
            ok, frame = capture.read()
            if not ok:
                break
            if index in chosen:
                chosen.discard(index)
                half = frame.shape[1] // 2
                image = (frame[:, :half] if eye == 0 else frame[:, half:]).copy()
                for point in corners[index].reshape(-1, 2):
                    cv2.circle(image, tuple(np.round(point).astype(int)), 6, (0, 255, 0), 2)
                for point in projected:
                    cv2.drawMarker(
                        image, tuple(np.round(point).astype(int)), (0, 0, 255),
                        cv2.MARKER_CROSS, 10, 2,
                    )
                name = (
                    f"{config.CAMERA_OVERLAY_PREFIX}_"
                    f"{config.STEREO_EYE_NAMES[eye]}_{index:05d}.jpg"
                )
                cv2.imwrite(str(output_dir / name), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
                written.append(name)
            index += 1
    finally:
        capture.release()
    return sorted(written)


def calibrate_eye(
    eye: int,
    corners: dict[int, np.ndarray],
    window_frames: set[int],
    image_size: tuple[int, int],
    board: BoardSpec,
    smpl_foot: np.ndarray,
    radial_terms: int,
    fisheye: FisheyeIntrinsics | None = None,
) -> dict[str, Any]:
    """
    对单只眼解板外参并组成 ``smpl_root_camera``。

    给了 ``fisheye`` 时内参直接复用 KB，**不解**针孔 K。未给时才用本眼角点解
    针孔内参（历史诊断路径，至少 8 个视角）。

    Args:
        eye: 眼别索引。
        corners: 该眼检出的全部角点。
        window_frames: T-pose 静止窗口覆盖的帧号。
        image_size: ``(width, height)``。
        board: 标定板几何。
        smpl_foot: SMPL 脚跟中点变换。
        radial_terms: 针孔路径解几个径向项；鱼眼路径忽略。
        fisheye: 解外参用的 KB 内参；``None`` 表示沿用针孔路径。

    Returns:
        含内外参与诊断的字典。
    """
    if fisheye is not None:
        camera_matrix, distortion, intrinsics_stats = diagnostic_intrinsics_from_fisheye(
            fisheye, len(corners)
        )
    else:
        camera_matrix, distortion, intrinsics_stats = estimate_intrinsics(
            corners, image_size, board, radial_terms
        )
    window_corners = {index: corners[index] for index in sorted(corners) if index in window_frames}
    board_foot = board.board_foot_transform()
    if not window_corners:
        board_camera = None
        extrinsics_stats = {
            "source": "direct",
            "accepted_frames": 0,
            "rejected_frames": 0,
            "reprojection_error_px": None,
            "rotation_spread_deg": None,
            "translation_std_m": None,
            "board_distance_m": None,
            "physical_check": None,
            "camera_model": "pinhole_radial" if fisheye is None else "kannala_brandt_fisheye",
            "fisheye_intrinsics": None if fisheye is None else fisheye.describe(),
        }
        smpl_root_camera = None
        board_smpl_root = None
    else:
        board_camera, extrinsics_stats = estimate_board_camera(
            window_corners,
            camera_matrix,
            distortion,
            board,
            config.PNP_MAX_REPROJECTION_PX,
            fisheye=fisheye,
        )
        if board_camera is None:
            smpl_root_camera = None
            board_smpl_root = None
        else:
            smpl_root_camera, board_smpl_root = compose_smpl_root_camera(
                board_camera, board_foot, smpl_foot
            )
    return {
        "eye": config.STEREO_EYE_NAMES[eye],
        "eye_index": int(eye),
        "detected_frames": int(len(corners)),
        "camera_matrix": camera_matrix,
        "distortion": distortion,
        "intrinsics": intrinsics_stats,
        "extrinsics": extrinsics_stats,
        "board_camera": board_camera,
        "board_foot": board_foot,
        "board_smpl_root": board_smpl_root,
        "smpl_root_camera": smpl_root_camera,
        "window_corners": window_corners,
    }


def apply_gravity_tilt_correction(
    session_dir: Path,
    output_dir: Path,
    selected: dict[str, Any],
    board: BoardSpec,
    smpl_foot: np.ndarray,
    window_start_ns: int,
    window_end_ns: int,
) -> dict[str, Any]:
    """
    用 T-pose 窗的头部 IMU 重力矫正板倾斜，就地更新 ``selected``。

    板倾斜超过 ``config.BOARD_TILT_CORRECT_MIN_DEG`` 时，把 ``board_camera`` 绕首内角转到
    与重力一致，并按新位姿重算 ``smpl_root_camera`` 与物理量诊断。PnP 原始位姿保留在
    ``board_camera_pnp``。没有可用 IMU 或手眼外参时不矫正，原因写进返回值。

    Args:
        session_dir: 采集 session 目录。
        output_dir: 预处理目录。
        selected: 主眼标定结果；会被更新。
        board: 板几何。
        smpl_foot: SMPL 系 → 脚跟中点系 ``[4,4]``。
        window_start_ns: T-pose 窗起点 UTC 纳秒。
        window_end_ns: T-pose 窗终点 UTC 纳秒。

    Returns:
        写入 ``camera_smpl_calibration.json`` 的 ``board_gravity_correction``。
    """
    from data.data_process.board_gravity import (
        correct_board_camera_for_gravity,
        gravity_up_in_camera,
    )

    pnp = np.asarray(selected["board_camera"], dtype=np.float64).copy()
    selected["board_camera_pnp"] = pnp
    up_camera, info = gravity_up_in_camera(
        session_dir,
        output_dir,
        window_start_ns,
        window_end_ns,
    )
    result: dict[str, Any] = {"applied": False, **info}
    if up_camera is None:
        print(f"[cal] 未做板倾斜重力矫正：{info.get('reason')}", flush=True)
        return result
    corrected, correction = correct_board_camera_for_gravity(
        pnp,
        up_camera,
        board.gravity_up_axis(),
        min_tilt_deg=config.BOARD_TILT_CORRECT_MIN_DEG,
    )
    result.update(correction)
    if not correction["applied"]:
        print(
            f"[cal] 板倾角 {correction['tilt_deg']:.2f}° ≤ "
            f"{config.BOARD_TILT_CORRECT_MIN_DEG:.1f}°，不矫正",
            flush=True,
        )
        return result
    smpl_root_camera, board_smpl_root = compose_smpl_root_camera(
        corrected, selected["board_foot"], smpl_foot
    )
    selected["board_camera"] = corrected
    selected["smpl_root_camera"] = smpl_root_camera
    selected["board_smpl_root"] = board_smpl_root
    selected["extrinsics"]["physical_check_uncorrected"] = selected["extrinsics"].get(
        "physical_check"
    )
    selected["extrinsics"]["physical_check"] = physical_check(corrected, board)
    selected["extrinsics"]["board_gravity_corrected"] = True
    print(
        f"[cal] 板倾角 {correction['tilt_deg']:.2f}°，已按 IMU 重力矫正；"
        f"相机高于首内角 {pnp[1, 3]:+.3f} → {corrected[1, 3]:+.3f} m",
        flush=True,
    )
    return result


def calibrate_session(
    session_dir: Path,
    output_dir: Path,
    *,
    eye: int,
    cross_check_other_eye: bool,
    intrinsics_view_stride: int,
    intrinsics_radial_terms: int,
    overlay_frames: int,
    write: bool = True,
) -> dict[str, Any]:
    """
    处理单个 session 的标定环节，落盘外参。

    默认鱼眼路径复用 ``stereo_calibration.json`` 的 K，只在 T-pose 窗检角点。

    Args:
        session_dir: 采集 session 目录。
        output_dir: 输出目录（与 ``imu_process`` 同一个，不要写回原始采集目录）。
        eye: 落盘用的眼别索引。
        cross_check_other_eye: 是否顺带算另一只眼做一致性抽检。鱼眼路径下即使
            为 ``False`` 也会算另一只眼，以便主眼检出不足时立体传递。
        intrinsics_view_stride: 内参抽帧间隔。
        intrinsics_radial_terms: 内参解几个径向项。
        overlay_frames: 重投影叠加图张数。
        write: 是否写出 ``camera_smpl_calibration.json`` 与叠加图；``False`` 只计算。

    Returns:
        写入 ``camera_smpl_calibration.json`` 的内容。
    """
    if eye not in (0, 1):
        raise ValueError(f"eye must be 0 (left) or 1 (right), got {eye}")
    config.assert_processed_dir_matches_session(session_dir, output_dir, check_stereo_device=False)
    board = BoardSpec()
    frame_utc = load_calibration_frame_utc(session_dir)
    window_start_ns, window_end_ns, tpose_selection = load_tpose_window_utc(output_dir)

    window_frames = set(
        np.flatnonzero((frame_utc >= window_start_ns) & (frame_utc <= window_end_ns)).tolist()
    )
    if not window_frames:
        raise ValueError(
            "T-pose 标定窗口与标定视频没有时间交集："
            f"窗口 [{window_start_ns}, {window_end_ns}]，"
            f"视频 [{int(frame_utc[0])}, {int(frame_utc[-1])}]"
        )
    # 鱼眼路径需要另一只眼做立体传递；针孔路径仍尊重 cross_check 开关。
    use_fisheye = str(RUN.get("extrinsics_camera_model", "fisheye")) == "fisheye"
    eyes = (0, 1) if (cross_check_other_eye or use_fisheye) else (eye,)
    if use_fisheye:
        detect_frames = set(window_frames)
        stereo_size = tuple(
            int(item)
            for item in load_stereo_document(output_dir)["image_size"]
        )
        fisheye_by_eye = {
            item: load_extrinsics_fisheye(output_dir, item, stereo_size)
            for item in eyes
        }
        print(
            "[cal] 内参复用 stereo_calibration.json（KB / Step 02），"
            f"T-pose 窗 {len(detect_frames)} 帧先 KB 去畸变 + CLAHE 再检棋盘"
            "（先 P=K，失败再 balance=0 宽视野）",
            flush=True,
        )
    else:
        detect_frames = set(range(0, len(frame_utc), max(1, intrinsics_view_stride)))
        detect_frames |= window_frames
        fisheye_by_eye = {item: None for item in eyes}
        print(
            f"[cal] 针孔路径：stride={intrinsics_view_stride} 抽帧解 K，"
            f"并入 T-pose 窗后共检 {len(detect_frames)} 帧",
            flush=True,
        )

    print(
        f"[cal] 标定段 {len(frame_utc)} 帧；T-pose 窗口覆盖帧 "
        f"{min(window_frames)}-{max(window_frames)}（{len(window_frames)} 帧）",
        flush=True,
    )
    corners, image_size, flipped = detect_corners(
        session_dir,
        board,
        eyes,
        detect_frames,
        len(frame_utc),
        fisheye_by_eye={
            item: fisheye
            for item, fisheye in fisheye_by_eye.items()
            if fisheye is not None
        }
        or None,
    )
    for item in eyes:
        detected = len(corners[item])
        print(
            f"[cal] {config.STEREO_EYE_NAMES[item]:5s} 检出 {detected} 帧，"
            f"其中 {flipped[item]} 帧角点顺序被归一（绕板法向 180°）",
            flush=True,
        )
        if flipped[item] not in (0, detected):
            print(
                f"[warn] {config.STEREO_EYE_NAMES[item]} 眼的角点顺序在帧之间不一致，"
                "板可能不是稳定立着的，外参存疑",
                file=sys.stderr,
            )
    smpl_foot, smpl_foot_stats = smpl_foot_reference(config.smpl_model_path())

    if not use_fisheye:
        fisheye_by_eye = {
            item: load_extrinsics_fisheye(output_dir, item, image_size)
            for item in eyes
        }
    results = {
        item: calibrate_eye(
            item,
            corners[item],
            window_frames,
            image_size,
            board,
            smpl_foot,
            intrinsics_radial_terms,
            fisheye=fisheye_by_eye[item],
        )
        for item in eyes
    }
    if use_fisheye:
        stereo_document = load_stereo_document(output_dir)
        resolve_stereo_transfer(results, eye, stereo_document, board, smpl_foot)
    elif _accepted_pnp_frames(results[eye]) < config.PNP_MIN_FRAMES:
        raise ValueError(
            f"静止窗口内只有 {_accepted_pnp_frames(results[eye])} 帧通过 PnP，"
            f"少于 {config.PNP_MIN_FRAMES} 帧"
        )

    selected = results[eye]
    if selected.get("board_camera") is None or selected.get("smpl_root_camera") is None:
        raise ValueError(f"{config.STEREO_EYE_NAMES[eye]} 眼没有可用的 board_camera")
    for item, result in results.items():
        if result.get("board_camera") is None:
            print(
                f"[cal] {result['eye']:5s} 静止窗无直接 PnP，等待立体传递或跳过抽检",
                flush=True,
            )
            continue
        check = result["extrinsics"]["physical_check"]
        source = result["extrinsics"].get("source", "direct")
        reproj = result["extrinsics"].get("reprojection_error_px") or {"mean": float("nan")}
        print(
            f"[cal] {result['eye']:5s} f={result['camera_matrix'][0, 0]:7.1f}px "
            f"rms={result['intrinsics']['rms_reprojection_px']:.3f}px "
            f"外参模型={result['extrinsics']['camera_model']} "
            f"source={source} "
            f"PnP={result['extrinsics']['accepted_frames']}帧 "
            f"重投影={reproj['mean']:.3f}px "
            f"板距={result['extrinsics']['board_distance_m']:.2f}m "
            f"俯仰={check['optical_axis_pitch_deg']:+.1f}deg "
            f"相机高于首内角={check['camera_above_first_inner_corner_m']:+.2f}m",
            flush=True,
        )

    cross_check: dict[str, Any] | None = None
    if len(results) == 2 and all(results[item].get("smpl_root_camera") is not None for item in (0, 1)):
        left, right = results[0], results[1]
        transfer_used = selected["extrinsics"].get("source") == "stereo_transfer"
        cross_check = {
            "rotation_difference_deg": geodesic_deg(
                left["smpl_root_camera"][:3, :3], right["smpl_root_camera"][:3, :3]
            ),
            "focal_difference_px": float(
                abs(left["camera_matrix"][0, 0] - right["camera_matrix"][0, 0])
            ),
            "board_distance_difference_m": float(
                abs(
                    left["extrinsics"]["board_distance_m"]
                    - right["extrinsics"]["board_distance_m"]
                )
            ),
            "note": (
                "左右眼是同一刚体上的两个近似平行相机，旋转应当接近；"
                "差角大说明 PnP 或板几何有问题。"
                + (
                    "主眼来自立体传递时，差角应接近双目相对旋转（通常 <1°）"
                    if transfer_used
                    else ""
                )
            ),
        }
        print(
            f"[cal] 左右眼 smpl_root_camera 差角 = "
            f"{cross_check['rotation_difference_deg']:.2f} deg",
            flush=True,
        )

    overlays: list[str] = []
    if write:
        output_dir.mkdir(parents=True, exist_ok=True)
        overlays = write_overlays(
            session_dir,
            output_dir,
            eye,
            board,
            selected["window_corners"],
            selected["camera_matrix"],
            selected["distortion"],
            selected["board_camera"],
            overlay_frames,
            fisheye=fisheye_by_eye[eye],
        )

    # 重投影叠加图用的是 PnP 原始位姿；重力矫正只影响「板竖直」这条假设。
    gravity_correction = apply_gravity_tilt_correction(
        session_dir,
        output_dir,
        selected,
        board,
        smpl_foot,
        window_start_ns,
        window_end_ns,
    )

    document = {
        "schema_version": 1,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "producer": "data.data_process.camera_calibration",
        "coordinate_convention": (
            "board: +X right, +Y up, +Z wall-to-subject; subject faces board; "
            "SMPL canonical: +X right, +Y up, +Z forward"
        ),
        "source_session": str(session_dir),
        "source_video": config.SESSION_CALIBRATION_VIDEO_NAME,
        "eye": selected["intrinsics"].get("physical_eye", selected["eye"]),
        "eye_index": selected["eye_index"],
        "image_size": [image_size[0], image_size[1]],
        "corner_order": {
            "detected_frames": selected["detected_frames"],
            "normalised_frames": int(flipped[eye]),
            "rule": "物点首行必须落在画面上方；否则整串角点倒序（绕板法向 180°）",
        },
        "board": {
            "inner_cols": board.inner_cols,
            "inner_rows": board.inner_rows,
            "square_cols": board.squares[0],
            "square_rows": board.squares[1],
            "square_size_m": board.square_size_m,
            "first_inner_corner_height_m": board.first_inner_corner_height_m,
            "heel_midpoint_wall_distance_m": board.heel_midpoint_wall_distance_m,
            "placement": board.placement,
            "heel_midpoint_board_center_distance_m": board.heel_midpoint_board_center_distance_m,
            "geometric_center_in_board_m": board.geometric_center().tolist(),
            "note": (
                "inner_* 是四格交汇的内角数（OpenCV 的 pattern）；square_* 是方格数，"
                "现场规格表报的通常是后者。first_inner_corner_height_m 指第一个内角，"
                "竖板比图案最外侧左上角低一格；平放时该高度为板面离地高度，"
                "脚跟中点沿板 -Y 方向距几何中心 heel_midpoint_board_center_distance_m"
            ),
        },
        "camera_matrix": selected["camera_matrix"].tolist(),
        "distortion": selected["distortion"].tolist(),
        "intrinsics": selected["intrinsics"],
        # 鱼眼路径下 camera_matrix/distortion 就是 stereo_calibration.json 的 KB；
        # 仅 pinhole 路径才是画幅中心诊断量。外参见 extrinsics.camera_model。
        "extrinsics_camera_model": selected["extrinsics"]["camera_model"],
        "extrinsics_source": selected["extrinsics"].get("source", "direct"),
        "extrinsics": selected["extrinsics"],
        "stance_window": {
            "source": "imu_metadata.json/tpose_selection",
            "window_start_utc_ns": window_start_ns,
            "window_end_utc_ns": window_end_ns,
            "video_frame_first": int(min(window_frames)),
            "video_frame_last": int(max(window_frames)),
            "video_frames": int(len(window_frames)),
            "imu_window_start_s": tpose_selection.get("window_start_s"),
            "imu_window_end_s": tpose_selection.get("window_end_s"),
            "imu_rotation_step_p95_deg": tpose_selection.get("rotation_step_p95_deg"),
            "note": "与 imu_process 的 T-pose 标定窗口同一段静止站立，两者 SMPL root 系自洽",
        },
        "sample_count": selected["extrinsics"]["accepted_frames"],
        "rejected_frames": selected["extrinsics"]["rejected_frames"],
        "reprojection_error_px": selected["extrinsics"]["reprojection_error_px"],
        "tpose_corner_frames": [int(index) for index in sorted(selected["window_corners"])],
        "board_camera": selected["board_camera"].tolist(),
        "board_camera_pnp": selected["board_camera_pnp"].tolist(),
        "board_gravity_correction": gravity_correction,
        "board_foot": selected["board_foot"].tolist(),
        "smpl_foot": smpl_foot.tolist(),
        "board_smpl_root": selected["board_smpl_root"].tolist(),
        "smpl_root_camera": selected["smpl_root_camera"].tolist(),
        "smpl_foot_reference": smpl_foot_stats,
        "heel_vertex_ids": smpl_foot_stats["heel_vertex_ids"],
        "cross_check_eyes": cross_check,
        "reprojection_overlays": overlays,
        "translation_validity": (
            "smpl_root_camera 的平移依赖 board.first_inner_corner_height_m 与 "
            "站距（竖板 heel_midpoint_wall_distance_m；平放 heel_midpoint_board_center_distance_m）"
            "这两个现场实测量；未复核前只应使用旋转。"
            "Stage A 本来也只读旋转，Stage B 才会用到平移"
        ),
    }
    if write:
        (output_dir / config.CAMERA_CALIBRATION_NAME).write_text(
            json.dumps(document, ensure_ascii=False, indent=2, default=_json_default) + "\n",
            encoding="utf-8",
        )
    return document


def main() -> None:
    """按顶部 ``RUN`` 标定一个 session。"""
    from data.data_process.hand_eye_layout import read_left_half

    output_dir = Path(RUN["output_dir"])
    # Keep both PnP solves and their existing gates. Select the physical left result.
    eye = (read_left_half(output_dir) if RUN["extrinsics_camera_model"] == "fisheye"
           else int(RUN["eye"]))
    document = calibrate_session(
        Path(RUN["session_dir"]),
        output_dir,
        eye=eye,
        cross_check_other_eye=bool(RUN["cross_check_other_eye"]),
        intrinsics_view_stride=int(RUN["intrinsics_view_stride"]),
        intrinsics_radial_terms=int(RUN["intrinsics_radial_terms"]),
        overlay_frames=int(RUN["overlay_frames"]),
    )
    summary = {
        key: document[key]
        for key in (
            "eye",
            "image_size",
            "board",
            "camera_matrix",
            "distortion",
            "intrinsics",
            "extrinsics",
            "extrinsics_source",
            "stance_window",
            "smpl_root_camera",
            "cross_check_eyes",
        )
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
