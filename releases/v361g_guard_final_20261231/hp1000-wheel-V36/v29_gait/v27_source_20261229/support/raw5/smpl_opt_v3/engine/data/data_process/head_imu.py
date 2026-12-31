"""将帽载 6-axis IMU 转成与 Stage A 对齐的头部全局旋转观测。"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from EgoGarment.stage_a import config
from EgoGarment.stage_a.noise import temporal_so3_confidence
from EgoGarment.stage_a.so3 import forward_kinematics_R


_FRAME_CLOCK_CANDIDATES = (
    Path("text/hat_pi_time_sync/frames_synced.csv"),
    Path("text/hat_camera_pi_utc_v3/frames_synced.csv"),
)
_CALIBRATION_IMU_NAME = "calibration_imu.csv"
_CALIBRATION_FRAMES_NAME = "calibration_frames.csv"
_IMU_COLUMNS = (
    "imu_timestamp_us",
    "ax_mps2",
    "ay_mps2",
    "az_mps2",
    "gx_radps",
    "gy_radps",
    "gz_radps",
)
_UP_SMPL = np.array([0.0, 1.0, 0.0], dtype=np.float64)
# T-pose 中点离正式段时间轴超过该值时，视为独立标定布局。
_STANCE_TIMELINE_TOLERANCE_S = 1.0


def _read_json(path: Path) -> dict[str, Any]:
    """读取并验证 JSON 对象。"""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} 必须包含 JSON 对象")
    return value


def _project_to_so3(matrix: np.ndarray) -> np.ndarray:
    """把矩阵投影到最近的右手 SO(3) 旋转。"""
    u, _, vh = np.linalg.svd(np.asarray(matrix, dtype=np.float64))
    result = u @ vh
    if np.linalg.det(result) < 0.0:
        u[:, -1] *= -1.0
        result = u @ vh
    return result


def _validate_rotation(matrix: np.ndarray, name: str) -> np.ndarray:
    """校验并规范化一个 3×3 旋转矩阵。"""
    value = np.asarray(matrix, dtype=np.float64)
    if value.shape != (3, 3) or not np.isfinite(value).all():
        raise ValueError(f"{name} 必须是有限的 3x3 矩阵")
    projected = _project_to_so3(value)
    if np.linalg.norm(value - projected) > 5e-2:
        raise ValueError(f"{name} 不是有效旋转矩阵")
    return projected


def _so3_exp(vector: np.ndarray) -> np.ndarray:
    """Rodrigues 指数映射。"""
    value = np.asarray(vector, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(value))
    if angle < 1e-10:
        return np.eye(3, dtype=np.float64)
    axis = value / angle
    x, y, z = axis
    skew = np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + np.sin(angle) * skew + (
        1.0 - np.cos(angle)
    ) * (skew @ skew)


def _gravity_alignment_error_deg(
    *,
    root_from_camera: np.ndarray,
    camera_from_imu: np.ndarray,
    imu_acceleration: np.ndarray,
) -> float:
    """T-pose 重力经 imu_to_camera 和相机外参后相对 SMPL +Y 的夹角。

    Args:
        root_from_camera: ``R_smplroot<-camera``。
        camera_from_imu: ``R_camera<-imu``。
        imu_acceleration: T-pose 窗 IMU 加速度中值。

    Returns:
        与 SMPL +Y 的夹角，单位度。
    """
    root_acceleration = root_from_camera @ camera_from_imu @ imu_acceleration
    cosine = float(
        np.clip(
            np.dot(root_acceleration, _UP_SMPL)
            / max(np.linalg.norm(root_acceleration), 1e-12),
            -1.0,
            1.0,
        )
    )
    return float(np.degrees(np.arccos(cosine)))


def _rotation_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """返回把 ``source`` 方向旋到 ``target`` 的最短弧旋转。"""
    left = np.array(source, dtype=np.float64, copy=True)
    right = np.array(target, dtype=np.float64, copy=True)
    left /= np.clip(np.linalg.norm(left), 1e-12, None)
    right /= np.clip(np.linalg.norm(right), 1e-12, None)
    cross = np.cross(left, right)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.clip(np.dot(left, right), -1.0, 1.0))
    if sine > 1e-10:
        return _so3_exp(cross / sine * np.arctan2(sine, cosine))
    if cosine > 0.0:
        return np.eye(3, dtype=np.float64)
    fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(fallback, left))) > 0.9:
        fallback = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    axis = np.cross(left, fallback)
    axis /= np.linalg.norm(axis)
    return _so3_exp(axis * np.pi)


def _estimate_hand_eye(
    session_dir: Path, output_dir: Path
) -> tuple[np.ndarray, dict[str, Any]]:
    """默认手眼估计器；单独成函数以便测试替换。"""
    from data.data_process.head_imu_extrinsic import estimate_camera_from_imu_hand_eye

    return estimate_camera_from_imu_hand_eye(session_dir, output_dir)


def select_camera_from_imu(
    *,
    frozen: np.ndarray | None,
    root_from_camera: np.ndarray,
    calibration_acceleration: np.ndarray,
    session_dir: Path,
    output_dir: Path,
    axis_alignment_max_deg: float,
    hand_eye_estimator: Any = None,
    device_mounting: dict[str, Any] | None = None,
) -> tuple[np.ndarray, str, float, dict[str, Any]]:
    """
    选 ``R_camera<-imu``。

    优先级：冻结值 > 设备级安装分组 > 本 session 标定前缀棋盘手眼 > T-pose 重力最短弧。

    IMU 与相机刚性固连，同一安装状态下旋转是常量，所以首选设备级分组（多 session
    联合标定，不受单个 session 激励不足影响）；本 session 手眼估计只用来确认该 session
    属于哪个分组、并发现重新装配。最短弧只约束重力方向，绕重力轴的转角不可观测，头离开
    T-pose 姿态后会放大成 tilt 误差，所以只作最后兜底。T-pose 重力轴检与上面各来源都
    独立，对每个候选都做核验，超限即降级。

    Args:
        frozen: 设备冻结的外参；无则 ``None``。
        root_from_camera: ``R_smplroot<-camera``。
        calibration_acceleration: T-pose 窗 IMU 加速度中值。
        session_dir: 原始采集目录。
        output_dir: 预处理目录。
        axis_alignment_max_deg: 轴检阈值。
        hand_eye_estimator: ``(session_dir, output_dir) -> (R, diag)``；默认走棋盘手眼。
        device_mounting: ``head_imu_mounting_groups_for_device`` 的返回值；无则 ``None``。

    Returns:
        ``(camera_from_imu, 来源, 重力轴检角度, 估计过程说明)``。
    """
    estimator = hand_eye_estimator or _estimate_hand_eye
    notes: dict[str, Any] = {}

    def axis_error(candidate: np.ndarray) -> float:
        return _gravity_alignment_error_deg(
            root_from_camera=root_from_camera,
            camera_from_imu=candidate,
            imu_acceleration=calibration_acceleration,
        )

    if frozen is not None:
        error = axis_error(frozen)
        if error <= axis_alignment_max_deg:
            return frozen, "device_config", error, notes
        notes["frozen_axis_alignment_error_deg"] = error
        print(
            f"[head-imu] 冻结 R_camera<-headimu 轴检 {error:.2f}° "
            f"超过 {axis_alignment_max_deg:.2f}°，改用其它来源",
            flush=True,
        )

    estimated: np.ndarray | None = None
    try:
        raw_estimate, diagnostics = estimator(session_dir, output_dir)
        estimated = _validate_rotation(raw_estimate, "hand-eye camera_from_imu")
        notes["hand_eye"] = diagnostics
    except (ValueError, OSError, KeyError, ImportError) as exc:
        notes["hand_eye_error"] = str(exc)
        print(f"[head-imu] 本 session 棋盘手眼标定不可用（{exc}）", flush=True)

    if device_mounting is not None:
        from data.data_process.head_imu_extrinsic import select_device_mounting_group

        try:
            grouped, group_info = select_device_mounting_group(
                device_mounting, Path(session_dir).name, estimated
            )
        except ValueError as exc:
            notes["device_group_error"] = str(exc)
            print(f"[head-imu] 设备安装分组不可用（{exc}）", flush=True)
        else:
            grouped = _validate_rotation(grouped, "device mounting camera_from_imu")
            error = axis_error(grouped)
            notes["device_group"] = group_info
            if error <= axis_alignment_max_deg:
                print(
                    f"[head-imu] R_camera<-headimu 取设备安装分组 {group_info['group_id']}"
                    f"（证据 {group_info['evidence']}），T-pose 重力独立轴检 {error:.2f}°",
                    flush=True,
                )
                return grouped, "device_mounting_group", error, notes
            notes["device_group_axis_alignment_error_deg"] = error
            print(
                f"[head-imu] 设备安装分组的 T-pose 重力轴检 {error:.2f}° 超过 "
                f"{axis_alignment_max_deg:.2f}°，不采用",
                flush=True,
            )

    if estimated is not None:
        error = axis_error(estimated)
        if error <= axis_alignment_max_deg:
            print(
                f"[head-imu] R_camera<-headimu 由标定前缀棋盘手眼估计，"
                f"T-pose 重力独立轴检 {error:.2f}°",
                flush=True,
            )
            return estimated, "board_gyro_hand_eye", error, notes
        notes["hand_eye_axis_alignment_error_deg"] = error
        print(
            f"[head-imu] 手眼结果的 T-pose 重力轴检 {error:.2f}° 超过 "
            f"{axis_alignment_max_deg:.2f}°，不采用",
            flush=True,
        )

    camera_up = root_from_camera.T @ _UP_SMPL
    fallback = _rotation_between(calibration_acceleration, camera_up)
    print(
        "[head-imu] 回退 T-pose 重力最短弧：绕重力轴的转角无约束，"
        "头倾斜时会产生 tilt 误差，R_head 仅供参考",
        flush=True,
    )
    return fallback, "tpose_gravity_shortest_arc", axis_error(fallback), notes


def select_gyro_bias(
    *,
    stance_bias: np.ndarray,
    extrinsic_info: dict[str, Any],
    prefer_hand_eye: bool = True,
) -> tuple[np.ndarray, str]:
    """
    选陀螺零偏。

    T-pose 窗口只有约 1 到 2 秒，且佩戴者常在这段时间里还在动（窗口陀螺 std 可达
    0.06 到 0.09 rad/s），中位数会混进真实转动，偏航因此以数 °/s 漂移。棋盘手眼标定用
    整段标定序列的陀螺增量与 PnP 旋转增量联合拟合零偏，不受这种运动影响，所以优先采用；
    只有手眼标定未通过（``extrinsic_info`` 没有 ``hand_eye``）或值非法时才回退。

    Args:
        stance_bias: T-pose 窗口陀螺中位数 ``[3]``。
        extrinsic_info: ``select_camera_from_imu`` 返回的估计过程说明。
        prefer_hand_eye: 为假时始终取 T-pose 窗口中位数。

    Returns:
        ``(零偏 [3] rad/s, 来源)``。
    """
    stance = np.asarray(stance_bias, dtype=np.float64).reshape(3)
    if not prefer_hand_eye:
        return stance, "tpose_stance_median"
    raw = (extrinsic_info.get("hand_eye") or {}).get("gyro_bias_rad_s")
    if raw is None:
        return stance, "tpose_stance_median"
    bias = np.asarray(raw, dtype=np.float64).reshape(-1)
    if bias.shape != (3,) or not np.isfinite(bias).all() or np.linalg.norm(bias) > 0.1:
        return stance, "tpose_stance_median"
    return bias, "board_gyro_hand_eye"


def _device_mounting_for_session(session_dir: Path, output_dir: Path) -> dict[str, Any] | None:
    """读取该 session 所属设备的安装分组；设备无法判定或未安装标定则 ``None``。"""
    from data.data_process import config as data_config
    from data.data_process import device_config

    try:
        device_id = data_config.expected_head_device_id(session_dir, output_dir)
    except (RuntimeError, ValueError):
        return None
    return device_config.head_imu_mounting_groups_for_device(device_id)


def _unwrap_u32_microseconds(values: np.ndarray) -> np.ndarray:
    """将按采集顺序排列的 32-bit 微秒计数器展开为连续时间。"""
    raw = np.asarray(values, dtype=np.float64).reshape(-1)
    if raw.size == 0:
        return raw
    result = raw.copy()
    offset = 0.0
    previous = raw[0]
    wrap = float(2**32)
    for index in range(1, len(raw)):
        current = raw[index]
        if current - previous < -(wrap / 2.0):
            offset += wrap
        result[index] = current + offset
        previous = current
    return result


def _load_head_imu(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """加载帽载 IMU 的设备时间、加速度和角速度。"""
    timestamps: list[float] = []
    accelerations: list[list[float]] = []
    gyroscopes: list[list[float]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = [key for key in _IMU_COLUMNS if key not in (reader.fieldnames or ())]
        if missing:
            raise ValueError(f"{path} 缺少列：{missing}")
        for line_number, row in enumerate(reader, start=2):
            try:
                values = [float(row[key]) for key in _IMU_COLUMNS]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number} 含无效 IMU 数值") from exc
            if not np.isfinite(values).all():
                continue
            timestamps.append(values[0])
            accelerations.append(values[1:4])
            gyroscopes.append(values[4:7])
    if len(timestamps) < 2:
        raise ValueError(f"{path} 没有足够的有效 IMU 样本")

    device_us = _unwrap_u32_microseconds(np.asarray(timestamps, dtype=np.float64))
    keep = np.concatenate(([True], np.diff(device_us) > 0.0))
    return (
        device_us[keep],
        np.asarray(accelerations, dtype=np.float64)[keep],
        np.asarray(gyroscopes, dtype=np.float64)[keep],
    )


def _find_frame_clock(session_dir: Path) -> Path:
    """定位相机设备时钟到 UTC 的逐帧同步表。"""
    for relative in _FRAME_CLOCK_CANDIDATES:
        path = session_dir / relative
        if path.is_file():
            return path
    names = ", ".join(str(item) for item in _FRAME_CLOCK_CANDIDATES)
    raise FileNotFoundError(f"{session_dir} 下找不到 frames_synced.csv（尝试了 {names}）")


def _load_frame_clock(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """加载相机曝光中点设备时间与统一 UTC 时间。"""
    camera_us: list[float] = []
    utc_ns: list[float] = []
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = set(reader.fieldnames or ())
        if "exposure_mid_unwrapped_us" not in fields:
            raise ValueError(f"{path} 缺少 exposure_mid_unwrapped_us")
        utc_key = next(
            (
                key
                for key in ("exposure_mid_utc_ns_est", "exposure_mid_pi_utc_ns")
                if key in fields
            ),
            None,
        )
        if utc_key is None:
            raise ValueError(f"{path} 缺少曝光中点 UTC 列")
        for row in reader:
            try:
                pair = (
                    float(row["exposure_mid_unwrapped_us"]),
                    float(row[utc_key]),
                )
            except (TypeError, ValueError):
                continue
            if np.isfinite(pair).all():
                camera_us.append(pair[0])
                utc_ns.append(pair[1])
    if len(camera_us) < 2:
        raise ValueError(f"{path} 没有足够的有效时钟映射")
    x = np.asarray(camera_us, dtype=np.float64)
    y = np.asarray(utc_ns, dtype=np.float64)
    order = np.argsort(x)
    x, y = x[order], y[order]
    keep = np.concatenate(([True], np.diff(x) > 0.0))
    return x[keep], y[keep]


def _load_calibration_frame_clock(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    从独立 ``calibration_frames.csv`` 构造设备时钟→UTC 锚点。

    曝光中点用 ``(start+end)/2``；UTC 优先拟合列，否则用 ``host_realtime_ns``。
    """
    camera_us: list[float] = []
    utc_ns: list[float] = []
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = set(reader.fieldnames or ())
        required = {"exposure_start_us", "exposure_end_us"}
        if not required.issubset(fields):
            raise ValueError(f"{path} 缺少 {sorted(required)}")
        utc_key = next(
            (
                key
                for key in (
                    "exposure_mid_utc_ns_est",
                    "exposure_mid_pi_utc_ns",
                    "host_realtime_ns",
                )
                if key in fields
            ),
            None,
        )
        if utc_key is None:
            raise ValueError(f"{path} 缺少可用 UTC 列")
        for row in reader:
            try:
                start = float(row["exposure_start_us"])
                end = float(row["exposure_end_us"])
                utc = float(row[utc_key])
            except (TypeError, ValueError):
                continue
            if np.isfinite([start, end, utc]).all() and end >= start:
                camera_us.append(0.5 * (start + end))
                utc_ns.append(utc)
    if len(camera_us) < 2:
        raise ValueError(f"{path} 没有足够的标定时钟锚点")
    x = _unwrap_u32_microseconds(np.asarray(camera_us, dtype=np.float64))
    y = np.asarray(utc_ns, dtype=np.float64)
    order = np.argsort(x)
    x, y = x[order], y[order]
    keep = np.concatenate(([True], np.diff(x) > 0.0))
    return x[keep], y[keep]


def _merge_clock_segments(
    left_us: np.ndarray,
    left_utc: np.ndarray,
    right_us: np.ndarray,
    right_utc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """合并两段时钟锚点并去重。"""
    x = np.concatenate([left_us, right_us])
    y = np.concatenate([left_utc, right_utc])
    order = np.argsort(x)
    x, y = x[order], y[order]
    keep = np.concatenate(([True], np.diff(x) > 0.0))
    return x[keep], y[keep]


def _load_session_frame_clock(session_dir: Path) -> tuple[np.ndarray, np.ndarray, str]:
    """
    加载会话时钟；独立标定布局时拼上 ``calibration_frames.csv``。

    Returns:
        ``(device_us, utc_ns, description)``。
    """
    formal_path = _find_frame_clock(session_dir)
    formal_us, formal_utc = _load_frame_clock(formal_path)
    calib_path = session_dir / _CALIBRATION_FRAMES_NAME
    if not calib_path.is_file():
        return formal_us, formal_utc, str(formal_path)
    calib_us, calib_utc = _load_calibration_frame_clock(calib_path)
    # 旧布局：正式同步表已含标定前缀。
    if formal_us[0] <= calib_us[0] + 1.0:
        return formal_us, formal_utc, str(formal_path)
    merged_us, merged_utc = _merge_clock_segments(
        calib_us, calib_utc, formal_us, formal_utc
    )
    return (
        merged_us,
        merged_utc,
        f"{calib_path.name}+{formal_path}",
    )


def _resolve_imu_paths(session_dir: Path) -> tuple[Path, Path | None]:
    """
    解析正式段与可选标定段帽载 IMU 路径。

    Returns:
        ``(formal_imu_csv, calibration_imu_csv_or_none)``。
    """
    formal = session_dir / "imu.csv"
    if not formal.is_file():
        raise FileNotFoundError(formal)
    calib = session_dir / _CALIBRATION_IMU_NAME
    if not calib.is_file():
        return formal, None
    formal_us, _, _ = _load_head_imu(formal)
    calib_us, _, _ = _load_head_imu(calib)
    # 旧布局 imu.csv 已从标定段开头连续记录，无需再拼。
    if formal_us[0] <= calib_us[0] + 1.0:
        return formal, None
    return formal, calib


def _map_imu_to_utc(
    imu_device_us: np.ndarray,
    frame_device_us: np.ndarray,
    frame_utc_ns: np.ndarray,
) -> np.ndarray:
    """以同步视频帧为分段线性锚点，将 IMU 设备时钟映射到 UTC。"""
    if imu_device_us[-1] < frame_device_us[0] or imu_device_us[0] > frame_device_us[-1]:
        raise ValueError("帽载 IMU 与 frames_synced.csv 的设备时间没有重叠")
    result = np.interp(imu_device_us, frame_device_us, frame_utc_ns)
    left = imu_device_us < frame_device_us[0]
    if left.any():
        slope = (frame_utc_ns[1] - frame_utc_ns[0]) / (
            frame_device_us[1] - frame_device_us[0]
        )
        result[left] = frame_utc_ns[0] + (
            imu_device_us[left] - frame_device_us[0]
        ) * slope
    right = imu_device_us > frame_device_us[-1]
    if right.any():
        slope = (frame_utc_ns[-1] - frame_utc_ns[-2]) / (
            frame_device_us[-1] - frame_device_us[-2]
        )
        result[right] = frame_utc_ns[-1] + (
            imu_device_us[right] - frame_device_us[-1]
        ) * slope
    return result


def _integrate_attitude(
    timestamps_ns: np.ndarray,
    acceleration: np.ndarray,
    gyroscope: np.ndarray,
    gyro_bias: np.ndarray,
    *,
    correction_rate: float,
    gravity_m_s2: float,
    gravity_tolerance_m_s2: float,
) -> np.ndarray:
    """用陀螺积分和重力互补校正估计传感器到临时世界系的旋转。"""
    count = len(timestamps_ns)
    result = np.empty((count, 3, 3), dtype=np.float64)
    initial_count = min(count, 60)
    initial_acceleration = np.median(acceleration[:initial_count], axis=0)
    result[0] = _rotation_between(initial_acceleration, _UP_SMPL)

    for index in range(1, count):
        dt = float((timestamps_ns[index] - timestamps_ns[index - 1]) / 1e9)
        if not 0.0 < dt <= 0.05:
            result[index] = result[index - 1]
            continue
        omega = 0.5 * (gyroscope[index - 1] + gyroscope[index]) - gyro_bias
        rotation = result[index - 1] @ _so3_exp(omega * dt)
        norm = float(np.linalg.norm(acceleration[index]))
        if (
            correction_rate > 0.0
            and abs(norm - gravity_m_s2) <= gravity_tolerance_m_s2
        ):
            measured_up = rotation @ (acceleration[index] / max(norm, 1e-12))
            correction = np.cross(measured_up, _UP_SMPL) * correction_rate * dt
            rotation = _so3_exp(correction) @ rotation
        result[index] = _project_to_so3(rotation) if index % 300 == 0 else rotation
    return result


def _nearest_indices(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """为每个目标时间选择最近的源样本，并返回绝对时间差。"""
    right = np.searchsorted(source, target, side="left")
    right = np.clip(right, 0, len(source) - 1)
    left = np.clip(right - 1, 0, len(source) - 1)
    choose_right = np.abs(source[right] - target) < np.abs(target - source[left])
    indices = np.where(choose_right, right, left)
    return indices, np.abs(source[indices] - target)


def _time_since_last_observation(mask: torch.Tensor, timestamps_ns: np.ndarray) -> torch.Tensor:
    """按真实时间计算并截断 Stage A ``dt_h`` 特征。"""
    seconds = (timestamps_ns - timestamps_ns[0]).astype(np.float64) / 1e9
    result = torch.zeros(len(mask), dtype=torch.float32)
    last_seen = float(seconds[0])
    for index in range(len(mask)):
        if bool(mask[index] > 0.5):
            last_seen = float(seconds[index])
        result[index] = max(0.0, float(seconds[index]) - last_seen)
    return result.clamp_max(config.WINDOW_LEN / config.FPS)


def build_head_imu_observation(
    *,
    session_dir: Path,
    output_dir: Path,
    base: torch.Tensor,
    target_utc_ns: torch.Tensor,
    imu_to_camera: torch.Tensor | np.ndarray | None,
    max_time_gap_s: float = 0.02,
    correction_rate: float = 1.5,
    gravity_tolerance_m_s2: float = 2.5,
    axis_alignment_max_deg: float = 2.0,
    prefer_hand_eye_gyro_bias: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """
    构建与 LIP 时间轴和 mocap 全局系一致的帽载 IMU 头部观测。

    Args:
        session_dir: 原始帽载相机 session，须包含 ``imu.csv`` 与同步帧表。
        output_dir: 预处理目录，须含 ``camera_smpl_calibration.json``。
        base: LIP 局部旋转 ``[T,24,3,3]``。
        target_utc_ns: 与 ``base`` 一一对应的 UTC 纳秒。
        imu_to_camera: 固定安装旋转 ``R_camera<-imu``；``None`` 时用 T-pose
            重力最短弧现场估计（绕重力轴的偏航取最短弧，未冻结设备的回退）。
        max_time_gap_s: 目标帧到最近帽载 IMU 样本的最大允许时间差。
        correction_rate: 重力互补校正速率，单位 ``s^-1``；设 0 可关闭。
        gravity_tolerance_m_s2: 启用重力校正时允许的加速度模长偏差。
        axis_alignment_max_deg: T-pose 下 IMU 重力与相机外参的最大允许夹角。
        prefer_hand_eye_gyro_bias: 本 session 棋盘手眼标定通过时，陀螺零偏取其拟合值
            而不是 T-pose 窗口中位数；关闭则恢复旧行为。

    Returns:
        ``(observation, metadata)``；前者含 ``R_head/mask_h/conf_h/dt_h``。
    """
    session_dir = Path(session_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    formal_imu_path, calibration_imu_path = _resolve_imu_paths(session_dir)
    calibration_path = output_dir / "camera_smpl_calibration.json"
    if not calibration_path.is_file():
        raise FileNotFoundError(calibration_path)
    if base.ndim != 4 or base.shape[1:] != (24, 3, 3):
        raise ValueError(f"base 必须是 [T,24,3,3]，实际 {tuple(base.shape)}")
    target = torch.as_tensor(target_utc_ns, dtype=torch.int64).cpu().numpy().reshape(-1)
    if len(target) != len(base) or np.any(np.diff(target) <= 0):
        raise ValueError("target_utc_ns 必须与 base 等长且严格递增")
    if max_time_gap_s <= 0.0:
        raise ValueError("max_time_gap_s 必须为正")

    calibration = _read_json(calibration_path)
    root_camera = np.asarray(calibration.get("smpl_root_camera"), dtype=np.float64)
    if root_camera.shape != (4, 4):
        raise ValueError(f"{calibration_path} 缺少有效 smpl_root_camera")
    root_from_camera = _validate_rotation(root_camera[:3, :3], "smpl_root_camera rotation")
    camera_from_imu: np.ndarray | None
    if imu_to_camera is None:
        camera_from_imu = None
    else:
        camera_from_imu = _validate_rotation(np.asarray(imu_to_camera), "imu_to_camera")

    stance = calibration.get("stance_window")
    if not isinstance(stance, dict):
        raise ValueError(f"{calibration_path} 缺少 stance_window")
    calibration_start_ns = int(stance["window_start_utc_ns"])
    calibration_end_ns = int(stance["window_end_utc_ns"])
    calibration_mid_ns = (calibration_start_ns + calibration_end_ns) // 2

    frame_device_us, frame_utc_ns, clock_desc = _load_session_frame_clock(session_dir)
    formal_device_us, formal_acceleration, formal_gyroscope = _load_head_imu(formal_imu_path)
    formal_utc_ns = _map_imu_to_utc(formal_device_us, frame_device_us, frame_utc_ns)
    if np.any(np.diff(formal_utc_ns) <= 0.0):
        raise ValueError("映射后的正式段帽载 IMU UTC 不是严格递增")

    # 独立标定布局：零偏/重力用 calibration_imu；姿态积分只走正式段，避免跨段冻结。
    if calibration_imu_path is not None:
        calib_device_us, calib_acceleration, calib_gyroscope = _load_head_imu(
            calibration_imu_path
        )
        calib_utc_ns = _map_imu_to_utc(calib_device_us, frame_device_us, frame_utc_ns)
        if np.any(np.diff(calib_utc_ns) <= 0.0):
            raise ValueError("映射后的标定段帽载 IMU UTC 不是严格递增")
        bias_utc_ns = calib_utc_ns
        bias_acceleration = calib_acceleration
        bias_gyroscope = calib_gyroscope
        imu_source_desc = f"{calibration_imu_path.name}+{formal_imu_path.name}"
    else:
        bias_utc_ns = formal_utc_ns
        bias_acceleration = formal_acceleration
        bias_gyroscope = formal_gyroscope
        imu_source_desc = str(formal_imu_path)

    calibration_mask = (bias_utc_ns >= calibration_start_ns) & (
        bias_utc_ns <= calibration_end_ns
    )
    calibration_samples = int(calibration_mask.sum())
    if calibration_samples < 30:
        raise ValueError(
            f"帽载 IMU 在 T-pose 窗口只有 {calibration_samples} 个样本，无法标定"
            + (
                f"；已尝试 {calibration_imu_path.name}"
                if calibration_imu_path is not None
                else f"。若标定段独立存放，请提供 {session_dir / _CALIBRATION_IMU_NAME}"
            )
        )
    calibration_acceleration = np.median(bias_acceleration[calibration_mask], axis=0)
    gyro_bias = np.median(bias_gyroscope[calibration_mask], axis=0)
    camera_from_imu, imu_to_camera_source, alignment_error_deg, extrinsic_info = (
        select_camera_from_imu(
            frozen=camera_from_imu,
            root_from_camera=root_from_camera,
            calibration_acceleration=calibration_acceleration,
            session_dir=session_dir,
            output_dir=output_dir,
            axis_alignment_max_deg=axis_alignment_max_deg,
            device_mounting=_device_mounting_for_session(session_dir, output_dir),
        )
    )
    stance_gyro_bias = gyro_bias
    gyro_bias, gyro_bias_source = select_gyro_bias(
        stance_bias=stance_gyro_bias,
        extrinsic_info=extrinsic_info,
        prefer_hand_eye=bool(prefer_hand_eye_gyro_bias),
    )
    if gyro_bias_source != "tpose_stance_median":
        print(
            f"[head-imu] 陀螺零偏取{gyro_bias_source}"
            f"（与 T-pose 窗口中位数相差 "
            f"{float(np.linalg.norm(gyro_bias - stance_gyro_bias)):.4f} rad/s）",
            flush=True,
        )
    if alignment_error_deg > axis_alignment_max_deg:
        raise ValueError(
            "帽载 IMU 轴与相机轴不一致：T-pose 重力经 imu_to_camera 和相机外参后"
            f"偏离 SMPL +Y {alignment_error_deg:.2f}°，超过 {axis_alignment_max_deg:.2f}°"
        )

    gravity_m_s2 = float(np.linalg.norm(calibration_acceleration))
    attitude = _integrate_attitude(
        formal_utc_ns,
        formal_acceleration,
        formal_gyroscope,
        gyro_bias,
        correction_rate=float(correction_rate),
        gravity_m_s2=gravity_m_s2,
        gravity_tolerance_m_s2=float(gravity_tolerance_m_s2),
    )

    base_global = forward_kinematics_R(base.float()).cpu().numpy().astype(np.float64)
    stance_on_timeline = bool(
        (target[0] - int(_STANCE_TIMELINE_TOLERANCE_S * 1e9))
        <= calibration_mid_ns
        <= (target[-1] + int(_STANCE_TIMELINE_TOLERANCE_S * 1e9))
    )
    if stance_on_timeline and calibration_imu_path is None:
        # 旧布局：T-pose 与正式段在同一条 IMU 积分链上。
        reference_base_index = int(np.argmin(np.abs(target - calibration_mid_ns)))
        reference_imu_index = int(np.argmin(np.abs(formal_utc_ns - calibration_mid_ns)))
        root_reference = base_global[reference_base_index, 0]
        head_reference = base_global[reference_base_index, config.JOINT_HEAD]
        reference_imu_rotation = attitude[reference_imu_index]
        reference_imu_utc = float(formal_utc_ns[reference_imu_index])
        yaw_anchor = "camera_smpl_calibration stance_window on pose timeline"
    else:
        # 独立标定段：零偏仍来自 T-pose；航向改锚到正式段首帧身体朝向。
        # 两段相隔一两分钟，不能把标定段积分姿态接到正式段。
        reference_base_index = 0
        reference_imu_index = 0
        root_reference = base_global[0, 0]
        head_reference = base_global[0, config.JOINT_HEAD]
        reference_imu_rotation = attitude[0]
        reference_imu_utc = float(formal_utc_ns[0])
        yaw_anchor = "formal_segment_start_body_yaw"

    global_from_camera_reference = root_reference @ root_from_camera
    global_from_imu_reference = global_from_camera_reference @ camera_from_imu
    global_alignment = global_from_imu_reference @ reference_imu_rotation.T
    global_from_imu = global_alignment[None] @ attitude
    imu_from_head = _project_to_so3(global_from_imu_reference.T @ head_reference)
    global_from_head = global_from_imu @ imu_from_head

    source_indices, time_error_ns = _nearest_indices(
        formal_utc_ns, target.astype(np.float64)
    )
    covered = (
        (target >= formal_utc_ns[0])
        & (target <= formal_utc_ns[-1])
        & (time_error_ns <= max_time_gap_s * 1e9)
    )
    rotations = torch.eye(3, dtype=torch.float32).expand(len(target), -1, -1).clone()
    rotations[covered] = torch.from_numpy(
        global_from_head[source_indices[covered]].astype(np.float32)
    )
    mask = torch.from_numpy(covered.astype(np.float32))
    relative_seconds = torch.from_numpy(
        ((target - target[0]).astype(np.float64) / 1e9).astype(np.float32)
    )
    confidence = temporal_so3_confidence(
        rotations,
        mask,
        relative_seconds,
        jump_reference_deg=config.NOISE_JUMP_REFERENCE_DEG,
    )
    dt = _time_since_last_observation(mask, target)
    visible_error_ms = time_error_ns[covered] / 1e6
    metadata = {
        "enabled": True,
        "source": imu_source_desc,
        "frame_clock": clock_desc,
        "camera_calibration": str(calibration_path),
        "samples": int(len(formal_utc_ns)),
        "calibration_imu_samples": int(len(bias_utc_ns)),
        "accepted_frames": int(covered.sum()),
        "calibration_samples": calibration_samples,
        "calibration_window_utc_ns": [calibration_start_ns, calibration_end_ns],
        "stance_on_pose_timeline": bool(stance_on_timeline),
        "reference_base_index": int(reference_base_index),
        "reference_imu_index": int(reference_imu_index),
        "reference_imu_utc_ns": int(round(reference_imu_utc)),
        "reference_base_utc_ns": int(target[reference_base_index]),
        "gyro_bias_rad_s": gyro_bias.tolist(),
        "gyro_bias_source": gyro_bias_source,
        "gyro_bias_stance_median_rad_s": stance_gyro_bias.tolist(),
        "imu_to_camera": camera_from_imu.tolist(),
        "imu_to_camera_source": imu_to_camera_source,
        "imu_to_camera_gravity_axis_constrained": (
            imu_to_camera_source != "tpose_gravity_shortest_arc"
        ),
        "imu_to_camera_estimation": extrinsic_info,
        "axis_alignment_error_deg": alignment_error_deg,
        "max_time_gap_s": float(max_time_gap_s),
        "time_error_ms_p50": (
            float(np.median(visible_error_ms)) if visible_error_ms.size else None
        ),
        "time_error_ms_max": (
            float(np.max(visible_error_ms)) if visible_error_ms.size else None
        ),
        "attitude_filter": {
            "method": "gyro_integration_with_gravity_complementary_correction",
            "correction_rate_s_inv": float(correction_rate),
            "gravity_m_s2": gravity_m_s2,
            "gravity_tolerance_m_s2": float(gravity_tolerance_m_s2),
            "yaw_anchor": yaw_anchor,
        },
    }
    return {
        "R_head": rotations,
        "mask_h": mask,
        "conf_h": confidence,
        "dt_h": dt,
    }, metadata
