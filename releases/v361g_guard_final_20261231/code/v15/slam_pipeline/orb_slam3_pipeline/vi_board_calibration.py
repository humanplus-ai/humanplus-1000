"""Independent fixed-board/gyro calibration for the native VI pipeline."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from data.data_process.camera_calibration import BoardSpec
from data.data_process.frames_synced import load_frames_synced
from data.data_process.stereo_calibration import ensure_stereo_corners_cache
from session_config import capture_session_dir, processed_session_dir
from session_pipeline_runtime import write_json_atomic
from slam_pipeline.board_world_calibration import _load_head_imu_utc
from slam_pipeline.orb_slam3_pipeline.compatibility import stereo_geometry_signature
from slam_pipeline.orb_slam3_pipeline.vi_imu_stream import measured_mask, missing_intervals
from slam_pipeline.orb_slam3_pipeline.vi_slam_settings import (
    GENERATED_PROFILE_NAME, PROFILES_PATH, resolve_vi_profile,
)

REPORT_NAME = 'orbslam3/vi_calibration/calibration_report.json'
SELECTION_REPORT_NAME = 'orbslam3/vi_calibration/calibration_selection_report.json'
MIN_PAIRS = 20
BOARD_PNP_POLICY = 'rectified_ippe_initialization_image_only_lm_v1'
GATE = dict(second_excitation_ratio_min=.1, half_rotation_difference_max_deg=1.,
            half_time_difference_max_ms=3., held_out_relative_rotation_p95_max_deg=1.)


class InsufficientVIObservations(ValueError):
    """The session cannot independently estimate and cross-check its VI calibration."""


def percentiles(values: np.ndarray) -> dict:
    return dict(zip(['p05', 'p50', 'p95', 'max'],
                    np.percentile(values, [5, 50, 95, 100]).tolist()))


def refined_board_pnp(objects: np.ndarray, points: np.ndarray,
                      camera_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Refine the planar seed against image corners without any IMU input."""
    distortion = np.zeros(5)
    try:
        ok, rv, tv = cv2.solvePnP(objects, points, camera_matrix, distortion,
                                 flags=cv2.SOLVEPNP_IPPE)
        if not ok or not np.isfinite(np.r_[rv.ravel(), tv.ravel()]).all():
            return None
        projected, _ = cv2.projectPoints(objects, rv, tv, camera_matrix, distortion)
        initial_error = float(np.sqrt(np.mean(np.square(projected - points))))
        rv, tv = cv2.solvePnPRefineLM(objects, points, camera_matrix, distortion,
                                     rv.copy(), tv.copy())
        if not np.isfinite(np.r_[rv.ravel(), tv.ravel()]).all():
            return None
        projected, _ = cv2.projectPoints(objects, rv, tv, camera_matrix, distortion)
        error = float(np.sqrt(np.mean(np.square(projected - points))))
        rotation = cv2.Rodrigues(rv)[0]
        depth = (rotation @ objects.T + tv.reshape(3, 1))[2]
        if (not np.isfinite(initial_error) or not np.isfinite(error)
                or error > initial_error + 1e-8 or error > 1.
                or not np.isfinite(depth).all() or np.any(depth <= 0)):
            return None
        return rotation, tv.ravel(), error
    except cv2.error:
        return None


def board_rotations(session_dir: Path, output_dir: Path, stereo: dict) -> tuple:
    records, count = load_frames_synced(session_dir, apply_pipeline_window=False)
    if count <= 0:
        raise ValueError('VI board calibration requires a continuous calibration prefix')
    utc = np.asarray([r['utc_ns'] for r in records[:count]], dtype=np.int64)
    if np.any(np.diff(utc) <= 0):
        raise ValueError('Calibration camera UTC must strictly increase')
    # PnP needs the saved grid, not the wearer-to-board placement.
    board = BoardSpec.from_dict(stereo['board'], pattern_only=True) if stereo.get('board') else BoardSpec()
    cache_path = ensure_stereo_corners_cache(session_dir, output_dir, board=board)
    objects = board.object_points()
    left = stereo['intrinsics']['left']
    k, d = np.asarray(left['camera_matrix']), np.asarray(left['distortion'])
    rect = stereo['rectification']
    r1, kr = np.asarray(rect['rotation_left']), np.asarray(rect['camera_matrix'])
    rows, poses, errors = [], [], []
    half = int(stereo['eye_layout']['left_half'])
    with np.load(cache_path, allow_pickle=False) as cache:
        if str(cache['session']) != session_dir.name or int(cache['expected_frames']) != count:
            raise ValueError('Chessboard cache does not match session calibration prefix')
        if [int(cache['width']), int(cache['height'])] != list(stereo['image_size']):
            raise ValueError('Chessboard pixels do not match stereo calibration image size')
        for frame, corners in zip(cache[f'frames{half}'], cache[f'points{half}']):
            if not 0 <= int(frame) < count or len(corners) != len(objects):
                raise ValueError('Chessboard cache has invalid frame indices or board geometry')
            points = cv2.fisheye.undistortPoints(
                corners.astype(np.float64).reshape(1, -1, 2), k, d, R=r1, P=kr,
            ).reshape(-1, 1, 2)
            solution = refined_board_pnp(objects, points, kr)
            if solution is None:
                continue
            rotation, translation, error = solution
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = rotation, translation
            rows.append(int(frame))
            poses.append(np.linalg.inv(pose))
            errors.append(error)
    if len(rows) < 2 * MIN_PAIRS:
        raise InsufficientVIObservations(f'Too few accepted independent chessboard poses: {len(rows)}')
    order = np.argsort(rows)
    rows = np.asarray(rows)[order]
    return ((utc[rows] - utc[0]) / 1e9, np.asarray(poses)[order],
            np.asarray(errors)[order], rows, int(utc[0]), (utc[-1] - utc[0]) / 1e9)


def make_pairs(times: np.ndarray, rotations: np.ndarray) -> tuple:
    pairs = []
    for i, stamp in enumerate(times):
        j = int(np.searchsorted(times, stamp + .2))
        if j >= len(times) or times[j] - stamp > .35:
            continue
        if np.max(np.diff(times[i:j+1])) > .17:
            continue
        relative = rotations[i].T @ rotations[j]
        if Rotation.from_matrix(relative).magnitude() > .7:
            continue
        pairs.append((i, j))
    if not pairs:
        raise InsufficientVIObservations('No continuous board rotation pairs for VI calibration')
    indices = np.asarray(pairs)
    return (times[indices[:, 0]], times[indices[:, 1]],
            rotations[indices[:, 0]].transpose(0, 2, 1) @ rotations[indices[:, 1]])


def split_board_pairs(start: np.ndarray, end: np.ndarray) -> tuple[dict, dict]:
    """Balance chronological board observations without sharing interval endpoints."""
    active = start >= 5.
    boundaries = np.unique(start[active])
    if not len(boundaries):
        raise InsufficientVIObservations('No board rotation pairs after the first five seconds')
    # Select using timestamps/counts only; never tune the split to fitted errors.
    def counts(boundary):
        first = int(np.count_nonzero(active & (end < boundary)))
        second = int(np.count_nonzero(active & (start >= boundary)))
        return first, second

    def balance(boundary):
        first, second = counts(boundary)
        return -min(first, second), abs(first-second), int(active.sum())-first-second

    split = float(min(boundaries, key=balance))
    masks = dict(board_all=active, board_first_half=active & (end < split),
                 board_second_half=active & (start >= split))
    first, second = counts(split)
    return masks, dict(split_policy='balanced_valid_board_pairs_after_5s_no_shared_endpoints',
                       split_time_s=split, valid_pair_start_s=float(start[active].min()),
                       valid_pair_end_s=float(end[active].max()),
                       rotation_pairs={key: int(mask.sum()) for key, mask in masks.items()},
                       boundary_excluded_pairs=int(active.sum())-first-second)


def fit_rotation_offset(start: np.ndarray, end: np.ndarray, relative: np.ndarray,
                        imu_times: np.ndarray, gyro: np.ndarray,
                        fixed_result: dict | None = None, *, fit_bias_only: bool = False,
                        require_excitation: bool = True) -> tuple[dict, np.ndarray]:
    """Match SO(3) increments; positive offset queries IMU later than camera."""
    if len(start) < MIN_PAIRS:
        raise InsufficientVIObservations(f'Insufficient rotation pairs: {len(start)} < {MIN_PAIRS}')
    steps = 32
    duration = end - start
    queries = start[:, None] + duration[:, None] * np.linspace(0, 1, steps+1)
    rates = Rotation.from_matrix(relative).as_rotvec() / duration[:, None]
    measured = np.stack([np.interp(queries.ravel(), imu_times, gyro[:, axis])
                         .reshape(queries.shape).mean(axis=1) for axis in range(3)], axis=1)
    singular = np.linalg.svd(rates - rates.mean(axis=0), compute_uv=False)
    if not require_excitation and fixed_result is None:
        raise ValueError('Excitation is required when estimating rotation and time offset')
    if require_excitation and (singular[0] < 1e-6 or singular[1] / singular[0] < GATE['second_excitation_ratio_min']):
        ratio = float(singular[1] / singular[0]) if singular[0] >= 1e-6 else 0.
        raise ValueError('Insufficient multi-axis rotation excitation: '
                         f"second/first={ratio:.4f}, required >= {GATE['second_excitation_ratio_min']:.4f}")
    initial = (np.asarray(fixed_result['R_bc']) if fixed_result is not None else
               Rotation.align_vectors(measured - measured.mean(axis=0),
                                      rates - rates.mean(axis=0))[0].as_matrix())

    def residual(params):
        shifted = queries + params[3]
        samples = np.stack([np.interp(shifted.ravel(), imu_times, gyro[:, axis])
                            .reshape(queries.shape) for axis in range(3)], axis=-1)
        increments = (.5 * (samples[:, :-1] + samples[:, 1:]) - params[4:7])
        increments *= (duration / steps)[:, None, None]
        matrices = Rotation.from_rotvec(increments.reshape(-1, 3)).as_matrix()
        matrices = matrices.reshape(len(start), steps, 3, 3)
        integrated = np.repeat(np.eye(3)[None], len(start), axis=0)
        for k in range(steps):
            integrated = integrated @ matrices[:, k]
        rbc = Rotation.from_rotvec(params[:3]).as_matrix() @ initial
        predicted = rbc[None] @ relative @ rbc.T[None]
        return Rotation.from_matrix(integrated.transpose(0, 2, 1) @ predicted).as_rotvec().ravel()

    if fixed_result is not None:
        params = np.r_[Rotation.from_matrix(np.asarray(fixed_result['R_bc']) @ initial.T).as_rotvec(),
                       fixed_result['time_offset_s'], fixed_result['gyro_bias_rad_s']]
        shifted = queries + params[3]
        if shifted.min() < imu_times[0] or shifted.max() > imu_times[-1]:
            raise ValueError('IMU does not cover the fixed calibration rotation pairs')
        if fit_bias_only:
            def bias_residual(bias):
                return residual(np.r_[params[:4], bias])

            fit = least_squares(bias_residual, np.zeros(3), bounds=(-.2, .2),
                                loss='soft_l1', f_scale=np.radians(.15), max_nfev=80)
            params[4:] = fit.x
            errors = np.degrees(np.linalg.norm(residual(params).reshape(-1, 3), axis=1))
            return dict(R_bc=fixed_result['R_bc'], time_offset_s=float(params[3]),
                        gyro_bias_rad_s=fit.x.tolist(), success=bool(fit.success),
                        at_parameter_bound=bool(np.any(fit.active_mask)),
                        jacobian_rank=int(np.linalg.matrix_rank(fit.jac)), pairs=len(start),
                        relative_rotation_error_deg=percentiles(errors)), errors
        return {}, np.degrees(np.linalg.norm(residual(params).reshape(-1, 3), axis=1))
    if fit_bias_only:
        raise ValueError('Bias-only fitting requires a fixed rotation and time offset')
    # Keep every query inside measured IMU coverage throughout optimization.
    lo = max(-.15, float(imu_times[0] - start.min()))
    hi = min(.15, float(imu_times[-1] - end.max()))
    if not lo < 0 < hi:
        raise ValueError('IMU does not cover the calibration rotation pairs')
    lower, upper = np.array([-np.inf]*3 + [lo] + [-.2]*3), np.array([np.inf]*3 + [hi] + [.2]*3)
    fit = least_squares(residual, np.zeros(7), bounds=(lower, upper), loss='soft_l1',
                        f_scale=np.radians(.15), max_nfev=120)
    errors = np.degrees(np.linalg.norm(residual(fit.x).reshape(-1, 3), axis=1))
    covariance = np.linalg.pinv(fit.jac.T @ fit.jac) * np.sum(fit.fun**2) / max(len(fit.fun)-7, 1)
    return dict(R_bc=(Rotation.from_rotvec(fit.x[:3]).as_matrix() @ initial).tolist(),
                time_offset_s=float(fit.x[3]), gyro_bias_rad_s=fit.x[4:7].tolist(),
                relative_rotation_error_deg=percentiles(errors), pairs=len(start),
                excitation_singular_values=singular.tolist(), second_over_first=float(singular[1]/singular[0]),
                linearized_time_offset_std_ms=float(np.sqrt(max(covariance[3, 3], 0))*1000),
                jacobian_rank=int(np.linalg.matrix_rank(fit.jac)),
                success=bool(fit.success), at_parameter_bound=bool(np.any(fit.active_mask)),
                evaluations=int(fit.nfev)), errors


def check_rotation_time(fits: dict, validation: dict) -> tuple[bool, dict]:
    all_fit, a, b = (fits[key] for key in ('board_all', 'board_first_half', 'board_second_half'))
    rotation_difference = float(np.degrees(Rotation.from_matrix(
        np.asarray(a['R_bc']).T @ np.asarray(b['R_bc'])).magnitude()))
    time_difference = abs(a['time_offset_s'] - b['time_offset_s']) * 1000
    checks = dict(
        fit_convergence=all(v['success'] and not v['at_parameter_bound'] for v in fits.values()),
        parameter_observability=all(v['jacobian_rank'] == 7 for v in fits.values()),
        rotation_excitation=all(v['second_over_first'] > GATE['second_excitation_ratio_min'] for v in fits.values()),
        offset_range=abs(all_fit['time_offset_s']) < .14,
        half_rotation_repeatability=rotation_difference < GATE['half_rotation_difference_max_deg'],
        half_time_repeatability=time_difference < GATE['half_time_difference_max_ms'],
        held_out_rotation=max(v['p95'] for v in validation.values()) < GATE['held_out_relative_rotation_p95_max_deg'],
    )
    return bool(all(checks.values())), dict(rotation_between_halves_deg=rotation_difference,
                                           time_offset_between_halves_ms=time_difference,
                                           failed_checks=[key for key, passed in checks.items() if not passed])


def _session_gate(repeatability: dict) -> tuple[list[str], list[dict]]:
    """Only Step 04 may continue through a finite half-rotation warning."""
    blocking = list(repeatability['failed_checks'])
    warnings = []
    key = 'half_rotation_repeatability'
    angle = repeatability['rotation_between_halves_deg']
    if key in blocking and np.isfinite(angle):
        blocking.remove(key)
        warnings.append(dict(code=key, measured_deg=angle,
                             limit_deg=GATE['half_rotation_difference_max_deg']))
    return blocking, warnings


def calibrate_vi_board(session_dir: Path, output_dir: Path, *, noise: dict | None = None) -> dict:
    """Publish a checked session profile or retain a failed report and stop."""
    session_dir, output_dir = Path(session_dir), Path(output_dir)
    target = output_dir / GENERATED_PROFILE_NAME
    target.unlink(missing_ok=True)
    report = dict(session=session_dir.name, source='independent_board_hand_eye',
                  scope='fixed chessboard in calibration prefix; no SLAM trajectory input',
                  board_pnp_policy=BOARD_PNP_POLICY,
                  rotation_time_checked=False, production_vi_ready=False, rotation_time_gate=GATE)
    try:
        stereo = json.loads((output_dir/'stereo_calibration.json').read_text(encoding='utf-8'))
        times, poses, errors, rows, origin, duration = board_rotations(session_dir, output_dir, stereo)
        report.update(pnp_frames=len(times), pnp_reprojection_rectified_px=percentiles(errors),
                      calibration_prefix_duration_s=float(duration),
                      board_geometry=stereo.get('board') or asdict(BoardSpec()))
        start, end, relative = make_pairs(times, poses[:, :3, :3])
        imu_utc, acc, gyro = _load_head_imu_utc(session_dir)
        measured = measured_mask(imu_utc, acc, gyro)
        imu_times = (imu_utc[measured] - origin) / 1e9
        gyro = gyro[measured]
        mask = (imu_times >= 0) & (imu_times <= duration)
        intervals = np.diff(imu_times[mask])
        if len(intervals) < 30:
            raise ValueError('Insufficient calibration IMU: fewer than 31 measured samples')
        frequency = float(1 / np.median(intervals))
        masks, split_stats = split_board_pairs(start, end)
        report.update(split_stats)
        print(f"[vi_calibration] split at {split_stats['split_time_s']:.3f}s by valid board pairs "
              f"({split_stats['rotation_pairs']['board_first_half']}/"
              f"{split_stats['rotation_pairs']['board_second_half']}; "
              f"{split_stats['boundary_excluded_pairs']} boundary pairs excluded)", flush=True)
        fits = {}
        report['fits'] = fits
        for name, keep in masks.items():
            print(f'[vi_calibration] {name}: {int(keep.sum())} rotation pairs', flush=True)
            try:
                fits[name], _ = fit_rotation_offset(start[keep], end[keep], relative[keep], imu_times, gyro)
            except ValueError:
                report['failed_fit_group'] = name
                raise
        validation = {}
        for train, test in [('board_first_half', 'board_second_half'), ('board_second_half', 'board_first_half')]:
            keep = masks[test]
            _, held_out = fit_rotation_offset(start[keep], end[keep], relative[keep], imu_times, gyro, fits[train])
            validation[f'{train}_on_{test}'] = percentiles(held_out)
        strict_pass, repeatability = check_rotation_time(fits, validation)
        blocking, warnings = _session_gate(repeatability)
        for item in warnings:
            print(f'[vi_calibration] WARNING session={session_dir.name} {item["code"]}: '
                  f'{item["measured_deg"]:.6f} deg >= {item["limit_deg"]:.3f} deg '
                  '(advisory, review required)', flush=True)
        noise = noise or json.loads(PROFILES_PATH.read_text())['profiles']['session_20260902_114304']['noise']
        frequency_error = abs(frequency / noise['frequency_hz'] - 1)
        gaps = missing_intervals(intervals)
        if len(gaps) or len(intervals) < 100 or frequency_error > .05:
            warnings.append(dict(code='calibration_imu', max_gap_s=float(intervals.max()),
                                 gap_count=len(gaps), intervals=len(intervals), frequency_hz_measured=frequency))
        state = 'failed' if blocking or frequency_error > .25 else ('warning' if warnings else 'pass')
        verdict = dict(strict_rotation_time_passed=strict_pass, validation_state=state,
                       validation_warnings=warnings, blocking_checks=blocking)
        report.update(held_out_relative_rotation_error_deg=validation, repeatability=repeatability,
                      rotation_time_checked=state != 'failed', **verdict, frequency_hz_measured=frequency,
                      max_imu_gap_s=float(intervals.max()))
        if blocking:
            raise ValueError(f'Independent VI rotation/time validation failed: '
                             f'{", ".join(blocking)}; see {output_dir/REPORT_NAME}')
        best = fits['board_all']
        r_raw = np.asarray(best['R_bc']) @ np.asarray(stereo['rectification']['rotation_left'])
        extrinsic = np.asarray(stereo['extrinsics']['T_right_left'])
        midpoint = -.5 * extrinsic[:3, :3].T @ extrinsic[:3, 3]
        # Noise is an explicit experiment assumption, never an Allan estimate from motion.
        if frequency_error > .25:
            raise ValueError('IMU frequency differs from the provisional VI noise profile by more than 25%')
        profile = dict(source='independent_board_hand_eye', evidence=str((output_dir/REPORT_NAME).resolve()),
                       board_pnp_policy=BOARD_PNP_POLICY,
                       session=session_dir.name, device_id=(stereo.get('calibration_source') or {}).get('device_id'),
                       camera_frame='rectified_left', stereo_geometry_signature=stereo_geometry_signature(stereo),
                       rotation_time_checked=True, R_bc=best['R_bc'], time_offset_s=best['time_offset_s'],
                       gyro_bias_rad_s=best['gyro_bias_rad_s'], midpoint_translation_in_imu_m=(-r_raw @ midpoint).tolist(),
                       translation_verified=False, noise_verified=False, accelerometer_bias_verified=False,
                       noise=noise, production_vi_ready=False, **verdict,
                       translation_assumption='IMU at stereo optical-centre midpoint; unmeasured PCB/optical-axis offset',
                       time_offset_convention='camera-aligned IMU time = mapped IMU time - time_offset_s')
        write_json_atomic(output_dir/REPORT_NAME, report)
        write_json_atomic(target, profile)
        try:
            resolve_vi_profile(session_dir, stereo, sensor='imu_stereo', profile_path=target, translation='midpoint')
        except Exception:
            target.unlink(missing_ok=True)
            raise
        np.savez(output_dir/'orbslam3/vi_calibration/board_pnp_poses.npz', time_s=times,
                 world_camera=poses, frame_rows=rows, reprojection_px=errors)
        print(f'[vi_calibration] {state.upper()}: offset={best["time_offset_s"]*1000:.3f} ms; profile={target}', flush=True)
        return profile
    except Exception as exc:
        target.unlink(missing_ok=True)
        report.update(rotation_time_checked=False, validation_state='failed', error=str(exc))
        write_json_atomic(output_dir/REPORT_NAME, report)
        raise


def calibrate_auto_vi(session_dir: Path, output_dir: Path) -> dict:
    """Prefer reviewed session parameters, otherwise run the original independent solver."""
    from slam_pipeline.orb_slam3_pipeline.vi_slam_settings import parameter_vi_profile

    target = output_dir / GENERATED_PROFILE_NAME
    target.unlink(missing_ok=True)
    report = output_dir / SELECTION_REPORT_NAME
    selection = dict(session=session_dir.name, policy='parameter_then_independent_board',
                     attempts=[], validation_state='failed', rotation_time_checked=False)
    try:
        stereo = json.loads((output_dir / 'stereo_calibration.json').read_text(encoding='utf-8'))
        stereo_selection = stereo.get('selection')
        if isinstance(stereo_selection, dict) and stereo_selection.get('policy') == 'stereo_board_v1':
            selection.update(stereo_policy='stereo_board_v1', stereo_winner=stereo_selection.get('winner'),
                             stereo_geometry_signature=stereo_geometry_signature(stereo))
        profile = parameter_vi_profile(session_dir, stereo, selection['attempts'], translation='midpoint')
        if profile is not None:
            source = 'Parameter'
            profile['parameter_path'] = profile.pop('profile_path')
            profile['parameter_sha256'] = profile.pop('profile_sha256')
            write_json_atomic(output_dir / REPORT_NAME, dict(
                session=session_dir.name, source=source, rotation_time_checked=True,
                parameter_path=profile['parameter_path'], parameter_sha256=profile['parameter_sha256'],
                validation_warnings=profile.get('validation_warnings', []),
                stereo_geometry_signature=profile['stereo_geometry_signature']))
            write_json_atomic(target, profile)
        else:
            source = 'independent_board_hand_eye'
            selection['attempts'].append(dict(source=source, passed=False, report=REPORT_NAME))
            profile = calibrate_vi_board(session_dir, output_dir)
            selection['attempts'][-1]['passed'] = True
        warnings = profile.get('validation_warnings', [])
        selection.update(selected_source=source, validation_state='warning' if warnings else 'pass',
                         validation_warnings=warnings, rotation_time_checked=True,
                         strict_rotation_time_passed=profile.get('strict_rotation_time_passed'))
        print(f'[vi_calibration] selected {source}', flush=True)
    except Exception as exc:
        target.unlink(missing_ok=True)
        selection['error'] = str(exc)
        raise
    finally:
        write_json_atomic(report, selection)
    return profile


def main() -> None:
    calibrate_auto_vi(capture_session_dir(), processed_session_dir())


if __name__ == '__main__':
    main()
