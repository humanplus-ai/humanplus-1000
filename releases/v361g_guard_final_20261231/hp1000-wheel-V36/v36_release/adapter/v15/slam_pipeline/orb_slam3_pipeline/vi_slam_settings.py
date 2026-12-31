"""Native VI settings from checked session calibration."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from data.data_process.stereo_calibration import write_slam_settings
from session_config import capture_session_dir, processed_session_dir
from slam_pipeline.orb_slam3_pipeline.compatibility import legacy_xz_enabled, stereo_geometry_signature

ENV_SENSOR = 'EGOGARMENT_ORB_SENSOR'
ENV_PROFILE = 'EGOGARMENT_ORB_VI_PROFILE'
ENV_TRANSLATION = 'EGOGARMENT_ORB_VI_TRANSLATION'
ENV_DEVICE_CALIBRATION = 'EGOGARMENT_ORB_VI_DEVICE_CALIBRATION'
PROFILES_PATH = Path(__file__).with_name('vi_profiles.json')
OFFSET_CONVENTION = 'camera-aligned IMU time = mapped IMU time - time_offset_s'
PARAMETER_PROFILES = ('slam_vi_profile.json', 'vi_profile.json', 'vi_candidate.json')
GENERATED_PROFILE_NAME = 'orbslam3/slam_vi_profile.json'


def midpoint_profile(document: dict, profile: dict) -> dict:
    """Place the IMU at the optical midpoint of this pair, in the IMU frame.

    T_right_left maps raw left coordinates into raw right. R_bc maps rectified
    left into the IMU. The T_b_c1 translation points from the IMU to the left
    camera, hence the minus sign. Never reuse a cached or fitted translation.
    """
    extr = document['extrinsics']
    pair = np.asarray(extr['T_right_left'], dtype=float)
    rect = np.asarray(document['rectification']['rotation_left'], dtype=float)
    rotation = np.asarray(profile['R_bc'], dtype=float)
    if (pair.shape != (4, 4) or not np.isfinite(pair).all()
            or not np.allclose(pair[3], [0, 0, 0, 1], atol=1e-12, rtol=0)):
        raise ValueError('Invalid stereo transform for IMU midpoint')
    for r in (pair[:3, :3], rect, rotation):
        if (r.shape != (3, 3) or not np.isfinite(r).all()
                or not np.allclose(r.T @ r, np.eye(3), atol=1e-6, rtol=0)
                or not np.isclose(np.linalg.det(r), 1., atol=1e-6, rtol=0)):
            raise ValueError('Invalid rotation for IMU midpoint')
    right_center = -pair[:3, :3].T @ pair[:3, 3]
    baseline = float(extr['baseline_m'])
    if not (np.isfinite(baseline) and baseline > 0 and np.linalg.norm(right_center) > 0
            and np.isclose(np.linalg.norm(right_center), baseline, atol=1e-6)):
        raise ValueError('Inconsistent session stereo geometry for IMU midpoint')
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = -(rotation @ rect) @ (right_center * .5)
    return dict(profile, T_b_c1=transform.tolist(), translation_choice='midpoint',
                translation_in_imu_m=transform[:3, 3].tolist(),
                midpoint_translation_in_imu_m=transform[:3, 3].tolist(),
                translation_verified=False, midpoint_baseline_m=baseline,
                translation_assumption='IMU at session stereo optical midpoint; unmeasured PCB offset')


def parameter_vi_profile(session_dir: Path, document: dict, attempts: list,
                         *, translation: str | None = None) -> dict | None:
    """Use only verified, session-bound VI parameters in the current rectified frame."""
    selection = document.get('selection')
    if (isinstance(selection, dict) and selection.get('policy') == 'stereo_board_v1'
            and selection.get('winner') != 'parameter'):
        # A matching geometry hash alone cannot prove this session's new fit used Parameter.
        attempts.append(dict(source='Parameter', passed=False, skipped=True,
                             stereo_winner=selection.get('winner'),
                             error='Selected stereo requires independent session VI'))
        return None
    folder = session_dir / 'Parameter'
    manifest = folder / 'reconstruction_parameters.json'
    for name in PARAMETER_PROFILES:
        path = folder / name
        if not path.is_file():
            continue
        try:
            raw = path.read_bytes()
            meta = json.loads(manifest.read_bytes()) if manifest.is_file() else {}
            if not isinstance(meta, dict):
                raise ValueError('Invalid Parameter manifest')
            bound = Path(meta.get('session_path') or '').name
            if bound and bound != session_dir.name:
                raise ValueError('Parameter manifest belongs to another session')
            expected = meta.get('files_sha256', {}).get(name)
            checksum = hashlib.sha256(raw).hexdigest()
            if expected and checksum != expected:
                raise ValueError('Parameter profile SHA-256 mismatch')
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError('Invalid Parameter profile')
            if name == 'vi_candidate.json' and (meta.get('vi_candidate_only') is True
                                                or data.get('vi_screening_passed') is not True):
                raise ValueError('Batch VI candidate did not pass screening')
            if not data.get('session') and bound == session_dir.name and expected:
                data['session'] = bound
            if session_dir.name in data.get('fit_failed_sessions', []):
                raise ValueError('Session listed among failed VI fits')
            profile = _checked_profile(session_dir, document, data, path, checksum,
                                       (translation or os.environ.get(ENV_TRANSLATION, 'midpoint')).strip().lower())
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
            attempts.append(dict(source='Parameter', path=str(path), passed=False, error=str(exc)))
            print(f'[vi_calibration] skip {path}: {exc}', flush=True)
            continue
        attempts.append(dict(source='Parameter', path=str(path), passed=True, sha256=checksum))
        return profile
    if not attempts:
        attempts.append(dict(source='Parameter', passed=False, error='No VI profile'))
    return None


def resolve_vi_profile(session_dir: Path, document: dict, *, sensor: str | None = None,
                       profile_path: Path | None = None, translation: str | None = None) -> dict | None:
    sensor = (sensor or os.environ.get(ENV_SENSOR, 'auto')).strip().lower()
    translation = (translation or os.environ.get(ENV_TRANSLATION, 'midpoint')).strip().lower()
    if sensor not in {'auto', 'stereo', 'imu_stereo'}:
        raise ValueError(f'Unknown ORB sensor: {sensor}')
    if legacy_xz_enabled():
        if sensor == 'imu_stereo':
            raise ValueError('Native VI cannot be combined with --legacy-xz')
        return None
    if sensor == 'stereo':
        return None
    supplied = profile_path or os.environ.get(ENV_PROFILE)
    if not supplied:
        checked = parameter_vi_profile(session_dir, document, [], translation=translation)
        if checked is not None:
            return checked
    path = Path(supplied).expanduser().resolve() if supplied else PROFILES_PATH
    raw = path.read_bytes()
    document_profile = json.loads(raw)
    profile = document_profile if supplied else document_profile['profiles'].get(session_dir.name)
    if profile is None:
        if sensor == 'imu_stereo':
            raise ValueError(f'No checked VI profile for {session_dir.name}; supply --vi-profile')
        return None
    return _checked_profile(session_dir, document, profile, path, hashlib.sha256(raw).hexdigest(), translation)


def _checked_profile(session_dir, document, profile, path, checksum, translation):
    if profile.get('profile_scope') in ('device', 'device_groups'):
        raise ValueError('Shared device VI profiles are disabled')
    if (profile.get('candidate_only', False) is not False
            or profile.get('vi_screening_passed', True) is not True):
        raise ValueError('Unapproved VI candidate')
    if profile.get('session') != session_dir.name:
        raise ValueError('VI profile belongs to another session')
    if profile.get('camera_frame') != 'rectified_left' or profile.get('rotation_time_checked') is not True:
        raise ValueError('VI requires checked rotation/time for rectified left camera')
    if profile.get('stereo_geometry_signature') != stereo_geometry_signature(document):
        raise ValueError('VI profile does not match current stereo calibration')
    rotation = np.asarray(profile['R_bc'], dtype=np.float64)
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6)):
        raise ValueError('VI camera-to-IMU rotation must be in SO(3)')
    if profile.get('time_offset_convention', OFFSET_CONVENTION) != OFFSET_CONVENTION:
        raise ValueError('Incompatible VI time offset convention')
    offset = float(profile['time_offset_s'])
    if not np.isfinite(offset) or abs(offset) > .15:
        raise ValueError('Invalid effective IMU time offset')
    if translation == 'midpoint':
        profile = midpoint_profile(document, profile)
    transform = np.eye(4)
    transform[:3, :3] = rotation
    if translation in {'midpoint', 'calibrated', 'experimental'}:
        key = 'midpoint_translation_in_imu_m' if translation == 'midpoint' else 'translation_in_imu_m'
        if np.asarray(profile.get(key)).shape != (3,):
            raise ValueError('VI translation must be a 3-vector')
    if translation == 'midpoint':
        transform[:3, 3] = profile['midpoint_translation_in_imu_m']
    elif translation == 'calibrated':
        if profile.get('translation_verified') is not True:
            raise ValueError('Requested calibrated translation is not verified')
        transform[:3, 3] = profile['translation_in_imu_m']
    elif translation == 'experimental':
        if (profile.get('source') != 'experimental_camera_imu_transfer'
                or profile.get('source_status') != 'EXPERIMENTAL_ONLY'):
            raise ValueError('Experimental translation requires a transferred experimental CameraIMU profile')
        transform[:3, 3] = profile['translation_in_imu_m']
    elif translation != 'zero':
        raise ValueError(f'Unknown VI translation choice: {translation}')
    if not np.isfinite(transform).all():
        raise ValueError('Invalid VI translation')
    noise = {key: float(profile['noise'][key]) for key in
             ('noise_gyro', 'noise_acc', 'gyro_walk', 'acc_walk', 'frequency_hz')}
    if any(not np.isfinite(v) or v <= 0 for v in noise.values()):
        raise ValueError('VI noise parameters must be finite and positive')
    return {**profile, 'profile_path': str(path),
            'profile_sha256': checksum,
            'translation_choice': translation, 'T_b_c1': transform.tolist(), 'noise': noise,
            'time_offset_s': offset,
            'time_offset_convention': OFFSET_CONVENTION,
            'bias_input': 'raw SI measurements; native online bias estimation; no pre-subtraction'}


def emit_vi_slam_settings(output_dir: Path, *, settings_id: int = 6, fps: int = 30,
                          session_dir: Path | None = None, profile: dict | None = None) -> Path:
    document = json.loads((output_dir / 'stereo_calibration.json').read_text(encoding='utf-8'))
    if profile is None:
        profile = resolve_vi_profile(session_dir or capture_session_dir(), document, sensor='imu_stereo')
    imu = {**profile['noise'], 'T_b_c1': profile['T_b_c1']}
    target = output_dir / 'orbslam3' / 'vi_settings'
    target.mkdir(parents=True, exist_ok=True)
    path = target / f'{int(settings_id)}.yaml'
    write_slam_settings(path, camera_matrix=np.asarray(document['rectification']['camera_matrix']),
                        baseline_m=float(document['extrinsics']['baseline_m']),
                        input_size=tuple(document['rectification']['output_size']), fps=int(fps),
                        source='native VI; provenance and unverified assumptions in slam_vi_settings.json', imu=imu)
    (target / 'slam_vi_settings.json').write_text(json.dumps(profile, indent=2), encoding='utf-8')
    return path


RUN = dict(output_dir=processed_session_dir(), settings_id=6, fps=30)


def main() -> None:
    emit_vi_slam_settings(Path(RUN['output_dir']), settings_id=int(RUN['settings_id']), fps=int(RUN['fps']))


if __name__ == '__main__':
    main()
