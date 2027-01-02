import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


V15 = Path(__file__).resolve().parent / 'v15'
REVISION = '23163aadbd0da95d287d3064541ec6ee54b730c4'


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    pending = path.with_suffix('.pending')
    with pending.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
    pending.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime():
    if os.getenv('HP_BOARD_BINDING'):
        os.environ.pop('EGOGARMENT_BOARD_SETUP', None)
        from data.data_process import config
        config._assign_board_numbers(json.loads(os.environ['HP_BOARD_BINDING'])['profile'])
    import data.data_process as data
    import slam_pipeline.orb_slam3_pipeline as orb
    import cv2

    cv2.setNumThreads(2)
    os.environ.setdefault('SLURM_CPUS_PER_TASK', os.environ.get('SMPL_CORNER_WORKERS', '5'))
    os.environ['EGOGARMENT_SHARE_HAND_RECTIFICATION'] = '0'
    engine = Path(orb.__file__).resolve().parents[2]
    data.__path__.insert(0, str(V15 / 'data/data_process'))
    orb.__path__.insert(0, str(V15 / 'slam_pipeline/orb_slam3_pipeline'))
    from slam_pipeline.orb_slam3_pipeline import vi_slam_settings
    vi_slam_settings.PROFILES_PATH = engine / 'slam_pipeline/orb_slam3_pipeline/vi_profiles.json'
    return engine


def select(raw, target):
    from data.data_process import stereo_parameter_selection as selection
    from data.data_process.hand_eye_layout import physical_left_half
    from scripts import calibrate_0912_device
    from slam_pipeline.orb_slam3_pipeline.compatibility import stereo_geometry_signature

    if (not Path(selection.__file__).is_relative_to(V15)
            or Path(calibrate_0912_device.__file__).resolve().parent != V15.parent / 'scripts'):
        raise RuntimeError('Incorrect stereo selection module')
    board = selection.sc.BoardSpec.from_dict(read(raw / 'Parameter/calibration_board.json')['board'], pattern_only=True)
    parameter, rejection = selection.sc._read_session_parameter(raw)
    if rejection and (raw / 'Parameter/stereo_calibration.json').exists():
        raise ValueError(rejection)
    path = target / 'stereo_calibration.json'
    if (target / 'stereo_selection.json').exists() or (target / 'orbslam3/slam_metadata.json').exists():
        raise FileExistsError('Selection requires a fresh workspace')
    selection.select_session(raw, target, board, parameter, rejected_input=rejection)
    document = read(path)
    if os.getenv('HP_BOARD_BINDING'):
        document.setdefault('board', {}).update(json.loads(os.environ['HP_BOARD_BINDING'])['profile'])
    chosen = document['selection']
    left = physical_left_half(document)
    median = chosen['full']['disparity_p50_px']
    if not math.isfinite(median) or median <= 0:
        raise ValueError('Nonpositive measured disparity')
    document['rectification']['disparity_px'] = dict(document['rectification'].get('disparity_px') or {}, p50=median)
    write(path, document)
    check = selection.qa.run_selfcheck(dict(selection.qa.RUN, session_dir=raw, output_dir=target))
    if check.get('passed') is not True:
        raise ValueError('Stereo selfcheck failed')
    receipt = dict(revision=REVISION, session=raw.name, winner=chosen['winner'], left=left,
                   professional_packages=[path.name for path in selection._packages()],
                   original_left=parameter['slam']['left_half'] if parameter else None,
                   geometry=stereo_geometry_signature(document), calibration_sha256=digest(path),
                   selection_sha256=digest(target / 'stereo_selection.json'),
                   settings_sha256=digest(target / 'orbslam3/6.yaml'), independent_split=chosen['independent_split'])
    if os.getenv('HP_BOARD_BINDING'):
        receipt['board_binding'] = json.loads(os.environ['HP_BOARD_BINDING'])
    write(target / 'geometry.json', receipt)
    print('GEOMETRY', receipt, flush=True)
    return receipt


def verify(raw, target):
    receipt = read(target / 'geometry.json')
    selection = read(target / 'stereo_selection.json')
    document = read(target / 'stereo_calibration.json')
    if (receipt.get('board_binding') != json.loads(os.environ.get('HP_BOARD_BINDING') or 'null')
            or receipt['revision'] != REVISION or receipt['session'] != raw.name
            or selection['session'] != raw.name or selection['winner'] != receipt['winner']
            or document['slam']['left_half'] != receipt['left'] or document['selection']['winner'] != receipt['winner']
            or receipt['selection_sha256'] != digest(target / 'stereo_selection.json')
            or receipt['calibration_sha256'] != digest(target / 'stereo_calibration.json')
            or receipt['settings_sha256'] != digest(target / 'orbslam3/6.yaml')):
        raise ValueError('Geometry changed after selection')
    return receipt


def calibrate(raw, target):
    from native import dense_corners
    from slam_pipeline.orb_slam3_pipeline import vi_board_calibration as board, vi_slam_settings as settings

    manifest = read(raw / 'Parameter/reconstruction_parameters.json')
    settings.PARAMETER_PROFILES = tuple(name for name in settings.PARAMETER_PROFILES
        if Path(manifest.get('session_path') or '').name == raw.name and manifest.get('files_sha256', {}).get(name))
    report = target / board.REPORT_NAME
    try:
        return board.calibrate_auto_vi(raw, target)
    except ValueError as error:
        if not isinstance(error, board.InsufficientVIObservations) and not str(error).startswith(
                ('Independent VI rotation/time validation failed:', 'Insufficient multi-axis rotation excitation:')):
            raise
        shutil.copyfile(report, report.with_name('stride4.json'))
        selection = target / board.SELECTION_REPORT_NAME
        shutil.copyfile(selection, selection.with_name('stride4_selection.json'))
        board.ensure_stereo_corners_cache = dense_corners
        return board.calibrate_auto_vi(raw, target)


def recoverable(error):
    if isinstance(error, RuntimeError):
        return str(error).startswith(('Native VI has no usable final poses',
                                      'Native VI did not finish IMU initialization and BA2;'))
    return isinstance(error, ValueError) and str(error).startswith((
        'Independent VI rotation/time validation failed:', 'Insufficient multi-axis rotation excitation:',
        'Insufficient calibration IMU', 'Insufficient measured IMU intervals',
        'IMU does not cover the camera sequence', 'IMU needs a sample before the first camera frame',
        'IMU frequency differs from the ', 'Insufficient new IMU samples for frame preintegration'))


def precheck_imu(raw, target, clock, prefix, ticks):
    import numpy as np
    from slam_pipeline.orb_slam3_pipeline.vi_imu_stream import missing_intervals

    if not 1 < prefix < len(clock) or not np.all(np.diff(clock) > 0) or not np.all(np.diff(ticks) > 0):
        raise ValueError('Invalid calibration camera timeline')
    intervals = np.diff(ticks)
    prefix_samples = ticks[(ticks >= clock[0]) & (ticks <= clock[prefix-1])]
    gaps = missing_intervals(intervals)
    interior = gaps[(ticks[gaps] >= clock[0] + 150_000_000) &
                    (ticks[gaps+1] <= clock[-2] - 150_000_000)]
    reason = None
    if len(prefix_samples) < 31:
        reason = 'Insufficient calibration IMU: fewer than 31 measured samples'
    report = dict(session=raw.name, policy='vi_only', prefix_samples=len(prefix_samples),
                  gap_count=len(gaps), interior_gaps=len(interior), reason=reason,
                  gaps_over_100ms=int(np.count_nonzero(intervals > 100_000_000)),
                  repair_policy='linear_between_measured_endpoints',
                  gaps=[dict(start_ns=int(ticks[index]), stop_ns=int(ticks[index+1]),
                             gap_ms=float(intervals[index])/1e6) for index in gaps])
    write(target / 'vi_precheck.json', report)
    if len(gaps):
        print('IMU_GAPS', raw.name, len(gaps), 'max_ms', float(intervals.max()) / 1e6, flush=True)
    if reason:
        write(target / 'vi_exclusion.json', dict(session=raw.name, reason=reason))
        raise ValueError(reason)


def attempt(raw, target):
    engine = runtime()
    import torch
    from data.data_process.frames_synced import load_frames_synced
    from slam_pipeline.orb_slam3_pipeline import slam_stereo, vi_board_calibration, vi_imu_stream

    torch.set_num_threads(2)
    if not all(Path(module.__file__).is_relative_to(V15) for module in (slam_stereo, vi_board_calibration, vi_imu_stream)):
        raise RuntimeError('Unexpected SLAM frontend')
    slam_stereo._WORKSPACE = engine
    orb = target / 'orbslam3'
    geometry = verify(raw, target)
    sensor = 'imu_stereo'
    os.environ['EGOGARMENT_ORB_SENSOR'] = sensor
    os.environ.pop('EGOGARMENT_ORB_VI_PROFILE', None)
    os.environ['EGOGARMENT_ORB_VI_TRANSLATION'] = 'midpoint'
    profile = orb / 'slam_vi_profile.json'
    try:
        if (target / 'vi_exclusion.json').exists():
            exclusion = read(target / 'vi_exclusion.json')
            if exclusion.get('session') != raw.name:
                raise ValueError('Invalid IMU precheck receipt')
            raise ValueError(exclusion['reason'])
        calibrate(raw, target)
        slam_stereo.run_slam_track_segment(raw, target, settings_id=6, max_frames=0, frame_stride=1,
            show_viewer=False, progress_every=200, include_calibration_prefix=True, checkpoint_every=600,
            sensor=sensor, vi_profile_path=profile, vi_translation='midpoint')
    except (ValueError, RuntimeError) as error:
        if not (isinstance(error, vi_board_calibration.InsufficientVIObservations) or recoverable(error)):
            raise
        write(orb / 'rejection.json', dict(session=raw.name, reason=str(error), error=type(error).__name__))
        print('VI_REJECTED', error, flush=True)
        return 42
    meta = read(orb / 'slam_metadata.json')
    track = torch.load(orb / 'slam_trajectory.pt', map_location='cpu', weights_only=False)
    rows, prefix = load_frames_synced(raw, apply_pipeline_window=False)
    excluded = meta['vi']['input_audit']['excluded_tail_frames']
    utc = torch.tensor([int(row['utc_ns']) for row in rows], dtype=torch.int64)
    if (excluded not in (0, 1) or not 0 < prefix < len(rows) - excluded or not torch.all(utc.diff() > 0)
            or prefix != meta['calibration_prefix_frames'] or meta['frames']['written'] != len(rows) - excluded
            or not torch.equal(track['utc_ns'], utc[:len(rows) - excluded])):
        raise ValueError('Unexpected SLAM exposure timeline')
    if (meta['sensor'] != 'ORB_SLAM3 ' + sensor.upper() or meta['left_half'] != geometry['left']
            or meta['stereo_geometry_signature'] != geometry['geometry'] or meta.get('online_checkpoint')
            or track['pose_source'] != 'shutdown_reference_keyframes'
            or meta['frames']['written'] != meta['frames']['requested']):
        raise ValueError('Unexpected final SLAM export')
    from native import validate_native
    validate_native(track, meta)
    return 0


def track(raw, target):
    geometry = verify(raw, target)
    orb = target / 'orbslam3'
    if (target / 'rejected_vi').exists() or any(entry.name != '6.yaml' for entry in orb.iterdir()):
        raise FileExistsError('Expected fresh tracking directory')
    start = time.monotonic()
    result = subprocess.run([sys.executable, '-Bu', str(Path(__file__).resolve()), 'vi'])
    attempt_info = dict(mode='vi', seconds=time.monotonic()-start, code=result.returncode)
    if result.returncode:
        reason = f'VI worker exited {result.returncode}'
        if result.returncode == 42:
            rejection = read(orb / 'rejection.json')
            if rejection['session'] != raw.name or not rejection['reason']:
                raise ValueError('Invalid VI rejection')
            reason = rejection['reason']
        write(orb / 'vi_failure.json', dict(session=raw.name, policy='vi_only', reason=reason, **attempt_info))
        if result.returncode == 42:
            raise RuntimeError(f'VI rejected: {reason}')
        result.check_returncode()
    verify(raw, target)
    meta = read(orb / 'slam_metadata.json')
    if meta['sensor'] != 'ORB_SLAM3 IMU_STEREO' or (meta.get('vi') or {}).get('rotation_time_checked') is not True:
        raise ValueError('Expected validated stereo VI')
    warnings = meta['vi'].get('validation_warnings', [])
    route = dict(method='warning_vi' if warnings else 'vi', policy='vi_only', sensor=meta['sensor'], attempts=[attempt_info],
                 excluded_tail_frames=meta['frames']['formal_segment'] - meta['frames']['written'],
                 tracked=meta['frames']['tracked'], written=meta['frames']['written'],
                 warnings=warnings, geometry=geometry, prefetch_depth=8)
    write(orb / 'route.json', route)
    print('SLAM_ROUTE', route, flush=True)


if __name__ == '__main__':
    capture = Path(os.environ['RAW_ROOT']) / os.environ['S']
    destination = Path(os.environ['T'])
    if sys.argv[1] == 'select':
        runtime()
        select(capture, destination)
    elif sys.argv[1] == 'track':
        track(capture, destination)
    elif sys.argv[1] == 'vi':
        sys.exit(attempt(capture, destination))
    else:
        raise ValueError('Unknown adaptive stage')
