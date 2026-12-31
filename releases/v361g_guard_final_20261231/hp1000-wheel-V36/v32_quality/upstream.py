import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time


ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
V24 = Path('/data/jiajun/runs/humanplus-wheel_20261224/hp1000-wheel/v24_raw5')
RAW = BASE / 'recovery/raw5/raw'
ADAPTER = BASE / 'v36_release/adapter'
STEPS = {
    'imu': ['rot.pt', 'timestamps_utc_ns.pt', 'imu_metadata.json'],
    'lip': ['pose_base_lip.pt', 'timestamps_utc_ns_lip.pt'],
    'stereo': ['stereo_calibration.json', 'stereo_calibration_selfcheck.json', 'orbslam3/6.yaml',
               'stereo_selection.json', 'geometry.json'],
    'mount': ['camera_smpl_calibration.json'],
    'vi': ['orbslam3/slam_trajectory.pt', 'orbslam3/slam_metadata.json', 'orbslam3/route.json'],
    'align': ['orbslam3/slam_world_alignment.pt', 'orbslam3/slam_world_alignment.json'],
    'hands': [],
    'fusion': ['head_imu_metadata.json', 'fused_pre_ik.pt'],
    'depth': ['release/depth_full_float32.h5', 'release/depth_full_float32.h5.utc.npy',
              'release/depth_full_float32.h5.filled.npy'],
}


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def write(path, data):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
    Path(stream.name).replace(path)


def launch(command, env, log, timeout, cancelled=None):
    if cancelled is not None and cancelled.is_set():
        raise RuntimeError('Concurrent stage failed')
    with log.open('x') as stream:
        task = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            if cancelled is None:
                return task.wait(timeout=timeout)
            deadline = time.monotonic() + timeout
            while task.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                if cancelled.wait(min(.25, remaining)):
                    raise RuntimeError('Concurrent stage failed')
            return task.returncode
        except BaseException:
            try:
                os.killpg(task.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            task.wait()
            raise


def preflight(raw, args):
    if args.profile != 'male_171' or (raw / 'Parameter/smpl_body_shape.json').exists():
        raise ValueError('Record-specific input requires the calibrated record adapter')
    required = ['frames.csv', 'imu.csv', 'imu_samples.jsonl', 'stereo.mkv', 'tpose_samples.jsonl',
                'Parameter/reconstruction_parameters.json', 'Parameter/calibration_board.json']
    for name in required:
        if not (raw / name).is_file() or not (raw / name).stat().st_size:
            raise FileNotFoundError(name)
    board = json.loads((raw / required[-1]).read_text())['board']
    spec = json.loads((raw / required[-2]).read_text())
    dimensions = ('inner_cols', 'inner_rows', 'square_size_m')
    geometry = tuple(board[key] for key in dimensions)
    layout = {(11, 8, .05): 'small', (7, 5, .103): 'big'}.get(geometry)
    if not layout:
        raise ValueError('Unknown calibration board geometry')
    stereo = raw / 'Parameter/stereo_calibration.json'
    reference = json.loads(stereo.read_text()).get('board', {}) if stereo.exists() else {}
    if any(key in reference and reference[key] != board[key] for key in dimensions):
        raise ValueError('Conflicting calibration board geometries')
    if layout == 'small' and any(entry.get('heel_midpoint_board_center_distance_m', .6) != .6
                                 or entry.get('placement', 'floor') != 'floor' for entry in (board, reference)):
        raise ValueError('Legacy RAW supports only a 60 cm floor setup for the small board')
    sources = sorted(path for path in raw.rglob('*') if path.is_file() and path.suffix in ('.json', '.csv', '.mkv', '.npz', '.jsonl'))
    identity = [(str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns) for path in sources]
    scripts = [Path(__file__), args.v24 / 'env.sh', args.v24 / 'step.sh', *sorted(args.v24.glob('*.py'))]
    scripts.extend([ADAPTER / 'adaptive.py', ADAPTER / 'native.py', *sorted((ADAPTER / 'v15').rglob('*.py')),
                    *sorted((ADAPTER / 'scripts').glob('*.py'))])
    stamp = hashlib.sha256(json.dumps([identity, [digest(path) for path in scripts], str(args.v24), args.profile]).encode()).hexdigest()
    return stamp, dict(BOARD=layout, DEVICE=spec['device_label'].lower())


def invoke(stage, work, env, args):
    header, commands = (args.v24 / 'step.sh').read_text().split('\n', 1)
    if header != 'source "$(dirname "$0")/env.sh"':
        raise ValueError('Unknown upstream step dispatcher')
    setup = '''source "$V24/env.sh"
export EGOGARMENT_SESSIONS_ROOT="$INPUT_RAW" RAW_ROOT="$INPUT_RAW" EGOGARMENT_SMPL_BETA_PROFILE="$PROFILE"
'''
    if stage in ('stereo', 'vi'):
        commands = 'exec "$PY" -Bu "$ADAPTIVE" ' + ('select' if stage == 'stereo' else 'track')
    variables = dict(os.environ, **env, V24=str(args.v24), ADAPTIVE=str(ADAPTER / 'adaptive.py'), INPUT_RAW=str(args.raw), PROFILE=args.profile,
                     BATCH=os.path.relpath(work, args.v24), STEP=stage, CUDA_VISIBLE_DEVICES=args.device)
    return launch(['bash', '-c', setup + commands], variables, work / (stage + '.log'), args.timeout,
                  getattr(args, 'cancelled', None))


def inventory(work):
    return {str(path.relative_to(work)): digest(path) for name in ('processed', 'vidi')
            for path in sorted((work / name).rglob('*')) if path.is_file()}


def advance(stage, folder, previous, stamp, env, args):
    marker = folder / (stage + '.json')
    if marker.exists():
        data = json.loads(marker.read_text())
        work = folder / data['work']
        if data['parent'] != stamp or not work.is_dir() or inventory(work) != data['files']:
            raise ValueError('Changed dependencies or damaged checkpoint; use a new run')
        return work, digest(marker), dict(stage=stage, resumed=True, method=data['method'])
    work = Path(tempfile.mkdtemp(dir=folder, prefix=stage + '.'))
    if previous:
        for name in ('processed', 'vidi'):
            if (previous / name).exists():
                shutil.copytree(previous / name, work / name)
    source = work / 'processed' / folder.name
    started = time.monotonic()
    method = stage
    code = invoke(stage, work, env, args)
    if code:
        raise RuntimeError(f'{method} exited {code}: {work.name}/{method}.log')
    if stage == 'vi':
        method = json.loads((source / 'orbslam3/route.json').read_text())['method']
    required = [source / name for name in STEPS[stage]]
    if stage == 'hands':
        required.extend(work / 'vidi' / folder.name / name for name in ('input.json', 'mano.npz'))
    for path in required:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
    stats = dict(stage=stage, method=method, seconds=time.monotonic()-started)
    write(marker, dict(**stats, work=work.name, parent=stamp, files=inventory(work)))
    return work, digest(marker), stats


def run_one(session, args, result):
    if not re.fullmatch(r'session_\d{8}_\d{6}', session):
        raise ValueError('Invalid session name')
    folder = args.run / session
    folder.mkdir(exist_ok=True)
    with (folder / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stamp, env = preflight(args.raw / session, args)
        work = None
        for stage in STEPS:
            result['stage'] = stage
            print(session, stage, flush=True)
            work, stamp, stats = advance(stage, folder, work, stamp, dict(env, S=session), args)
            result['steps'].append(stats)
            if stage == args.until:
                break
        result.update(status='READY' if stage in ('fusion', 'depth') else 'INCOMPLETE', source=str(work))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('sessions', nargs='+')
    parser.add_argument('--device', default='0')
    parser.add_argument('--profile', choices=['male_171'], required=True)
    parser.add_argument('--raw', type=Path, default=RAW)
    parser.add_argument('--v24', type=Path, default=V24)
    parser.add_argument('--timeout', type=int, default=1800)
    parser.add_argument('--until', choices=STEPS, default='fusion')
    args = parser.parse_args()
    args.run, args.raw, args.v24 = args.run.resolve(), args.raw.resolve(), args.v24.resolve()
    if args.timeout < 1 or not args.raw.is_dir() or not args.v24.is_dir():
        parser.error('Expected valid roots and positive timeout')
    args.run.mkdir(parents=True, exist_ok=True)
    failed = False
    with (args.run / f'upstream_{time.time_ns()}.jsonl').open('x') as stream:
        for session in dict.fromkeys(args.sessions):
            result = dict(session=session, stage='preflight', steps=[])
            try:
                run_one(session, args, result)
            except Exception as error:
                result.update(status='FAILED', reason=str(error))
                failed = True
            stream.write(json.dumps(result, allow_nan=False) + '\n')
            stream.flush()
            print(session, result['status'], result.get('reason', ''), flush=True)
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
