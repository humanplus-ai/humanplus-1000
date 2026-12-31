import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from upstream import BASE, RAW, ROOT, digest, inventory, launch, write

sys.path.insert(0, str(BASE / 'v31_batch'))
import batch31


ARTIFACTS = dict(batch31.ARTIFACTS, height='height.npz')


def source_for(session, args):
    if args.upstream is None:
        return args.fresh
    folder = args.upstream / session
    marker = next((folder / (stage + '.json') for stage in ('depth', 'fusion') if (folder / (stage + '.json')).is_file()), None)
    if not marker:
        raise ValueError('No completed upstream fusion checkpoint')
    data = json.loads(marker.read_text())
    work = folder / data['work']
    if inventory(work) != data['files']:
        raise ValueError('Damaged upstream products')
    return work


def dependencies(session, fresh, args):
    source = fresh / 'processed' / session
    raw = args.raw / session
    hand = fresh / 'vidi' / session
    paths = []
    for path in batch31.inputs(session, hand):
        if path.is_relative_to(batch31.FRESH / 'processed'):
            path = fresh / path.relative_to(batch31.FRESH)
        elif path.is_relative_to(batch31.BUNDLE / 'support/raw5/raw'):
            path = raw / path.name
        if path == source / 'fused_pre_ik.pt' and args.allow_lip and not path.exists():
            continue
        paths.append(path)
    paths.extend(source / name for name in ('camera_smpl_calibration.json', 'stereo_calibration_selfcheck.json'))
    paths.extend(sorted(raw.glob('text/*/frames_synced.csv')))
    paths.append(ROOT / 'profile36.py')
    if args.profile == 'record':
        paths.extend(fresh / name for name in ('clock.npy', 'input.json', 'profiles.json', 'ready.json'))
        paths.extend(raw / 'Parameter' / name for name in ('smpl_body_shape.json', 'reconstruction_parameters.json'))
    elif (raw / 'Parameter/smpl_body_shape.json').exists():
        raise ValueError('Use --profile record with record-specific body parameters')
    if (raw / 'calibration_imu.csv').exists():
        paths.append(raw / 'calibration_imu.csv')
    if (raw / 'calibration_frames.csv').exists():
        paths.append(raw / 'calibration_frames.csv')
    paths.extend([Path(__file__), ROOT / 'worker.py', ROOT / 'height.py', Path(batch31.__file__),
                  batch31.ROOT / 'audit.py', batch31.V29 / 'diagnose.py'])
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(', '.join(missing))
    return batch31.fingerprint(paths, args.profile, hand)


def execute(stage, folder, fresh, stamp, args):
    name = ARTIFACTS[stage]
    target = folder / stage
    if target.exists():
        stats = json.loads((target / 'status.json').read_text())
        if stats['stamp'] != stamp or stats['files'] != {name: digest(target / name)}:
            raise ValueError(f'Invalid {stage} checkpoint; use a new run')
        return dict(stats, resumed=True)
    with tempfile.TemporaryDirectory(dir=folder, prefix=stage + '.') as temp:
        work = Path(temp)
        log = folder / (work.name + '.log')
        command = ['bash', str(batch31.V29 / 'worker.sh'), folder.name, args.profile, str(ROOT / 'worker.py'),
                   stage, temp, str(fresh), str(args.raw)]
        started = time.monotonic()
        try:
            code = launch(command, dict(os.environ, CUDA_VISIBLE_DEVICES=args.device), log, args.timeout)
        except subprocess.TimeoutExpired as error:
            raise TimeoutError('TIMEOUT: ' + log.name) from error
        if code:
            raise RuntimeError(f'Exit {code}: {log.name}')
        stats = json.loads((work / 'status.json').read_text())
        stats.update(stamp=stamp, files={name: digest(work / name)}, seconds=time.monotonic()-started)
        write(work / 'status.json', stats)
        work.rename(target)
    return stats


def run_one(session, args, result):
    if not re.fullmatch(r'session_\d{8}_\d{6}', session):
        raise ValueError('Expected full session name')
    fresh = source_for(session, args)
    stamp = dependencies(session, fresh, args)
    folder = args.run / session
    folder.mkdir(exist_ok=True)
    with (folder / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stage in ARTIFACTS:
            result['stage'] = stage
            if stage == 'height':
                depth = fresh / 'processed' / session / 'release'
                paths = sorted(depth.glob('depth_full_float32.h5*')) + [batch31.V29 / 'height_probe.py']
                stamp += batch31.fingerprint(paths, args.profile, depth)
            stats = execute(stage, folder, fresh, stamp, args)
            result['steps'][stage] = stats
            stamp = hashlib.sha256((stamp + digest(folder / stage / 'status.json')).encode()).hexdigest()
            print(session, stage, stats['status'], 'resumed' if stats.get('resumed') else '', flush=True)
        result['status'] = result['steps']['final']['status']
        if result['status'] == 'SUCCESS' and result['steps']['height']['status'] == 'DEGRADED':
            result['status'] = 'DEGRADED'


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('sessions', nargs='+')
    parser.add_argument('--raw', type=Path, default=RAW)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument('--fresh', type=Path, default=batch31.FRESH)
    sources.add_argument('--upstream', type=Path)
    parser.add_argument('--allow-lip', action='store_true')
    parser.add_argument('--profile', required=True)
    parser.add_argument('--device', default='0')
    parser.add_argument('--timeout', type=int, default=1800)
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error('Expected positive timeout')
    for field in ('run', 'raw', 'fresh', 'upstream'):
        if getattr(args, field):
            setattr(args, field, getattr(args, field).resolve())
    args.run.mkdir(parents=True, exist_ok=True)
    manifest = args.run / f'batch_{time.time_ns()}.jsonl'
    failed = False
    with manifest.open('x') as stream, manifest.with_suffix('.review.jsonl').open('x') as queue:
        for session in dict.fromkeys(args.sessions):
            result = dict(session=session, stage='preflight', steps={})
            try:
                run_one(session, args, result)
                audit = json.loads((args.run / session / 'audit/events.json').read_text())
                for event in audit['events']:
                    queue.write(json.dumps(dict(session=session, final_sha256=audit['final_sha256'], **event)) + '\n')
                queue.flush()
            except Exception as error:
                result.update(status='FAILED', reason=str(error))
                print(session, result['stage'], 'FAILED', str(error)[:190], flush=True)
                failed = True
            stream.write(json.dumps(result, allow_nan=False) + '\n')
            stream.flush()
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
