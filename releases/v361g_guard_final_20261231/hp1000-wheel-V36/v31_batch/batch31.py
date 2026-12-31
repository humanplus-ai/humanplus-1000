import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time


ROOT = Path(__file__).resolve().parent
V29 = ROOT.parent / 'v29_gait'
BUNDLE = V29 / 'v27_source_20261229'
FRESH = BUNDLE / 'v24_raw5/fresh'
ARTIFACTS = {'prepare': 'base.npz', 'final': 'smplh.npz', 'audit': 'events.json'}


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def inputs(session, hand_dir):
    source = FRESH / 'processed' / session
    raw = BUNDLE / 'support/raw5/raw' / session
    paths = [source / name for name in ('imu_metadata.json', 'rot.pt', 'timestamps_utc_ns.pt',
             'timestamps_utc_ns_lip.pt', 'fused_pre_ik.pt', 'pose_base_lip.pt', 'head_imu_metadata.json',
             'stereo_calibration.json', 'orbslam3/slam_trajectory.pt', 'orbslam3/slam_world_alignment.pt',
             'orbslam3/slam_metadata.json', 'orbslam3/slam_world_alignment.json')]
    paths.extend([raw / 'imu_samples.jsonl', raw / 'imu.csv', raw / 'frames.csv', BUNDLE / 'support/model.zip',
                  BUNDLE / 'v23_blue5_hiphi/regions.so', BUNDLE / 'v27_motion/env.sh',
                  BUNDLE / 'support/raw5/smpl_opt_v3/engine/data/data_process/smpl_beta_profiles.json'])
    paths.extend(sorted(BUNDLE.glob('**/*.py')))
    paths.extend([V29 / name for name in ('worker.sh', 'sensors.py', 'rebuild.py', 'contact.py')])
    paths.append(ROOT / 'process.py')
    paths.extend(path for path in (hand_dir / 'input.json', hand_dir / 'mano.npz') if path.is_file())
    return paths


def fingerprint(paths, profile, hand_dir):
    identity = []
    for path in paths:
        stat = path.stat()
        identity.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
    return hashlib.sha256(json.dumps([identity, profile, str(hand_dir)]).encode()).hexdigest()


def execute(stage, folder, args, hand_dir, stamp):
    target = folder / stage
    name = ARTIFACTS[stage]
    if target.exists():
        stats = json.loads((target / 'status.json').read_text())
        if stats['stamp'] != stamp or stats['profile'] != args.profile:
            return dict(status='REJECTED', reason='Changed dependencies; use a new run')
        if stats['files'] != {name: digest(target / name)}:
            raise ValueError(f'Damaged checkpoint: {target / name}')
        return dict(stats, resumed=True)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=folder, prefix=stage + '.') as temp:
        work = Path(temp)
        log = folder / (work.name + '.log')
        step = 'audit.py' if stage == 'audit' else 'process.py'
        command = ['bash', 'worker.sh', folder.name, args.profile, str(ROOT / step), stage, temp, str(hand_dir)]
        try:
            with log.open('x') as stream:
                task = subprocess.run(command, cwd=V29, env=dict(os.environ, CUDA_VISIBLE_DEVICES=args.device),
                                      stdout=stream, stderr=subprocess.STDOUT, timeout=args.timeout)
        except subprocess.TimeoutExpired:
            return dict(status='FAILED', reason='TIMEOUT', log=log.name)
        if task.returncode:
            return dict(status='FAILED', code=task.returncode, log=log.name)
        stats = json.loads((work / 'status.json').read_text())
        stats.update(stamp=stamp, profile=args.profile, seconds=time.monotonic() - started, files={name: digest(work / name)})
        (work / 'status.json').write_text(json.dumps(stats, indent=2, allow_nan=False))
        work.rename(target)
        return stats


def run_one(session, args):
    if not re.fullmatch(r'session_\d{8}_\d{6}', session):
        return dict(status='REJECTED', reason='Expected full session name')
    folder = args.run.resolve() / session
    hand_dir = args.hand_root.resolve() / session
    paths = inputs(session, hand_dir)
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        return dict(status='REJECTED', missing=missing)
    folder.mkdir(parents=True, exist_ok=True)
    stages = {}
    stamp = fingerprint(paths, args.profile, hand_dir)
    for stage, name in ARTIFACTS.items():
        if stage == 'audit':
            stamp += digest(ROOT / 'audit.py')
        try:
            stats = execute(stage, folder, args, hand_dir, stamp)
        except Exception as error:
            stats = dict(status='FAILED', reason=str(error))
        stages[stage] = stats
        if stats['status'] in ('FAILED', 'REJECTED'):
            return dict(status=stats['status'], stopped_at=stage, stages=stages)
        stamp = hashlib.sha256((stamp + stats['files'][name]).encode()).hexdigest()
        if stage == args.until:
            break
    return dict(status=stages.get('final', stages['prepare'])['status'], stages=stages)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('sessions', nargs='+')
    parser.add_argument('--profile', required=True)
    parser.add_argument('--device', default='0')
    parser.add_argument('--until', choices=ARTIFACTS, default='audit')
    parser.add_argument('--timeout', type=int, default=1800)
    parser.add_argument('--hand-root', type=Path, default=FRESH / 'vidi')
    args = parser.parse_args()
    if not args.hand_root.is_dir() or args.timeout <= 0:
        parser.error('Expected existing hand root and positive timeout')
    args.run.mkdir(exist_ok=True, parents=True)
    manifest = args.run / f'batch_{time.time_ns()}.jsonl'
    failed = False
    queue = manifest.with_suffix('.review.jsonl')
    with manifest.open('x') as stream, queue.open('x') as review:
        for session in dict.fromkeys(args.sessions):
            try:
                result = run_one(session, args)
                if 'audit' in result.get('stages', {}) and not result.get('stopped_at'):
                    report = json.loads((args.run / session / 'audit/events.json').read_text())
                    for event in report['events']:
                        row = dict(session=session, final_sha256=report['final_sha256'], **event)
                        review.write(json.dumps(row, allow_nan=False) + '\n')
                    review.flush()
            except Exception as error:
                result = dict(status='FAILED', reason=str(error))
            record = json.dumps(dict(session=session, **result), allow_nan=False)
            stream.write(record + '\n')
            stream.flush()
            print(session, result['status'], result.get('stopped_at', ''), flush=True)
            failed |= result['status'] in ('FAILED', 'REJECTED')
    print(manifest, queue)
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
