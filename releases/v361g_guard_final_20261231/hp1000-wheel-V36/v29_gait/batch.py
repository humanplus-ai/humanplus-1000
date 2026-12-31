import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / 'v27_source_20261229'


def run_one(session, profile, run, stage, device):
    if not re.fullmatch(r'session_\d{8}_\d{6}', session):
        raise ValueError('Expected full session name')
    output = run / session
    output.mkdir(parents=True, exist_ok=True)
    target = output / stage
    source = BUNDLE / 'v24_raw5/fresh/processed' / session
    raw = BUNDLE / 'support/raw5/raw' / session
    hand = BUNDLE / 'v24_raw5/fresh/vidi' / session
    paths = [source / name for name in ('imu_metadata.json', 'rot.pt', 'timestamps_utc_ns.pt',
             'timestamps_utc_ns_lip.pt', 'fused_pre_ik.pt', 'pose_base_lip.pt', 'head_imu_metadata.json',
             'stereo_calibration.json', 'orbslam3/slam_trajectory.pt', 'orbslam3/slam_world_alignment.pt',
             'orbslam3/slam_metadata.json', 'orbslam3/slam_world_alignment.json')]
    paths.extend([raw / 'imu_samples.jsonl', raw / 'imu.csv', raw / 'frames.csv', hand / 'mano.npz',
                  hand / 'input.json', BUNDLE / 'support/model.zip', BUNDLE / 'v23_blue5_hiphi/regions.so',
                  BUNDLE / 'support/raw5/smpl_opt_v3/engine/data/data_process/smpl_beta_profiles.json'])
    paths.extend(sorted(BUNDLE.glob('**/*.py')))
    paths.extend([ROOT / 'worker.sh', ROOT / 'sensors.py', ROOT / 'rebuild.py'])
    if stage != 'prepare':
        paths.extend([output / 'prepare/base.npz', ROOT / 'contact.py'])
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        return dict(status='REJECTED', missing=missing)
    if stage != 'prepare':
        checkpoint = output / 'prepare/status.json'
        if not checkpoint.is_file():
            return dict(status='REJECTED', reason='Missing support manifest')
        parent = run_one(session, profile, run, 'prepare', device)
        if not parent.get('resumed'):
            return dict(status='REJECTED', reason='Incompatible support checkpoint')
    identity = [(str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns) for path in paths]
    stamp = hashlib.sha256(json.dumps([identity, profile, stage]).encode()).hexdigest()
    if target.exists():
        stats = json.loads((target / 'status.json').read_text())
        if stats['stamp'] != stamp:
            return dict(status='REJECTED', reason='Inputs/code changed; choose a new run')
        expected = 'base.npz' if stage == 'prepare' else 'smplh.npz'
        if set(stats['files']) != {expected}:
            raise ValueError('Invalid checkpoint manifest')
        for name, digest in stats['files'].items():
            if hashlib.sha256((target / name).read_bytes()).hexdigest() != digest:
                raise ValueError('Damaged checkpoint: ' + name)
        return dict(stats, resumed=True)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=output, prefix=stage + '.') as temp:
        work = Path(temp)
        with (output / (work.name + '.log')).open('x') as log:
            task = subprocess.run(['bash', 'worker.sh', session, profile, 'rebuild.py', stage, temp], cwd=ROOT,
                                  env=dict(os.environ, CUDA_VISIBLE_DEVICES=device), stdout=log,
                                  stderr=subprocess.STDOUT, timeout=1800)
        if task.returncode:
            return dict(status='FAILED', code=task.returncode, log=work.name + '.log')
        stats = json.loads((work / 'status.json').read_text())
        stats.update(stamp=stamp, profile=profile, seconds=time.monotonic() - started,
                     files={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in work.glob('*.npz')})
        (work / 'status.json').write_text(json.dumps(stats, indent=2, allow_nan=False))
        work.rename(target)
        return stats


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('stage', choices=['prepare', 'contact', 'final'])
    parser.add_argument('sessions', nargs='+')
    parser.add_argument('--profile', required=True)
    parser.add_argument('--device', default='0')
    args = parser.parse_args()
    failed = False
    args.run.mkdir(exist_ok=True, parents=True)
    manifest = args.run / f'batch_{args.stage}_{time.time_ns()}.jsonl'
    for session in args.sessions:
        try:
            status = run_one(session, args.profile, args.run.resolve(), args.stage, args.device)
        except Exception as error:
            status = dict(status='FAILED', error=str(error))
        record = json.dumps(dict(session=session, stage=args.stage, **status), allow_nan=False)
        with manifest.open('a') as stream:
            stream.write(record + '\n')
        print(record, flush=True)
        failed |= status['status'] in ('FAILED', 'REJECTED')
    sys.exit(int(failed))


if __name__ == '__main__':
    main()
