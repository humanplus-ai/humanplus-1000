import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'v32_quality'))
import upstream


def overlay(target, parents, session):
    files = {}
    for stage, work, marker in parents:
        for name, checksum in marker['files'].items():
            if stage == 'depth' and not name.startswith(f'processed/{session}/release/'):
                continue
            if stage == 'hands' and not name.startswith(f'vidi/{session}/'):
                continue
            if name in files:
                if files[name] != checksum:
                    raise ValueError(f'Conflicting inputs: {name}')
                continue
            path = target / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.symlink_to(os.path.relpath(work / name, path.parent))
            files[name] = checksum
    return files


def pipeline(folder, args, result):
    args = argparse.Namespace(**vars(args))
    args.cancelled = threading.Event()
    failure_lock = threading.Lock()
    session = folder.name
    identity, env = upstream.preflight(args.raw / session, args)
    env['S'] = session
    identity += upstream.digest(Path(__file__)) + args.runtime_id
    start = time.monotonic()

    def run(stage, *parents):
        before = time.monotonic()
        try:
            if args.cancelled.is_set():
                raise RuntimeError('Concurrent stage failed')
            print(session, stage, 'start', flush=True)
            stamps = [upstream.digest(folder / (parent + '.json')) for parent, _, _ in parents]
            stamp = hashlib.sha256(json.dumps([identity, stage, stamps]).encode()).hexdigest()
            with tempfile.TemporaryDirectory(dir=folder, prefix='inputs.') as temp:
                view = Path(temp)
                if parents and not (folder / (stage + '.json')).exists():
                    overlay(view, parents, session)
                work, _, stats = upstream.advance(stage, folder, view, stamp, env, args)
            marker = json.loads((folder / (stage + '.json')).read_text())
        except Exception as error:
            with failure_lock:
                if not args.cancelled.is_set():
                    result['reason'] = f'{stage}: {error}'
                    args.cancelled.set()
            raise RuntimeError(result['reason']) from error
        stats.update(start_s=before-start, wall_s=time.monotonic()-before)
        result['steps'][stage] = stats
        print(session, stage, stats['method'], round(stats['wall_s'], 2), flush=True)
        return stage, work, marker

    imu = run('imu')
    with ThreadPoolExecutor(max_workers=3) as pool:
        lip = pool.submit(run, 'lip', imu)
        stereo = run('stereo', imu)
        initial = (stereo, lip.result())
        vi = pool.submit(run, 'vi', *initial)
        mount = pool.submit(run, 'mount', *initial)

        def vision():
            hands = run('hands', stereo)
            depth = run('depth', *initial)
            return hands, depth

        visual = pool.submit(vision)
        aligned = run('align', vi.result(), mount.result())
        hands, depth = visual.result()
        fused = run('fusion', aligned, hands)

    if upstream.preflight(args.raw / session, args)[0] + upstream.digest(Path(__file__)) + args.runtime_id != identity:
        raise ValueError('Input or program changed during run')
    ready = folder / 'ready'
    stamp = [upstream.digest(folder / (key + '.json')) for key in ('fusion', 'depth')]
    if ready.exists():
        if json.loads((ready / 'manifest.json').read_text())['parents'] != stamp:
            raise ValueError('Different publication dependencies')
    else:
        temp = Path(tempfile.mkdtemp(dir=folder, prefix='publish.'))
        files = overlay(temp, [fused, depth], session)
        upstream.write(temp / 'manifest.json', dict(parents=stamp, files=files))
        temp.rename(ready)
    result.update(status='READY', source=str(ready), wall_s=time.monotonic()-start)


def run_one(session, args):
    if not re.fullmatch(r'session_\d{8}_\d{6}', session):
        raise ValueError('Invalid session name')
    folder = args.run / session
    folder.mkdir(exist_ok=True)
    result = dict(session=session, status='FAILED', steps={})
    with (folder / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            pipeline(folder, args, result)
        except Exception as error:
            result['reason'] = str(error)
            raise
        finally:
            upstream.write(folder / f'run_{time.time_ns()}.json', result)
    return result


def options(parser):
    parser.add_argument('run', type=Path)
    parser.add_argument('sessions', nargs='+')
    parser.add_argument('--device', default='0')
    parser.add_argument('--profile', required=True, choices=['male_171', 'record'])
    parser.add_argument('--raw', type=Path, default=upstream.RAW)
    parser.add_argument('--v24', type=Path, default=upstream.V24)
    parser.add_argument('--runtime-id', required=True)
    parser.add_argument('--timeout', type=int, default=3600)
    args = parser.parse_args()
    if args.profile == 'record' and not getattr(args, 'fresh', None):
        parser.error('Use the NAS adapter first, then --fresh with --profile record')
    args.run, args.raw, args.v24 = args.run.resolve(), args.raw.resolve(), args.v24.resolve()
    if args.timeout < 1 or not args.runtime_id.strip() or not args.raw.is_dir():
        parser.error('Check timeout, runtime ID and RAW root')
    args.run.mkdir(parents=True, exist_ok=True)
    return args


if __name__ == '__main__':
    os.umask(0o077)
    args = options(argparse.ArgumentParser())
    failed = False
    for session in dict.fromkeys(args.sessions):
        try:
            run_one(session, args)
        except Exception as error:
            failed = True
            print(session, 'FAILED', error, flush=True)
    raise SystemExit(int(failed))
