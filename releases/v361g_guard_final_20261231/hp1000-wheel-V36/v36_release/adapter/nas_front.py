import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile

from stage import PILOT, bind, read
from model36 import ASSETS, MALE_SHA, verify_female


def run(number, folder, model, adapters):
    jobs = [job for job in read(PILOT / 'cohort.json')['all'] if job['number'] == number]
    job, = jobs
    raw, _, _, setup, shape = bind(job, None, True)
    if job.get('review') == 'unsupported_board':
        job['resolved_review'] = job.pop('review')
    if not setup or shape['model_asset'] != ASSETS[job['gender']]:
        raise ValueError('Need confirmed board placement and matching SMPL model')
    if job['gender'] == 'female':
        job['smplh_sha256'] = verify_female()
    else:
        with zipfile.ZipFile(model) as archive:
            if hashlib.sha256(archive.read('male/model.npz')).hexdigest() != MALE_SHA:
                raise ValueError('Unexpected male SMPL-H model')
        job['smplh_sha256'] = MALE_SHA
    locks = Path(os.environ['B']) / 'locks'
    with (locks / (job['record'] + '.lock')).open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder.mkdir(parents=True, exist_ok=False)
        if shutil.disk_usage(folder).free < (160 << 30):
            raise OSError('Insufficient workspace reserve')
        (folder / 'raw').mkdir()
        (folder / 'raw' / raw.name).symlink_to(raw)
        (folder / 'ego_scene_16').symlink_to((adapters / 'scene36').resolve(strict=True))
        if job['gender'] == 'male':
            (folder / '20261222_114124_SMPLH_Male_本地含模型.zip').symlink_to(model)
        (folder / 'processed' / raw.name / 'orbslam3').mkdir(parents=True)
        (folder / 'job.json').write_text(json.dumps(job))
        env = dict(os.environ, V27_FRESH=str(folder), V27_CAPTURE=str(raw), ROOT=str(folder),
                   SMPL_ORB_OFFLINE_ORDER='0', S=raw.name)
        started = time.monotonic()
        python = [sys.executable, '-Bu']
        failed = threading.Event()

        failure_lock = threading.Lock()

        def stage(name):
            try:
                execute(name)
            except BaseException as error:
                with failure_lock:
                    if not failed.is_set():
                        failed.set()
                        detail = dict(stage=name, error=type(error).__name__, log=name + '.log')
                        (folder / 'failed.json').write_text(json.dumps(detail))
                raise

        def execute(name):
            if failed.is_set():
                raise RuntimeError('Previous stage failed; see failed.json')
            if name in ('precheck', 'source', 'calibration', 'track', 'validate', 'fusion'):
                command = python + [str(adapters / 'v27_nas_front.py'), name]
            else:
                command = python + [str(Path(env['CODE']) / 'stage.py'), str(folder), name]
            if name in ('initial', 'vidi', 'depth', 'fusion'):
                command = python + [str(adapters / 'v27_gpu.py'), str(locks), name] + command
            before = time.monotonic()
            print(number, name, 'start', flush=True)
            with (folder / (name + '.log')).open('x') as stream:
                with subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env,
                                      start_new_session=True) as process:
                    try:
                        while process.poll() is None:
                            if failed.wait(.5):
                                raise RuntimeError('Sibling stage failed: cancelling ' + name)
                            if time.monotonic() - before > 28800:
                                raise subprocess.TimeoutExpired(command, 28800)
                        code = process.returncode
                    except BaseException:
                        if process.poll() is None:
                            try:
                                os.killpg(process.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                        raise
                    if code:
                        raise subprocess.CalledProcessError(code, command)
            stats = dict(stage=name, start=before-started, seconds=time.monotonic()-before)
            (folder / (name + '.done.json')).write_text(json.dumps(stats))
            print(number, name, round(stats['seconds'], 2), flush=True)

        def vision():
            stage('vidi')
            stage('validate')
            if not parallel_depth:
                stage('depth')

        parallel_depth = env.get('HP_PARALLEL_DEPTH') == '1' and ',' in env.get('HP_GPU_ALLOW', '')
        stage('prepare')
        stage('precheck')
        with ThreadPoolExecutor(max_workers=3) as pool:
            verified = pool.submit(stage, 'source')
            stage('imu')
            initial = pool.submit(stage, 'initial')
            stage('calibration')
            verified.result()
            tracking = pool.submit(stage, 'track')
            initial.result()
            visual = pool.submit(vision)
            depth = pool.submit(stage, 'depth') if parallel_depth else None
            tracking.result()
            stage('align')
            visual.result()
            if depth is not None:
                depth.result()
            stage('fusion')
        binding = read(folder / 'board_binding.json')
        stats = dict(number=number, session=raw.name, wall_s=time.monotonic()-started, setup=setup,
                     board_binding=binding)
        pending = folder / 'ready.pending'
        pending.write_text(json.dumps(stats))
        pending.rename(folder / 'ready.json')
        print(stats, flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('number', type=int)
    parser.add_argument('folder', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('adapters', type=Path, nargs='?', default=Path(__file__).parent)
    args = parser.parse_args()
    run(args.number, args.folder.resolve(), args.model.resolve(strict=True), args.adapters.resolve(strict=True))
