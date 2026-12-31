import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


ROOT = Path(__file__).resolve().parent
RAW = ROOT.parent / 'support/raw5/raw'
KEYS = ('160259', '171642', '165405', '141331', '115027')
LIMIT = threading.Semaphore(3)
GPU = threading.Lock()


def stage(folder, key, name, device=''):
    session, = RAW.glob('session_*_' + key)
    spec = json.loads((session / 'Parameter/reconstruction_parameters.json').read_text())
    board = json.loads((session / 'Parameter/calibration_board.json').read_text())['board']
    setting = 'small' if board['square_size_m'] < .06 else 'big'
    env = dict(os.environ, BATCH=folder.name, S=session.name, DEVICE=spec['device_label'].lower(), BOARD=setting,
               STEP=name, CUDA_VISIBLE_DEVICES=device)
    log = folder / 'logs' / f'{key}_{name}'
    started = time.time()
    print(key, name, 'start', started, flush=True)
    with log.with_suffix('.log').open('x') as stream:
        result = subprocess.run(['bash', str(ROOT / 'step.sh')], env=env, stdout=stream, stderr=subprocess.STDOUT)
    ended = time.time()
    record = dict(session=session.name, device=env['DEVICE'], board=setting, step=name, start=started, end=ended,
                  seconds=ended-started, gpu=device, code=result.returncode)
    log.with_suffix('.json').write_text(json.dumps(record, indent=2))
    print(key, name, 'exit', result.returncode, ended-started, flush=True)
    result.check_returncode()


def motion(folder, key):
    stage(folder, key, 'imu')
    with GPU:
        stage(folder, key, 'lip', '2')


def geometry(folder, key):
    with LIMIT:
        stage(folder, key, 'stereo')
    stage(folder, key, 'vi')


if __name__ == '__main__':
    folder = ROOT / sys.argv[1]
    assert folder.parent == ROOT and folder.name.isidentifier()
    folder.mkdir(mode=0o700)
    (folder / 'logs').mkdir()
    (folder / 'start.json').write_text(json.dumps(dict(start=time.time(), keys=KEYS)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        jobs = [pool.submit(task, folder, key) for key in KEYS for task in (geometry, motion)]
        for job in concurrent.futures.as_completed(jobs):
            if job.exception():
                print(job.exception(), flush=True)
    sys.exit(int(any(job.exception() for job in jobs)))
