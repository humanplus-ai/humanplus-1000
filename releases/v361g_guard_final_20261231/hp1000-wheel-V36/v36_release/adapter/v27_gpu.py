from contextlib import ExitStack
import fcntl
import json
import os
import resource
from pathlib import Path
import shutil
import subprocess
import sys
import time


def lock(stack, path):
    handle = stack.enter_context(path.open('a'))
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def launch(folder, lane, stage, command, started):
    with ExitStack() as stack:
        try:
            handles = [lock(stack, folder / f'v2-lane-{lane}.lock'),
                       lock(stack, folder / f'gpu3090-{lane}.lock')]
            if stage == 'depth':
                handles.append(lock(stack, folder / 'v27-depth-writer.lock'))
        except BlockingIOError:
            return
        info = subprocess.check_output(['nvidia-smi', '-i', str(lane), '--query-gpu=uuid,memory.used',
                                        '--format=csv,noheader,nounits'], text=True, timeout=15)
        uuid, used = info.strip().split(', ')
        if int(used) >= 512:
            return
        if stage == 'depth':
            fresh = Path(os.environ['V27_FRESH'])
            meta = json.loads((fresh / 'input.json').read_text())
            frames = meta['frames'] - meta['prefix']
            need = frames * 2400000
            scratch = fresh / 'processed' / os.environ['S'] / 'release'
            if scratch.is_symlink():
                scratch = scratch.resolve(strict=True)
                limit = 68 << 30
                memory = Path('/sys/fs/cgroup/memory')
                stats = dict(line.split() for line in (memory / 'memory.stat').read_text().splitlines())
                available = int((memory / 'memory.limit_in_bytes').read_text()) - int(stats['total_rss']) - int(stats['total_shmem'])
                if (scratch.parent != Path('/dev/shm') or not 0 < frames <= 58000
                        or shutil.disk_usage(fresh).free < (145 << 30)
                        or min(shutil.disk_usage(scratch).free, available) < limit + (26 << 30)):
                    raise RuntimeError('Insufficient independent RAM scratch or workspace reserve')
                resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
            elif shutil.disk_usage(fresh).free < need + (145 << 30):
                raise RuntimeError('Insufficient scratch space for depth and 145 GiB reserve')
        print('GPU', lane, stage, 'wait_s', round(time.monotonic() - started, 1), flush=True)
        for handle in handles:
            os.set_inheritable(handle.fileno(), True)
        os.execvpe(command[0], command, dict(os.environ, CUDA_VISIBLE_DEVICES=uuid))


def run(folder, stage, command):
    started = time.monotonic()
    lanes = (0, 1, 3)
    print('WAIT GPU', stage, lanes, flush=True)
    while time.monotonic() - started < 21600:
        for lane in lanes:
            launch(folder, lane, stage, command, started)
        time.sleep(5)
    raise TimeoutError('No free permitted GPU within the queue limit')


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
