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


def reserve_depth(stack, folder, lane, target, need, margin, available=None):
    device = target.stat().st_dev
    with (folder / f'depth-space-{device}.gate').open('a') as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        reserved = 0
        for path in folder.glob(f'depth-{device}-*.reserve'):
            with path.open('r') as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    reserved += int(path.stem.split('-')[2])
                else:
                    path.unlink()
        free = shutil.disk_usage(target).free
        if available is not None:
            free = min(free, available)
        if free < margin + reserved + need:
            return None
        return lock(stack, folder / f'depth-{device}-{need}-{lane}-{os.getpid()}.reserve')


def launch(stack, handles, folder, lane, uuid, owner, stage, command, started):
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
            reservation = reserve_depth(stack, folder, lane, scratch, limit, 26 << 30, available)
        else:
            reservation = reserve_depth(stack, folder, lane, fresh, need, 800_000_000_000)
        if reservation is None:
            return
        handles.append(reservation)
    print('GPU', lane, stage, 'wait_s', round(time.monotonic() - started, 1), 'depth_peer', owner, flush=True)
    for handle in handles:
        os.set_inheritable(handle.fileno(), True)
    os.execvpe(command[0], command, dict(os.environ, CUDA_VISIBLE_DEVICES=uuid))
