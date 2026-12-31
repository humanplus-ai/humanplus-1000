from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from gpu_base import launch, lock


def reserved(directory):
    cards = set()
    for path in directory.glob('*.json'):
        try:
            lease = json.loads(path.read_text())
        except FileNotFoundError:
            continue
        if (lease.get('cuda') is False and lease.get('policy') == 'live-memory-cpu-v1'
                and not lease.get('reserved_mib')):
            continue
        if lease.get('gpu') is not None:
            cards.add(int(lease['gpu']))
        elif lease.get('cuda') or 'slam' in lease.get('stage', ''):
            raise ValueError('GPU lease without card number')
    return cards


def query(fields):
    text = subprocess.check_output(['nvidia-smi', '--query-' + fields, '--format=csv,noheader,nounits'],
                                   text=True, timeout=10)
    return [line.split(', ') for line in text.splitlines() if line.strip()]


def owner_stage(folder, lane, pid):
    process = Path('/proc') / str(int(pid))
    try:
        args = (process / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        if len(args) < 3 or not args[-3].endswith(b'/code/stage.py'):
            return None
        stage = args[-1].decode()
        target = (folder / f'v2-lane-{lane}.lock').resolve(strict=True)
        for descriptor in (process / 'fd').iterdir():
            if descriptor.readlink() == target:
                info = (process / 'fdinfo' / descriptor.name).read_text()
                if f'WRITE {pid} ' in info and 'FLOCK' in info:
                    return stage
    except OSError:
        pass
    return None


def held(path, mode=fcntl.LOCK_SH):
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def candidates(folder, lanes, leases, stage=None):
    busy = reserved(leases)
    cards = query('gpu=index,uuid,memory.used,memory.free,utilization.gpu')
    apps = {}
    for uuid, pid in query('compute-apps=gpu_uuid,pid'):
        apps.setdefault(uuid, []).append(pid)
    options = []
    for index, uuid, used, free, load in cards:
        lane = int(index)
        if lane not in lanes or lane in busy or held(folder / f'v2-peer-{lane}.lock'):
            continue
        owners = apps.get(uuid, [])
        if not owners and int(used) < 512 and not held(folder / f'v2-lane-{lane}.lock'):
            options.append((lane, uuid, None, 0, None))
        elif (len(owners) == 1 and int(used) <= 4096 and int(free) >= 40960
              and not (folder / 'pause-pairing').exists()):
            paired_stage = owner_stage(folder, lane, owners[0])
            if paired_stage == 'depth' and stage != 'depth':
                options.append((lane, uuid, owners[0], int(load), paired_stage))
    return options


def ordered(options, history, lanes):
    choices = []
    for lane, uuid, owner, load, owner_stage_value in options:
        if owner is None:
            choices.append((0, lanes.index(lane), lane, uuid, owner, owner_stage_value))
        else:
            key = (lane, owner)
            samples = history.get(key, [])[-2:] + [load]
            history[key] = samples
            if len(samples) == 3 and sum(samples) <= 3 * 60:
                choices.append((1, sum(samples), lane, uuid, owner, owner_stage_value))
    active = {(lane, owner) for lane, uuid, owner, load, owner_stage_value in options}
    for key in set(history) - active:
        del history[key]
    return sorted(choices)


def attempt(folder, leases, lane, uuid, owner, owner_stage_value, stage, command, started):
    with ExitStack() as stack:
        try:
            lock(stack, folder / f'v2-admit-{lane}.lock')
            peer = folder / f'v2-peer-{lane}.lock'
            if owner is None:
                if held(peer):
                    return
                handles = [lock(stack, folder / f'v2-lane-{lane}.lock'),
                           lock(stack, folder / f'gpu3090-{lane}.lock')]
            else:
                handles = [lock(stack, peer)]
            if stage == 'depth':
                handles.append(lock(stack, Path(os.environ['V27_FRESH']) / '.depth.lock'))
        except BlockingIOError:
            return
        owners = [pid for card, pid in query('compute-apps=gpu_uuid,pid') if card == uuid]
        memory = {card: (int(used), int(free)) for card, used, free in query('gpu=uuid,memory.used,memory.free')}
        used, free = memory[uuid]
        if owner is None:
            if owners or used >= 512:
                return
        elif (owners != [owner] or used > 4096 or free < 40960 or (folder / 'pause-pairing').exists()
              or owner_stage(folder, lane, owner) != 'depth'
              or stage == 'depth'):
            return
        if lane not in reserved(leases):
            launch(stack, handles, folder, lane, uuid, owner, stage, command, started)


def run(folder, stage, command):
    lanes = [int(value) for value in os.environ['HP_GPU_ALLOW'].split(',')]
    leases = Path(os.environ['HP_LEASES'])
    started = time.monotonic()
    history = {}
    priority = folder / 'v2-finish.lock'
    finish = stage in ('fusion', 'body')
    short = finish or stage == 'initial'
    with priority.open('a') as ticket:
        if finish:
            fcntl.flock(ticket, fcntl.LOCK_SH)
        while time.monotonic() - started < 21600:
            elapsed = time.monotonic() - started
            if finish and elapsed >= 120:
                fcntl.flock(ticket, fcntl.LOCK_UN)
            try:
                options = candidates(folder, lanes, leases, stage)
                for kind, score, lane, uuid, owner, owner_stage_value in ordered(options, history, lanes):
                    if not finish and elapsed < 300 and held(priority, fcntl.LOCK_EX):
                        break
                    if not short and elapsed < 6 and owner is None:
                        continue
                    attempt(folder, leases, lane, uuid, owner, owner_stage_value, stage, command, started)
            except (subprocess.SubprocessError, ValueError, OSError) as error:
                history.clear()
                print('GPU probe deferred:', error, file=sys.stderr, flush=True)
            time.sleep(2 if short else 4)
    raise TimeoutError('No permitted GPU became available')


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
