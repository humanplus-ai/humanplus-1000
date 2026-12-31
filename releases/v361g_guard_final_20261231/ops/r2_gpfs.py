import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import inspect
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from urllib.parse import urlsplit
import zipfile


ROOT = Path(__file__).resolve().parent
CHUNK = 4 << 20
FRAME = 4 << 20
RELEASE = 'd01fedc8f95f608959ee6f855feb5419451a36954c6830927cfce254e5f0bc03'
RELAYS = {'38': ('zju38', 'f264ebfc429a'), '41': ('zju41_8', 'fda01fb0ab94')}


def assignment(record):
    prefix = '20261227_230455_'
    archive, = (ROOT.parent / 'half').glob(prefix + '*private.zip')
    with zipfile.ZipFile(archive) as source:
        script = source.read(prefix + 'download.py')
        manifest = source.read(prefix + 'R2.private.json')
    if (hashlib.sha256(script).hexdigest() != 'ef3aaf5da49ffe313d24b97c5c77340055d595c42f00afd6d2efcbbad1fb73c5'
            or hashlib.sha256(manifest).hexdigest() != 'abb856b9b6f3f50a43b8ffc691c40126a68c8a2d6f0ad284f45942fbc4334527'):
        raise SystemExit('Unrecognized download package')
    jobs = json.loads((ROOT / 'src/pilot/cohort.json').read_bytes())['all']
    job = next((job for job in jobs if job['record'] == record and 'review' not in job), None)
    if not job or not re.fullmatch(r'LSEQ_[0-9a-f]{12}', record):
        raise SystemExit('Unassigned record or REVIEW')
    row, = [row for row in json.loads(manifest)['records'] if row['id'] == record]
    files = row.pop('files')
    if (row['row']['nas_relative'] != job['relative'] or row['row']['session'] != Path(job['relative']).name
            or [item['name'] for item in files] != ['stereo.mkv', 'raw-support.tar']
            or [item['sha256'] for item in files] != [job['video_sha256'], job['support_sha256']]):
        raise SystemExit('Assignment mismatch')
    row['files'] = [{key: item[key] for key in ('name', 'bytes', 'sha256')} for item in files]
    namespace = {'__name__': 'assigned_downloader', '__file__': prefix + 'download.py'}
    exec(compile(script, namespace['__file__'], 'exec'), namespace)
    return row, files, namespace['fetch']


def direct_check():
    import socket
    import ssl

    target = sys.stdin.readline().strip()
    if not target.endswith('.r2.cloudflarestorage.com'):
        raise ValueError('Unexpected destination')
    endpoints = socket.getaddrinfo(target, 443, type=socket.SOCK_STREAM)
    print('DNS_OK', len(endpoints), flush=True)
    context = ssl.create_default_context()
    for family, kind, protocol, _, address in endpoints:
        stage = 'TCP'
        try:
            with socket.socket(family, kind, protocol) as sock:
                sock.settimeout(5)
                sock.connect(address)
                stage = 'TLS'
                with context.wrap_socket(sock, server_hostname=target) as tls:
                    print('TLS_OK', family.name, tls.version(), flush=True)
                    return
        except OSError as error:
            print(family.name, stage, type(error).__name__, error.errno, flush=True)
    raise SystemExit('No verified TLS connection to the assigned R2 endpoint')


def receive(root, block, frame):
    import fcntl
    import shutil

    def digest(path, count):
        checksum = hashlib.sha256()
        with path.open('rb') as stream:
            while count:
                data = stream.read(min(count, block))
                if not data:
                    raise EOFError('Short local read')
                checksum.update(data)
                count -= len(data)
        return checksum.hexdigest()

    os.umask(0o077)
    stream = sys.stdin.buffer
    row, limit = json.loads(stream.readline())
    if not re.fullmatch(r'LSEQ_[0-9a-f]{12}', row['id']) or not 0 <= limit <= block:
        raise ValueError('Invalid transfer request')
    if [item['name'] for item in row['files']] != ['stereo.mkv', 'raw-support.tar']:
        raise ValueError('Invalid input names')
    folder = root / 'inputs' / row['id']
    if folder.resolve() != folder.absolute() or (root / 'output' / row['id']).exists():
        raise ValueError('Unexpected path or output already present')
    folder.mkdir(exist_ok=True)
    lock = folder / '.download.lock'
    with os.fdopen(os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), 'r+b') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = folder / 'verified.json'
        if os.path.lexists(receipt):
            raise FileExistsError('Receipt already exists; verify it with dispatch.py instead')
        for item in reversed(row['files']):
            final = folder / item['name']
            part = folder / (item['name'] + '.part')
            if any(path.is_symlink() or (path.exists() and not path.is_file()) for path in (final, part)):
                raise ValueError('Invalid input file')
            if final.exists() and part.exists():
                raise ValueError('Conflicting part and final')
            size = item['bytes']
            target = min(limit, size) if limit else size
            source = final if final.exists() else part
            offset = source.stat().st_size if source.exists() else 0
            if offset > size or (source == final and offset != size):
                raise ValueError('Unexpected input length')
            if shutil.disk_usage(folder).free < (800 << 30) + max(0, target - offset):
                raise OSError('Insufficient GPFS reserve')
            print('OFFSET', offset, flush=True)
            if offset < target:
                with part.open('ab') as output:
                    while offset < target:
                        count = min(frame, target - offset)
                        expected = stream.read(32)
                        data = stream.read(count)
                        if len(data) != count or hashlib.sha256(data).digest() != expected:
                            raise EOFError('Incomplete or damaged chunk, resume with same ID')
                        output.write(data)
                        output.flush()
                        offset += count
                        print('ACK', offset, flush=True)
                    os.fsync(output.fileno())
            checksum = digest(source, target)
            if not limit:
                if checksum != item['sha256'] or source.stat().st_size != size:
                    raise ValueError('SHA-256 mismatch; isolate damaged input before retry')
                if source == part:
                    part.rename(final)
            print('DIGEST', checksum, flush=True)
        if not limit:
            pending = folder / 'verified.tmp'
            with pending.open('x') as output:
                json.dump(row, output, ensure_ascii=False, indent=2)
                output.flush()
                os.fsync(output.fileno())
            pending.rename(receipt)
            print('INPUT_VERIFIED', flush=True)


def transfer(remote, row, files, fetch, limit):
    def read(item, start, end):
        for attempt in range(4):
            buffer = io.BytesIO()
            try:
                fetch(item, start, end - 1, buffer)
                if buffer.tell() != end - start:
                    raise EOFError('Incomplete R2 chunk')
                return buffer.getvalue()
            except (OSError, EOFError, http.client.HTTPException):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    def reply(tag):
        line = remote.stdout.readline().decode().strip().split()
        if len(line) != 2 or line[0] != tag:
            raise RuntimeError('GPFS receiver stopped')
        return line[1]

    remote.stdin.write(json.dumps([row, limit]).encode() + b'\n')
    remote.stdin.flush()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for item in reversed(files):
            start = int(reply('OFFSET'))
            target = min(limit, item['bytes']) if limit else item['bytes']
            if not 0 <= start <= item['bytes']:
                raise ValueError('Invalid resume offset')
            print(item['name'], 'resume', start, 'target', target, flush=True)
            started = time.monotonic()
            pending = []
            for offset in range(start, target, CHUNK):
                if not pending:
                    pending.append(pool.submit(read, item, offset, min(target, offset + CHUNK)))
                if offset + CHUNK < target:
                    pending.append(pool.submit(read, item, offset + CHUNK, min(target, offset + 2 * CHUNK)))
                data = pending.pop(0).result()
                for pos in range(0, len(data), FRAME):
                    payload = data[pos:pos + FRAME]
                    remote.stdin.write(hashlib.sha256(payload).digest())
                    remote.stdin.write(payload)
                    remote.stdin.flush()
                    end = offset + pos + len(payload)
                    if int(reply('ACK')) != end:
                        raise RuntimeError('Unexpected GPFS offset')
                    if pos == 0 and offset == start or end == offset + len(data):
                        print('acknowledged', end, 'elapsed_s', round(time.monotonic() - started, 2), flush=True)
            actual = reply('DIGEST')
            expected = hashlib.sha256(read(item, 0, target)).hexdigest() if limit else item['sha256']
            if actual != expected:
                raise ValueError('Readback mismatch')
            print(item['name'], 'PREFIX_OK' if limit else 'SHA256_OK', target, flush=True)
    remote.stdin.close()
    if not limit and remote.stdout.readline().strip() != b'INPUT_VERIFIED':
        raise RuntimeError('Missing GPFS receipt')
    if remote.wait() != 0:
        raise RuntimeError('GPFS receiver failed')
    print('PROBE_OK_NO_RECEIPT' if limit else 'INPUT_VERIFIED', row['id'], flush=True)


def main():
    parser = argparse.ArgumentParser(description='Stream one assigned R2 record into the dedicated ZJU41 GPFS inputs')
    parser.add_argument('record')
    parser.add_argument('--via', choices=RELAYS, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--probe-kib', type=int, default=256, choices=[64, 256, 1024, 4096])
    mode.add_argument('--full', action='store_true')
    mode.add_argument('--check-direct', action='store_true', help='DNS/TCP/TLS only; sends no signed URLs')
    args = parser.parse_args()
    row, files, fetch = assignment(args.record)
    relay, host = RELAYS[args.via]
    session = ROOT.parent / 'recovery/raw5/cluster_move' / relay / 'session.py'
    client = ['/usr/bin/python3', '-IB', str(session)]
    subprocess.run(client + ['check'], check=True, timeout=20)
    if args.check_direct:
        code = 'import sys\n' + inspect.getsource(direct_check) + '\ndirect_check()'
        command = f'test "$(hostname)" = {host} && exec python3 -IB -c ' + shlex.quote(code)
        targets = {urlsplit(window['url']).hostname for item in files for window in item['windows']
                   if window['start'] <= time.time() < window['end']}
        if not targets:
            raise SystemExit('No active download window')
        for target in targets:
            subprocess.run(client + ['exec', command], input=target + '\n', text=True, timeout=45, check=True)
        return
    for item in files:
        fetch(item, 0, 0, None)
    code = ('import hashlib,json,os,re,sys\nfrom pathlib import Path\n' + inspect.getsource(receive)
            + f"\nreceive(Path('work/v361g_guard41_1231'), {CHUNK}, {FRAME})")
    command = (f'test "$(hostname)" = {host} && test -r .ready && test -r work/fork_1223/bin/front.py && '
               f'echo "{RELEASE}  work/v361g_guard41_1231/release/gravity_vi_zju.tar.gz" | sha256sum -c --quiet && '
               'exec python3 -IB -c ' + shlex.quote(code))
    with subprocess.Popen(client + ['exec', command], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as remote:
        transfer(remote, row, files, fetch, 0 if args.full else args.probe_kib << 10)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        raise SystemExit('Transfer stopped: ' + type(error).__name__ + '; check relay, assignment, authorization and GPFS files') from None
