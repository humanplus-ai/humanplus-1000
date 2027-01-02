import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile


ROOT = Path(__file__).resolve().parent
CODE = ROOT / 'code'
V36 = ROOT / 'hp1000-wheel-V36/v36_release'
sys.path.insert(0, str(CODE))
from session_parameters import BoardReview, resolve_board, restore_shape


def read(path):
    return json.loads(path.read_text())


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 << 20), b''):
            checksum.update(block)
    return checksum.hexdigest()


def verify(job, folder):
    receipt = read(folder / 'verified.json')
    row = receipt['row']
    if (receipt['id'] != job['record'] or row['nas_relative'] != job['relative']
            or row['session'] != Path(job['relative']).name):
        raise ValueError('Receipt identity mismatch')
    files = {entry['name']: entry for entry in receipt['files']}
    expected = {'stereo.mkv': job['video_sha256'], 'raw-support.tar': job['support_sha256']}
    if set(files) != set(expected) or len(receipt['files']) != 2:
        raise ValueError('Unexpected receipt files')
    for name, checksum in expected.items():
        path = folder / name
        if (not path.is_file() or path.stat().st_size != files[name]['bytes']
                or files[name]['sha256'].lower() != checksum):
            raise ValueError('Wrong input size or receipt digest: ' + name)
    if digest(folder / 'raw-support.tar') != job['support_sha256']:
        raise ValueError('Corrupt support archive')


def prepare(job, folder, root):
    raw = root / job['relative']
    raw.mkdir(parents=True)
    with tarfile.open(folder / 'raw-support.tar', 'r:*') as archive:
        for member in archive:
            parts = Path(member.name).parts
            if not parts or parts[0] != 'raw' or '..' in parts:
                raise ValueError('Unexpected archive path')
            if member.isdir():
                continue
            if not member.isfile() or len(parts) < 2 or parts[1] == 'stereo.mkv':
                raise ValueError('Unexpected support file')
            target = raw.joinpath(*parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open('xb') as output:
                shutil.copyfileobj(source, output, 1 << 20)
    (raw / 'stereo.mkv').symlink_to((folder / 'stereo.mkv').resolve(strict=True))
    resolve_board(raw, job, read(raw / 'Parameter/calibration_board.json'),
                  read(raw / 'Parameter/stereo_calibration.json'))
    restore_shape(raw, job)


def execute(job, folder, work, args):
    if not (CODE / 'engine/data/assets' / ('SMPL_' + job['gender'] + '.pkl')).is_file():
        raise ValueError('Missing per-gender SMPL PKL: ' + job['gender'])
    capture = work / 'capture'
    prepare(job, folder, capture)
    env = dict(os.environ, CODE=str(CODE), PILOT=str(ROOT / 'pilot'), B=str(ROOT),
               HP_CAPTURE_ROOT=str(capture), HP_GPU_ALLOW=args.gpus, HP_LEASES=str(args.leases),
               CUDA_VISIBLE_DEVICES='', GAIT_PYTHON=sys.executable, PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=os.pathsep.join([str(CODE), str(V36.parent / 'v32_quality'),
                                           str(CODE / 'engine'), os.environ.get('PYTHONPATH', '')]))
    if job['gender'] == 'female':
        env.update(HP_FEMALE_MODEL=str(args.female_model), HP_FEMALE_SHA256=args.female_sha256)
    env.pop('EGOGARMENT_BOARD_SETUP', None)
    env.pop('HP_BOARD_BINDING', None)
    env.pop('EGOGARMENT_BOARD', None)
    env.pop('EGOGARMENT_ORB_VI_TRANSLATION', None)
    fresh = work / 'fresh'
    session = Path(job['relative']).name
    python = [sys.executable, '-Bu']
    front = python + [V36 / 'adapter/nas_front.py', str(job['number']), fresh, args.model, CODE]
    body = python + [CODE / 'v27_gpu.py', ROOT / 'locks', 'body'] + python + [
        V36 / 'wheel36.py', work / 'body', '--raw', fresh / 'raw', '--fresh', fresh,
        '--profile', 'record', '--device', 'inherited', '--runtime-id', args.run_id, session]
    for stage, command in [('frontend', front), ('body', body)]:
        with (work / (stage + '.log')).open('x') as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{stage} failed; inspect {stage}.log')
    manifest, = [
        path for path in (work / 'body').glob('batch_*.jsonl') if not path.name.endswith('.review.jsonl')]
    report = read(manifest)
    if report['session'] != session or report['status'] not in ('SUCCESS', 'DEGRADED', 'PARTIAL'):
        raise ValueError('Invalid body completion report')
    return report['status']


def process(job, args):
    record = job['record']
    if job.get('review') not in (None, 'unsupported_board'):
        return dict(record=record, status='REVIEW', reason=job['review'])
    try:
        folder = args.inputs / record
        verify(job, folder)
        if not args.run_id:
            if digest(folder / 'stereo.mkv') != job['video_sha256']:
                raise ValueError('Corrupt video')
            return dict(record=record, status='INPUT_VERIFIED')
        with (ROOT / 'locks' / (record + '.dispatch')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            work = args.output / record / args.run_id
            work.mkdir(parents=True, exist_ok=False)
            status = execute(job, folder, work, args)
            result = dict(record=record, status=status)
            (work / 'completed.json').write_text(json.dumps(result))
            return result
    except BoardReview as error:
        return dict(record=record, status='REVIEW', reason=str(error))
    except Exception as error:
        return dict(record=record, status='BLOCKED', reason=f'{type(error).__name__}: {error}')


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('inputs', type=Path)
    parser.add_argument('records', nargs='+')
    parser.add_argument('--run-id')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--leases', type=Path)
    parser.add_argument('--gpus')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--female-model', type=Path, default=Path(
        '/data1/hp1000/V1.5.1-eight/data/models/smplh_official_16beta_20261120/female/model.npz'))
    parser.add_argument('--female-sha256', default=os.environ.get('HP_FEMALE_SHA256', ''))
    parser.add_argument('--workers', type=int, default=1, choices=range(1, 9))
    args = parser.parse_args()
    jobs = {job['record']: job for job in read(ROOT / 'pilot/cohort.json')['all']}
    if not set(args.records) <= jobs.keys():
        parser.error('Only assigned record IDs are accepted')
    args.inputs = args.inputs.resolve(strict=True)
    if args.run_id is not None:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', args.run_id):
            parser.error('Invalid run ID')
        if not args.gpus or not re.fullmatch('[0-7](,[0-7])*', args.gpus):
            parser.error('Specify only explicitly allocated GPU numbers')
        cards = args.gpus.split(',')
        if len(set(cards)) != len(cards) or args.workers > len(cards):
            parser.error('Expected distinct GPUs and at most one worker per permitted card')
        if not (args.leases and args.leases.is_dir() and args.model and args.model.is_file() and args.output):
            parser.error('Supply --leases, --model and --output')
        args.leases = args.leases.resolve()
        args.model = args.model.resolve()
        args.output = args.output.resolve()
        args.female_model = args.female_model.resolve()
        for key in ('PAIR', 'V8', 'Z', 'BENCH', 'RUNTIME', 'EGOGARMENT_FGP_ROOT'):
            if not os.environ.get(key) or not Path(os.environ[key]).is_dir():
                parser.error('Missing RAW runtime directory: ' + key)
        (ROOT / 'locks').mkdir(exist_ok=True)
    failed = False
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(lambda record: process(jobs[record], args), dict.fromkeys(args.records)):
            print(json.dumps(result, ensure_ascii=False), flush=True)
            failed |= result['status'] in ('BLOCKED', 'REVIEW')
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
