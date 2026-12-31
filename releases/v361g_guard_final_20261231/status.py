import argparse
import json
from pathlib import Path
import re
import shutil


def read(path):
    return json.loads(path.read_text())


def inspect(storage, record, run_id):
    inputs = storage / 'inputs' / record
    work = storage / 'output' / record / run_id
    fresh = work / 'fresh'
    report = dict(record=record, run=run_id, receipt=(inputs / 'verified.json').is_file())
    if not report['receipt']:
        report['staged_mib'] = sum(item.stat().st_size for item in inputs.rglob('*')
                                   if item.is_file() and not item.name.endswith('.pending')) >> 20
    log = storage / 'logs' / f'{record}.{run_id}.log'
    if log.is_file():
        lines = log.read_text(errors='replace').splitlines()
        if lines and lines[-1].startswith('{'):
            result = json.loads(lines[-1])
            if result.get('record') == record and result.get('status') == 'BLOCKED':
                report['status'] = 'BLOCKED'
    if not work.is_dir():
        return report
    done = {item.name.split('.')[0]: round(read(item)['seconds'], 1)
            for item in sorted(fresh.glob('*.done.json'))}
    report['stage_s'] = done
    report['unfinished'] = sorted(item.stem for item in fresh.glob('*.log') if item.stem not in done)
    report['gpu'] = {}
    for path in [*fresh.glob('*.log'), work / 'body.log']:
        if path.is_file():
            with path.open(errors='replace') as stream:
                first = stream.readline(200).split()
            if first[:1] == ['GPU'] and len(first) >= 3 and first[1].isdigit():
                report['gpu'][path.stem] = int(first[1])
    if (fresh / 'failed.json').is_file():
        report.update(status='BLOCKED', failed=read(fresh / 'failed.json')['stage'])
    if (fresh / 'ready.json').is_file():
        report['frontend_s'] = round(read(fresh / 'ready.json')['wall_s'], 2)
    if (fresh / 'depth_check.json').is_file():
        depth = read(fresh / 'depth_check.json')
        report['depth'] = {key: depth[key] for key in ('computed', 'frames', 'empty')}
    if (work / 'completed.json').is_file():
        manifest, = [path for path in (work / 'body').glob('batch_*.jsonl')
                     if not path.name.endswith('.review.jsonl')]
        body = read(manifest)
        job = read(fresh / 'job.json')
        if (body['session'] != Path(job['relative']).name or job['record'] != record
                or body['status'] != read(work / 'completed.json')['status']):
            raise ValueError('Inconsistent result identity')
        report.update(status=body['status'], gender=body['model_gender'], sensor=body['sensor'],
                      valid=body['steps']['final']['valid'], source_s=job['seconds'],
                      backend_s=round(body['wall_s'], 2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('storage', type=Path)
    parser.add_argument('run_id')
    parser.add_argument('records', nargs='+')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', args.run_id):
        parser.error('Invalid run ID')
    print('free_GB', shutil.disk_usage(args.storage).free // 10**9)
    for record in args.records:
        if not re.fullmatch(r'LSEQ_[0-9a-f]{12}', record):
            parser.error('Invalid record ID')
        try:
            print(json.dumps(inspect(args.storage, record, args.run_id)))
        except (FileNotFoundError, json.JSONDecodeError):
            print(record, 'files changing; retry')
