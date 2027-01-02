import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
from queue import Queue
import re
import shutil
import time

import numpy as np

import frontend
from frontend import ROOT, upstream
import batch32
from profile36 import resolve
from model36 import selection


def preflight(args):
    bundle = batch32.batch31.BUNDLE
    for path in (bundle / 'support/model.zip', bundle / 'v23_blue5_hiphi/regions.so'):
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f'Missing {path}; run v36_release/setup.sh first')
    if not shutil.which(os.environ.get('GAIT_PYTHON', '/home/jiajun/miniconda3_jiajun/envs/human2robot_jiajun/bin/python')):
        raise ValueError('Set GAIT_PYTHON to the reconstruction interpreter')
    if not args.fresh:
        for name in ('env.sh', 'step.sh', 'predict.py', 'native.py', 'visual.py', 'calibrate.py', 'fusion.py',
                     'models/vidihand_v2/projector.safetensors', 'models/vidihand_v2/vdm.safetensors'):
            if not (args.v24 / name).is_file():
                raise FileNotFoundError(args.v24 / name)


def require_vi(slam, route):
    vi = slam.get('vi') or {}
    warnings = vi.get('validation_warnings', [])
    attempts = route.get('attempts') or []
    audit = vi.get('input_audit') or {}
    atlas = slam.get('atlas_stitch') or {}
    groups = vi.get('final_map_ids') or []
    segmented = (atlas.get('policy') == 'native_final_segmented' and len(set(groups)) > 1
                 and atlas.get('global_registration') is False
                 and any(item.get('code') == 'disconnected_native_maps' and item.get('global_registration') is False
                         and item.get('resets') == atlas.get('n_resets') for item in warnings))
    single = atlas.get('policy') == 'native_final_single_map' and len(groups) == 1
    if (audit.get('interpolated_samples') or audit.get('excluded_tail_frames')
            or audit.get('duplicate_samples_removed') or audit.get('frequency_warning')):
        if not any(item.get('code') == 'imu_review' and all(item.get(key) == audit.get(key) for key in
                   ('interpolated_samples', 'max_gap_s', 'gap_count', 'gaps_over_100ms', 'excluded_tail_frames',
                    'duplicate_samples_removed', 'frequency_warning', 'frequency_hz_measured'))
                   for item in warnings):
            raise ValueError('Missing or inconsistent IMU warning')
    if (slam.get('sensor') != 'ORB_SLAM3 IMU_STEREO' or vi.get('rotation_time_checked') is not True
            or not (single or segmented) or slam.get('online_checkpoint') or route.get('policy') != 'vi_only'
            or 'interpolated_samples' not in audit or audit.get('excluded_tail_frames') not in (0, 1)
            or route.get('excluded_tail_frames') != audit['excluded_tail_frames']
            or route.get('method') != ('warning_vi' if warnings else 'vi') or route.get('warnings') != warnings
            or route.get('sensor') != slam['sensor'] or not attempts or attempts[-1].get('code') != 0
            or any(item.get('mode') != 'vi' for item in attempts)):
        raise ValueError('Gravity VI requires validated stereo VI and a matching VI route')


def inputs(session, source, args):
    stamp = batch32.dependencies(session, source, args)
    hand = source / 'vidi' / session
    metadata = json.loads((hand / 'input.json').read_text())
    if metadata['session'] != session or not (hand / 'mano.npz').stat().st_size:
        raise ValueError('Wrong session or empty hand data')
    processed = source / 'processed' / session
    resolve(args.raw / session, processed, args.profile, batch32.batch31.BUNDLE / 'support/raw5/smpl_opt_v3/engine')
    slam = json.loads((processed / 'orbslam3/slam_metadata.json').read_text())
    route_path = processed / 'orbslam3/route.json'
    route = json.loads(route_path.read_text())
    require_vi(slam, route)
    geometry = json.loads((processed / 'geometry.json').read_text())
    if (geometry != route['geometry'] or geometry['session'] != session or geometry['left'] != slam['left_half']
            or geometry['geometry'] != slam['stereo_geometry_signature']
            or geometry['calibration_sha256'] != metadata['calibration_sha256']
            or geometry['selection_sha256'] != upstream.digest(processed / 'stereo_selection.json')
            or geometry['settings_sha256'] != upstream.digest(processed / 'orbslam3/6.yaml')):
        raise ValueError('Inconsistent stereo selection, hand calibration or SLAM route')
    route_hash = upstream.digest(route_path)
    prefix = metadata['prefix']
    if (not isinstance(prefix, int) or prefix <= 0 or not slam['include_calibration_prefix']
            or slam['calibration_prefix_frames'] != prefix or slam.get('online_checkpoint')
            or slam['frames']['stride'] != 1 or slam['frames']['formal_segment'] != prefix + metadata['frames']):
        raise ValueError('SLAM and hand input disagree on exposure range or calibration prefix')
    if (metadata['model_sha256'] != upstream.digest(hand / 'mano.npz') or
            metadata['calibration_sha256'] != upstream.digest(processed / 'stereo_calibration.json')):
        raise ValueError('Damaged hand data or different calibration')
    depth, clock, mask = [processed / name for name in upstream.STEPS['depth']]
    utc, filled = np.load(clock), np.load(mask)
    if (utc.shape != (metadata['frames'],) or not len(utc) or utc.dtype != np.int64 or not (np.diff(utc) > 0).all()
            or filled.shape != utc.shape or filled.dtype != bool or not filled.all() or not depth.stat().st_size):
        raise ValueError('Incomplete or invalid depth timeline')
    with np.load(hand / 'mano.npz', allow_pickle=False) as observations:
        if (not np.array_equal(utc, observations['utc']) or
                not np.array_equal(observations['indices'], np.arange(prefix, prefix + len(utc)))):
            raise ValueError('Hand and depth exposure times differ')
    if args.profile == 'record':
        capture = json.loads((source / 'input.json').read_text())
        ready = json.loads((source / 'ready.json').read_text())
        binding = ready.get('board_binding')
        if binding is not None and (binding != json.loads((source / 'board_binding.json').read_text())
                                    or binding['setup'] != capture['setup'] or binding['record'] != capture['record']):
            raise ValueError('Inconsistent board binding')
        original = np.load(source / 'clock.npy')
        if (ready['session'] != session or ready['setup'] != capture['setup'] or not capture['setup']
                or capture['prefix'] != prefix or capture['frames'] != len(original)
                or capture['left'] != slam['left_half'] or not np.array_equal(original[prefix:], utc)):
            raise ValueError('Mismatched original timeline, stereo layout or board setup')
    extra = batch32.batch31.fingerprint([depth, clock, mask, batch32.batch31.V29 / 'height_probe.py'],
                                        args.profile, hand)
    keys = [stamp, extra, args.runtime_id, upstream.digest(ROOT / 'body_worker.py'), upstream.digest(Path(__file__))]
    for script in (ROOT.parent / 'v31_batch/scene_map.py', ROOT.parent / 'v31_batch/process.py',
                   batch32.batch31.BUNDLE / 'v25_joint/anchor.py', ROOT / 'adapter/fusion.py'):
        if script.is_file():
            keys.append(upstream.digest(script))
    for name in ('slam_keyframe_table.txt', 'slam_map_points_detail.txt'):
        table = processed / 'orbslam3' / name
        keys.append(upstream.digest(table) if table.is_file() else None)
    if args.profile == 'record':
        model, expected = selection(source, batch32.batch31.BUNDLE / 'support/model.zip')
        if model.suffix == '.npz' and upstream.digest(model) != expected:
            raise ValueError('SMPL-H file changed since frontend validation')
        keys.extend([expected, upstream.digest(source / 'job.json'), upstream.digest(ROOT.parent / 'v32_quality/model36.py')])
    keys.append(route_hash)
    return hashlib.sha256(json.dumps(keys).encode()).hexdigest()


def reconstruct(folder, args, result):
    session = folder.name
    source = args.fresh
    if source is None:
        result['stage'] = 'frontend'
        opts = argparse.Namespace(**vars(args))
        opts.run = args.front_root or args.run / 'frontend'
        opts.run.mkdir(parents=True, exist_ok=True)
        result['frontend'] = frontend.run_one(session, opts)
        source = Path(result['frontend']['source'])
        if upstream.inventory(source) != json.loads((source / 'manifest.json').read_text())['files']:
            raise ValueError('Damaged frontend publication')
    result.update(stage='inputs', source=str(source))
    stamp = inputs(session, source, args)
    route_path = source / 'processed' / session / 'orbslam3/route.json'
    result['slam_route'] = json.loads(route_path.read_text())
    attempt = folder / f'worker_{time.time_ns()}.json'
    log = attempt.with_suffix('.log')
    result.update(stage='body', log=str(log))
    command = ['bash', str(batch32.batch31.V29 / 'worker.sh'), session, args.profile,
               str(ROOT / 'body_worker.py'), str(folder), str(source), str(args.raw), stamp, str(attempt)]
    started = time.monotonic()
    code = upstream.launch(command, dict(os.environ, CUDA_VISIBLE_DEVICES=args.device), log, args.timeout)
    if code:
        raise RuntimeError(f'Worker exited {code}: {log}')
    if inputs(session, source, args) != stamp:
        raise ValueError('Inputs changed during reconstruction')
    stats = json.loads(attempt.read_text())
    if args.profile == 'record':
        job = json.loads((source / 'job.json').read_text())
        with np.load(folder / 'final/smplh.npz', allow_pickle=False) as motion:
            if str(motion['model_sha256']) != job['smplh_sha256']:
                raise ValueError('Output uses a different SMPL-H model')
        stats.update(model_gender=job['gender'], smplh_sha256=job['smplh_sha256'])
    binding = result.get('slam_route', {}).get('geometry', {}).get('board_binding')
    if args.profile == 'record':
        ready_binding = json.loads((source / 'ready.json').read_text()).get('board_binding')
        if binding is not None and binding != ready_binding:
            raise ValueError('Board changed between preparation and tracking')
        binding = ready_binding
    if binding:
        stats.update(board_binding=binding)
        if binding['warnings'] and stats['status'] == 'SUCCESS':
            stats['status'] = 'DEGRADED'
    events = json.loads((folder / 'audit/events.json').read_text())['events']
    if stats['sensor'] != 'ORB_SLAM3 IMU_STEREO' or result['slam_route']['method'] not in ('vi', 'warning_vi'):
        raise ValueError('Body report does not match VI-only policy')
    if result['slam_route']['method'] == 'warning_vi' and stats['status'] == 'SUCCESS':
        stats['status'] = 'DEGRADED'
    result.update(**stats, stage='complete', body_s=time.monotonic()-started,
                  visual_only=False, high=sum(row['priority'] == 'high' for row in events))
    return [dict(session=session, final_sha256=stats['steps']['audit']['final_sha256'], **row) for row in events]


def process(session, args, devices):
    opts = argparse.Namespace(**vars(args))
    opts.device = devices.get()
    started = time.monotonic()
    result = dict(session=session, stage='preflight', device=opts.device, runtime_id=args.runtime_id)
    events = []
    try:
        if not re.fullmatch(r'session_[0-9]{8}_[0-9]{6}', session):
            raise ValueError('Invalid session name')
        folder = args.run / session
        folder.mkdir(exist_ok=True)
        if folder.is_symlink():
            raise ValueError('Refusing a linked output folder')
        with (folder / 'lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            events = reconstruct(folder, opts, result)
    except Exception as error:
        result.update(status='FAILED', reason=str(error)[:1000])
    finally:
        devices.put(opts.device)
    result['wall_s'] = time.monotonic()-started
    return result, events


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description='V36 RAW or fixed upstream → SMPL-H batch')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--fresh', type=Path)
    group.add_argument('--front-root', type=Path)
    args = frontend.options(parser)
    args.allow_lip = False
    if args.fresh:
        args.fresh = args.fresh.resolve(strict=True)
    if args.front_root:
        args.front_root = args.front_root.resolve()
        if args.front_root == args.run:
            parser.error('Separate frontend and body roots are required')
    labels = args.device.split(',')
    if labels == ['inherited']:
        uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if not re.fullmatch(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', uuid):
            parser.error('Expected exactly one scheduler-assigned GPU UUID')
        labels = [uuid]
    elif len(set(labels)) != len(labels) or not all(re.fullmatch('0|[1-9][0-9]*', label) for label in labels):
        parser.error('Expected distinct GPU numbers, e.g. 0,1')
    try:
        preflight(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    devices = Queue()
    for label in labels:
        devices.put(label)
    manifest = args.run / f'batch_{time.time_ns()}.jsonl'
    failed = False
    print(manifest, flush=True)
    with manifest.open('x') as stream, manifest.with_suffix('.review.jsonl').open('x') as review:
        with ThreadPoolExecutor(max_workers=len(labels)) as pool:
            jobs = [pool.submit(process, session, args, devices) for session in dict.fromkeys(args.sessions)]
            for job in as_completed(jobs):
                result, events = job.result()
                failed |= result['status'] == 'FAILED'
                for event in events:
                    review.write(json.dumps(event, allow_nan=False) + '\n')
                review.flush()
                stream.write(json.dumps(result, allow_nan=False) + '\n')
                stream.flush()
                print(result['session'], result['status'], round(result['wall_s'], 2), result.get('reason', '')[:200], flush=True)
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
