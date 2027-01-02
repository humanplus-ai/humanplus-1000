import json
import math
import os
from pathlib import Path
import sys

import record_stage
from model36 import ASSETS
from record_stage import PAIR, PILOT, digest, read
from session_parameters import check_identity, resolve_board


NAS = record_stage.NAS = Path(os.environ['HP_CAPTURE_ROOT']).resolve(strict=True)
original_configure = record_stage.configure


def bind(job, work, preparing):
    if job.get('review') not in (None, 'unsupported_board') or job['gender'] not in ASSETS:
        raise ValueError('Record not cleared for the V36 model')
    record = job['record']
    if read(PILOT.parent / 'archive/allowlist.json')[record] != job['relative']:
        raise ValueError('Record not allowed')
    raw = NAS / job['relative']
    folder = raw / 'Parameter'
    spec = read(folder / 'reconstruction_parameters.json')
    board = read(folder / 'calibration_board.json')
    stereo = read(folder / 'stereo_calibration.json')
    shape = read(folder / 'smpl_body_shape.json')
    if (spec['record_id'] != record or spec['session_path'] != job['relative'] or
            spec['parameter_status'] != 'ready' or spec['device_label'] != raw.parent.name):
        raise ValueError('Calibration identity')
    files = spec['files_sha256']
    if not {'stereo_calibration.json', 'calibration_board.json', 'rectification_maps_Q.npz'} <= files.keys():
        raise ValueError('Incomplete calibration')
    for name, expected in files.items():
        if Path(name).name != name or ((preparing or name.endswith('.json')) and digest(folder / name) != expected):
            raise ValueError('Calibration digest: ' + name)
    for field in ('slam', 'eye_layout'):
        if (stereo[field]['left_half'], stereo[field]['right_half']) != (job['left'], 1-job['left']):
            raise ValueError('Eye layout')
    asset = ASSETS[job['gender']]
    if shape['model_asset'] != asset or digest(record_stage.CODE / 'engine/data/assets' / asset) != shape['model_sha256']:
        raise ValueError('SMPL model mismatch')
    if len(shape['betas']) != 10 or not all(map(math.isfinite, shape['betas'])):
        raise ValueError('Invalid betas')
    check_identity(shape, job)
    for data in (shape, spec):
        if 'participant_id' in data and str(data['participant_id']) != str(job['participant_id']):
            raise ValueError('Participant mismatch')
    binding = resolve_board(raw, job, board, stereo)
    profile = binding['profile']
    size, setup = profile['size'], binding['setup']
    if work is not None:
        receipt = work / 'board_binding.json'
        if preparing:
            with receipt.open('x') as stream:
                json.dump(binding, stream, allow_nan=False, indent=2)
        elif read(receipt) != binding:
            raise ValueError('Board binding changed during processing')
        os.environ.update(EGOGARMENT_BOARD=size, EGOGARMENT_SESSION_CAPTURE=raw.name,
                          EGOGARMENT_SESSION_PROCESSED=raw.name, EGOGARMENT_SESSIONS_ROOT=str(raw.parent),
                          EGOGARMENT_PROCESSED_ROOT=str(work / 'processed'), EGOGARMENT_SMPL_BETA_PROFILE=record,
                          EGOGARMENT_HEAD_DEVICE_ID=raw.parent.name.lower())
        os.environ['HP_BOARD_BINDING'] = json.dumps(binding, allow_nan=False)
        os.environ.pop('EGOGARMENT_BOARD_SETUP', None)
        from data.data_process import config
        config.BOARD_SETUP_PROFILES[setup] = profile
        config._assign_board_numbers(profile)
        stereo.setdefault('board', {}).update(profile)
    return raw, stereo, size, setup, shape


def configure(job, work, task):
    raw, processed, setup = original_configure(job, work, task)
    os.environ.pop('EGOGARMENT_BOARD_SETUP', None)
    return raw, processed, setup


record_stage.bind = bind
record_stage.configure = configure


if __name__ == '__main__':
    folder, task = sys.argv[1:]
    sys.argv = sys.argv[:1]
    record_stage.run(read(Path(folder) / 'job.json'), Path(folder), task)
