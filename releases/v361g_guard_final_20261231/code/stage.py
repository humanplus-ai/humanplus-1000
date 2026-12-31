import os
from pathlib import Path
import sys

import record_stage
from model36 import ASSETS
from record_stage import PAIR, PILOT, configure, digest, read


NAS = record_stage.NAS = Path(os.environ['HP_CAPTURE_ROOT']).resolve(strict=True)
original_bind = record_stage.bind


def bind(job, work, preparing):
    if job.get('review') or job['gender'] not in ASSETS:
        raise ValueError('Record not cleared for the V36 model')
    raw, stereo, size, setup, shape = original_bind(job, work, preparing)
    expected = {'大': 'big_vertical_2m', '小-0.6': 'small_floor_60cm', '小-0.7': 'small_floor_70cm'}
    if setup != expected[job['board']] or shape['model_asset'] != ASSETS[job['gender']]:
        raise ValueError('Spreadsheet and recording disagree on board or model')
    for data in (shape, read(raw / 'Parameter/reconstruction_parameters.json')):
        if 'participant_id' in data and str(data['participant_id']) != str(job['participant_id']):
            raise ValueError('Participant mismatch')
    return raw, stereo, size, setup, shape


record_stage.bind = bind


if __name__ == '__main__':
    folder, task = sys.argv[1:]
    sys.argv = sys.argv[:1]
    record_stage.run(read(Path(folder) / 'job.json'), Path(folder), task)
