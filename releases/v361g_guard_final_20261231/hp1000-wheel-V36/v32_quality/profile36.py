import json
from pathlib import Path
import re

import numpy as np

from upstream import digest
from model36 import ASSETS


def read(path):
    return json.loads(path.read_text())


def record_shape(raw, fresh, session):
    folder = raw / 'Parameter'
    spec_path = folder / 'reconstruction_parameters.json'
    shape_path = folder / 'smpl_body_shape.json'
    spec, shape = read(spec_path), read(shape_path)
    info = read(fresh / 'input.json')
    job = read(fresh / 'job.json')
    record = spec['record_id']
    relative = Path(spec['session_path'])
    if (not re.fullmatch(r'LSEQ_[0-9a-f]{12}', record) or spec['parameter_status'] != 'ready'
            or relative.is_absolute() or '..' in relative.parts or relative.name != session
            or len(relative.parts) < 2 or raw.resolve(strict=True).parts[-len(relative.parts):] != relative.parts
            or info['record'] != record or info['spec_sha256'] != digest(spec_path)
            or info['shape_sha256'] != digest(shape_path)):
        raise ValueError('Record identity or input digest mismatch')
    profile = read(fresh / 'profiles.json')['profiles'][record]
    if (job['record'] != record or job['relative'] != str(relative) or job.get('review')
            or shape['model_asset'] != ASSETS[job['gender']] or not re.fullmatch('[0-9a-f]{64}', shape['model_sha256'])
            or any(profile[key] != shape[key] for key in ('model_asset', 'model_sha256', 'betas'))):
        raise ValueError('Unsupported or inconsistent record body model')
    return record, profile['betas'], shape['model_asset']


def resolve(raw, source, profile, engine):
    reference = read(source / 'camera_smpl_calibration.json')['smpl_foot_reference']
    if profile == 'record':
        name, values, asset = record_shape(raw, source.parents[1], source.name)
    elif profile == 'male_171' and not (raw / 'Parameter/smpl_body_shape.json').exists():
        name = profile
        asset = ASSETS['male']
        values = read(engine / 'data/data_process/smpl_beta_profiles.json')['profiles'][name]['betas']
    else:
        raise ValueError('A per-record body must not use the legacy blue-shirt profile')
    betas = np.asarray(values, dtype=float)
    calibrated = np.asarray(reference['smpl_betas'], dtype=float)
    if (name != reference['smpl_beta_profile'] or Path(reference['model_path']).name != asset
            or betas.shape != (10,) or calibrated.shape != betas.shape or not np.isfinite(betas).all()
            or not np.allclose(calibrated, betas, atol=1e-6, rtol=0)):
        raise ValueError('Body shape and camera calibration disagree')
    return betas
