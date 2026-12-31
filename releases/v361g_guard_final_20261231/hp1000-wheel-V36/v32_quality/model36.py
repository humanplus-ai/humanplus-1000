import hashlib
import io
import json
import os
from pathlib import Path
import re
import zipfile


MALE_SHA = 'be42bff1ff0589cf0467893bcfbbeb3f9b533ba151031c8cdfb64ca1dcb34947'
ASSETS = {'female': 'SMPL_female.pkl', 'male': 'SMPL_male.pkl'}


def female_model():
    path = Path(os.environ['HP_FEMALE_MODEL']).resolve(strict=True)
    expected = os.environ.get('HP_FEMALE_SHA256', '').lower()
    if not re.fullmatch('[0-9a-f]{64}', expected) or expected == MALE_SHA:
        raise ValueError('Supply the approved female SMPL-H SHA-256')
    if path.suffix.lower() != '.npz':
        raise ValueError('Expected a female SMPL-H NPZ')
    return path, expected


def verify_female():
    import numpy as np

    path, expected = female_model()
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Female SMPL-H digest mismatch')
    shapes = dict(v_template=(6890, 3), shapedirs=(6890, 3, 16), posedirs=(6890, 3, 459),
                  weights=(6890, 52), J_regressor=(52, 6890), f=(13776, 3), kintree_table=(2, 52))
    with np.load(io.BytesIO(data), allow_pickle=False) as model:
        for key, shape in shapes.items():
            value = model[key]
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError('Unexpected female SMPL-H field: ' + key)
    return expected


def selection(fresh, male_zip):
    job = json.loads((fresh / 'job.json').read_text())
    if job['gender'] == 'male':
        path, expected = male_zip, MALE_SHA
    elif job['gender'] == 'female':
        path, expected = female_model()
    else:
        raise ValueError('Unsupported SMPL-H gender')
    if job['smplh_sha256'] != expected:
        raise ValueError('SMPL-H binding changed after staging')
    return path, expected


def fusion_bytes(fresh):
    path, expected = selection(fresh, fresh / '20261222_114124_SMPLH_Male_本地含模型.zip')
    if path.suffix == '.npz':
        data = path.read_bytes()
    else:
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError('Corrupt SMPL-H archive')
            data = archive.read('male/model.npz')
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Unexpected SMPL-H model for hand fusion')
    return data
