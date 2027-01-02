import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re


DIMENSIONS = ('inner_cols', 'inner_rows', 'square_size_m')
BOARDS = {(11, 8, .05): 'small', (7, 5, .103): 'big'}
DISTANCE = {'floor': 'heel_midpoint_board_center_distance_m', 'vertical': 'heel_midpoint_wall_distance_m'}
VERSION = 'SMPL_L_20261230_2226'


class BoardReview(ValueError):
    pass


def registry(raw):
    if 'S-Sequence' in raw.parts or 'S-Sequence' in raw.resolve().parts:
        return None
    if os.getenv('HP_LSEQUENCE_CSV'):
        return Path(os.environ['HP_LSEQUENCE_CSV']).resolve()
    for parent in raw.parents:
        if parent.name == 'L-Sequence':
            return parent.parent / VERSION / 'LSequence.csv'
    return None


def check_identity(document, job):
    if (document.get('record_id', job['record']) != job['record'] or
            document.get('session_path', job['relative']) != job['relative']):
        raise ValueError('Session parameter identity mismatch')


def restore_shape(raw, job):
    target = raw / 'Parameter/smpl_body_shape.json'
    if target.exists():
        return
    table = registry(raw)
    if table is None:
        raise FileNotFoundError('Missing shape; configure HP_LSEQUENCE_CSV for the authorized registry')
    bindings = json.loads((table.parent / 'bindings.json').read_bytes())
    digest = bindings['records'][job['record']]['sha256']
    if not re.fullmatch('[0-9a-f]{64}', digest):
        raise ValueError('Invalid body object digest')
    content = (table.parent / 'objects' / digest / 'Parameter/smpl_body_shape.json').read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError('Body object checksum mismatch')
    check_identity(json.loads(content), job)
    with target.open('xb') as stream:
        stream.write(content)


def number(value, field):
    try:
        result = float(value)
    except (ValueError, TypeError) as error:
        raise BoardReview('Invalid board ' + field) from error
    if isinstance(value, bool) or not math.isfinite(result) or result < 0:
        raise BoardReview('Invalid board ' + field)
    return result


def lookup(table, record, geometry):
    with table.open(encoding='utf-8-sig', newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['记录ID'].strip() == record]
    if len(rows) != 1:
        raise BoardReview('Expected one matching LSequence board record')
    row = {key: (value or '').strip() for key, value in rows[0].items()}
    for key, expected in zip(('内角点列数', '内角点行数', '单格边长_mm'), (*geometry[:2], geometry[2]*1000)):
        if row.get(key) and not math.isclose(number(row[key], key), expected):
            raise BoardReview('LSequence board geometry mismatch')
    placement = row.get('摆放方式', '').lower()
    if placement in ('平放', '地面平放', '地面', '水平', '水平放置', 'floor', '平放地面'):
        placement = 'floor'
    elif placement in ('竖放', '竖直', '竖直靠墙', '靠墙', '垂直', '竖直放置', 'vertical'):
        placement = 'vertical'
    elif placement:
        raise BoardReview('Unknown LSequence board placement')
    return placement, row.get('站立距离_m'), row.get('脚跟中点量至', ''), row.get('标定补充状态', '')


def resolve_board(raw, job, document, stereo):
    check_identity(document, job)
    board = document['board']
    reference = stereo.get('board') or {}
    geometry = tuple(number(board.get(key), key) for key in DIMENSIONS)
    size = BOARDS.get(geometry)
    if not size or (board.get('size') or size) != size or any(
            key in reference and not math.isclose(number(reference[key], key), value)
            for key, value in zip(DIMENSIONS, geometry)):
        raise BoardReview('Conflicting or unsupported board geometry')
    if (str(job.get('board', '')).startswith('大') and size != 'big' or
            str(job.get('board', '')).startswith('小') and size != 'small'):
        raise BoardReview('Conflicting cohort board size')
    placement = board.get('placement')
    if placement and placement not in DISTANCE:
        raise BoardReview('Unknown board placement')
    distance = board.get(DISTANCE.get(placement))
    source = 'calibration_board.json'
    status = str(document.get('status', '')) + str(document.get('source', ''))
    warnings = []
    origins = [str(document.get('distance_reference') or '')]
    if not placement or distance in (None, ''):
        table = registry(raw)
        if table and table.is_file() and re.fullmatch('LSEQ_[0-9a-f]{12}', job['record']):
            layout, measured, origin, state = lookup(table, job['record'], geometry)
            if placement and layout and placement != layout:
                raise BoardReview('Conflicting board placements')
            status += state
            if not layout or not measured:
                warnings.append('board_pending_review')
            placement = placement or layout
            if placement and layout:
                distance = measured
                source = 'LSequence.csv'
                origins.append(origin)
        if not placement and reference.get('placement') in DISTANCE:
            placement = reference['placement']
            distance = board.get(DISTANCE[placement])
            source = 'stereo_calibration.json'
        if placement and distance in (None, '') and reference.get('placement') == placement:
            distance = reference.get(DISTANCE[placement])
            source = 'stereo_calibration.json'
        if source == 'stereo_calibration.json':
            warnings.append('legacy_stereo_placement')
    if not placement or distance in (None, ''):
        raise BoardReview('Unconfirmed board placement or distance; supply LSequence.csv')
    for origin in origins:
        if ((placement == 'floor' and ('墙' in origin or 'wall' in origin.lower())) or
                (placement == 'vertical' and ('中心' in origin or 'center' in origin.lower()))):
            raise BoardReview('Conflicting board distance reference')
    distance = number(distance, 'distance')
    if distance <= 0:
        raise BoardReview('Board distance must be positive')
    if (document.get('review_required') or board.get('review_required') or
            any(flag in status for flag in ('pending_review', '待核', '默认补充'))):
        warnings.append('board_pending_review')
    height = board.get('first_inner_corner_height_m')
    if height is None and reference.get('placement') == placement:
        height = reference.get('first_inner_corner_height_m')
    if height is None:
        warnings.append('assumed_first_corner_height')
        height = 0. if placement == 'floor' else {'small': .437, 'big': .557}[size]
    profile = dict(inner_cols=int(geometry[0]), inner_rows=int(geometry[1]), square_size_m=geometry[2],
                   size=size, placement=placement, first_inner_corner_height_m=number(height, 'height'))
    profile[DISTANCE[placement]] = distance
    if placement == 'floor':
        profile['use_device_stereo_calibration'] = False
    known = {('small', 'floor', .6): 'small_floor_60cm', ('small', 'floor', .7): 'small_floor_70cm',
             ('small', 'vertical', 1.5): 'small_vertical_1_5m', ('small', 'vertical', 2.): 'small_vertical_2m',
             ('big', 'vertical', 2.): 'big_vertical_2m'}
    setup = known.get((size, placement, distance), f'{size}_{placement}_{distance}m')
    return dict(record=job['record'], setup=setup, profile=profile, source=source,
                warnings=list(dict.fromkeys(warnings)))


def legacy_binding(raw, spec, document, stereo):
    relative = spec.get('session_path') or document.get('session_path') or raw.name
    record = spec.get('record_id') or document.get('record_id') or ''
    if 'L-Sequence' in raw.resolve().parts:
        resolved = raw.resolve()
        actual = resolved.relative_to(next(path for path in resolved.parents if path.name == 'L-Sequence'))
        if len(actual.parts) != 3 or relative not in (raw.name, actual.as_posix()):
            raise ValueError('Legacy session path mismatch')
        relative = actual.as_posix()
        if not record:
            record = 'LSEQ_' + hashlib.sha256(relative.encode()).hexdigest()[:12]
    if Path(relative).name != raw.name:
        raise ValueError('Legacy session path mismatch')
    return resolve_board(raw, dict(record=record, relative=relative), document, stereo)


if __name__ == '__main__':
    import runpy
    import sys

    os.environ.pop('EGOGARMENT_BOARD_SETUP', None)
    from data.data_process import config
    config._assign_board_numbers(json.loads(os.environ['HP_BOARD_BINDING'])['profile'])
    sys.argv = sys.argv[1:]
    sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))
    runpy.run_path(sys.argv[0], run_name='__main__')
