import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'v32_quality'))
from upstream import digest, write
from batch32 import ARTIFACTS


def check_output(folder, stats):
    with np.load(folder / 'final/smplh.npz', allow_pickle=False) as track:
        valid, edge = track['tracking_valid'], track['edge']
        if not valid.any() or valid.sum() != stats['final']['valid']:
            raise ValueError('Invalid coverage')
        if np.any(edge & (~valid[1:] | ~valid[:-1] | (np.diff(track['map_segment']) != 0))):
            raise ValueError('Invalid edge across discontinuity')
        np.testing.assert_allclose(np.diff(track['timestamps_utc_ns'])[edge], 1e9 / 30, atol=1, rtol=0)
        np.testing.assert_allclose(track['sole_y'][valid].min(1), 0, atol=2e-6)
        for field in ('hand_pose_matrices', 'pose_matrices', 'native_camera', 'camera_world', 'root_translation'):
            if not np.isfinite(track[field][valid]).all():
                raise ValueError('Nonfinite ' + field)
        with np.load(folder / 'height/height.npz') as height:
            np.testing.assert_array_equal(track['timestamps_utc_ns'], height['timestamps_utc_ns'])
        delta = (track['camera_world'][valid, 1, 3] - track['native_camera'][valid, 1, 3]) * 1000
        discrepancy = np.percentile(abs(delta), [50, 95]).tolist()
        sensor = str(track['sensor'])
    if stats['audit']['final_sha256'] != stats['final']['files']['smplh.npz']:
        raise ValueError('Audit refers to different body')
    return dict(camera_change_mm_p50_p95=discrepancy, sensor=sensor)


def run(folder, fresh, raw, stamp):
    stats = {}
    engine = None
    for stage, name in ARTIFACTS.items():
        target = folder / stage
        print(stage, flush=True)
        if target.exists():
            if target.is_symlink() or (target / 'status.sha256').read_text().strip() != digest(target / 'status.json'):
                raise ValueError(f'Damaged {stage} checkpoint metadata')
            status = json.loads((target / 'status.json').read_text())
            if status['stamp'] != stamp or status['files'] != {name: digest(target / name)}:
                raise ValueError(f'Changed input or damaged {stage}; use a new output root')
            stats[stage] = dict(status, resumed=True)
        else:
            started = time.monotonic()
            with tempfile.TemporaryDirectory(dir=folder, prefix=stage + '.') as temp:
                work = Path(temp)
                sys.argv[1:] = [stage, temp, fresh, raw]
                if engine is None:
                    import worker
                    engine = worker
                engine.STAGE, engine.OUTPUT = stage, temp
                engine.main(work)
                status = json.loads((work / 'status.json').read_text())
                if status.get('missing_hand_files') or status['body_input'] != 'FUSED':
                    raise ValueError('Incomplete body or hand inputs')
                if status.get('hand_fit') == 'HAND_FIT_CUDA_OOM':
                    raise RuntimeError('Hand fitting out of memory; retry on a free GPU')
                if stage == 'height' and status.get('depth_issue'):
                    raise ValueError(status['depth_issue'])
                status.update(stamp=stamp, files={name: digest(work / name)}, seconds=time.monotonic()-started)
                write(work / 'status.json', status)
                (work / 'status.sha256').write_text(digest(work / 'status.json') + '\n')
                work.rename(target)
                stats[stage] = status
        stamp = hashlib.sha256((stamp + digest(target / 'status.json')).encode()).hexdigest()
    quality = check_output(folder, stats)
    state = stats['final']['status']
    if state == 'SUCCESS' and stats['height']['status'] != 'SUCCESS':
        state = 'DEGRADED'
    return dict(status=state, steps=stats, **quality)


if __name__ == '__main__':
    output, source, raw_root, fingerprint, result = sys.argv[1:]
    if Path(output).name != os.environ['S'] or not __debug__:
        raise ValueError('Invalid worker environment')
    write(Path(result), run(Path(output), source, raw_root, fingerprint))
