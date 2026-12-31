from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v29_gait'))

import anchor
from diagnose import head_events
from motion import blocks
from score import norm, skin
from sensors import runs


def audit(track, feet, status):
    valid = track['tracking_valid']
    missing = track['gap_seconds'] > .2
    both = missing[:, 5:7].all(1)
    no_suit = missing.all(1)
    source = track['source_frame_index']
    seconds = track['formal_ns'] * 1.e-9
    root = track['root_translation'][:, ::2]
    slam = track['native_camera'][:, :3:2, 3]
    camera_y = track['before_support'][:, 1, 3]
    pose_y = track['relative_height']
    speed = norm(np.diff(feet[:, :, ::2], axis=0)) * 30000
    near = (feet[1:, :, 1] < .03) & track['edge'][:, None]
    events = []

    def record(kind, start, stop, priority, **evidence):
        events.append(dict(kind=kind, start=int(start), stop=int(stop), priority=priority,
                           first_frame=int(source[start]) + 1, last_frame=int(source[stop-1]) + 1,
                           first_s=float(seconds[start]), last_s=float(seconds[stop-1]), **evidence))

    def motion(start, stop):
        values = speed[start:stop-1][near[start:stop-1]]
        return dict(slip_mm_s=float(values.mean()) if values.size else None, pairs=int(values.size),
                    slam_m=float(norm(slam[stop-1] - slam[start])), pelvis_m=float(norm(root[stop-1] - root[start])),
                    both_missing=int(both[start:stop].sum()), all_missing=int(no_suit[start:stop].sum()))

    def severe(row, scale):
        return (row['pairs'] > 0 and row['slip_mm_s'] > 150 and row['slam_m'] > .25 * scale
                and row['pelvis_m'] > .20 * scale)

    for kind, mask in [('map_guard', track['map_guard']), ('tracking_lost', ~valid & ~track['map_guard'])]:
        for start, stop in runs(mask):
            record(kind, start, stop, 'high', both_missing=int(both[start:stop].sum()))
    for index in np.flatnonzero(np.diff(track['map_segment'])) + 1:
        record('map_change', index, index+1, 'info')
    if status['hand_fit'] != 'FITTED':
        record('no_hand_fit', 0, len(valid), 'review', reason=status['hand_fit'], files=status['missing_hand_files'])
    for block in blocks(track):
        for left, right in runs(both[block]):
            start, stop = block.start + left, block.start + right
            details = motion(start, stop)
            signal = track['head_up'][start:stop]
            peaks = len(head_events(signal)) if np.isfinite(signal).all() else None
            priority = 'high' if severe(details, (stop-start)/30) else 'review'
            record('shank_gap', start, stop, priority, head_peaks=peaks, **details)
        for start in range(block.start, block.stop - 29, 30):
            stop = start + 30
            details = motion(start, stop)
            if severe(details, 1) and details['both_missing'] < 30:
                record('slip_window', start, stop, 'high', **details)
            camera = float(camera_y[stop-1] - camera_y[start])
            pose = float(pose_y[stop-1] - pose_y[start])
            if abs(camera - pose) > .08:
                record('height_disagreement', start, stop, 'review', camera_dy_m=camera,
                       posture_dy_m=pose, both_missing=details['both_missing'])
    events.sort(key=lambda row: (row['start'], row['kind']))
    gap_frames = sum(row['stop'] - row['start'] for row in events if row['kind'] == 'shank_gap')
    if gap_frames != status['both_missing'] or gap_frames != int((valid & both).sum()):
        raise ValueError('Incomplete shank gap audit')
    conflict = np.abs(camera_y[valid] - pose_y[valid]) * 1000
    return dict(events=events, counts=dict(Counter(row['kind'] for row in events)),
                long_gaps=sum(row['kind'] == 'shank_gap' and row['stop']-row['start'] >= 8 for row in events),
                high_gaps=sum(row['kind'] == 'shank_gap' and row['priority'] == 'high' for row in events),
                gap_frames=gap_frames, height_abs_mm_p50_p95=np.percentile(conflict, [50, 95]).tolist())


def main(output, body=None):
    folder = output.parent / 'final'
    status = json.loads((folder / 'status.json').read_text())
    model, mesh, _ = body if body is not None else anchor.skeleton()
    with np.load(folder / 'smplh.npz', allow_pickle=False) as data:
        track = dict(data)
    np.testing.assert_array_equal(track['betas'], mesh.beta.numpy().ravel())
    _, feet = skin(track, mesh, model)
    report = audit(track, feet, status)
    report.update(session=output.parent.name, status=status['status'], sensor=str(track['sensor']),
                  final_sha256=status['files']['smplh.npz'], valid=status['valid'], total=status['total'])
    (output / 'events.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    report.pop('events')
    (output / 'status.json').write_text(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main(Path(sys.argv[2]))
