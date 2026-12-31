import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v29_gait'))
if __name__ == '__main__':
    os.environ['OUT'] = sys.argv[3]

import anchor
from contact import improve
from rebuild import rebuild


def timeline():
    trajectory = anchor.load(anchor.ORB / 'slam_trajectory.pt')
    metadata = json.loads((anchor.ORB / 'slam_metadata.json').read_text())
    if metadata.get('online_checkpoint') or trajectory.get('pose_source') == 'online_checkpoint':
        raise ValueError('SLAM trajectory is a provisional checkpoint')
    ticks = trajectory['utc_ns'].numpy()
    prefix = metadata['calibration_prefix_frames'] if metadata['include_calibration_prefix'] else 0
    if not 0 <= prefix < len(ticks) - 1 or not (np.diff(ticks) > 0).all():
        raise ValueError('Invalid formal clock')
    np.testing.assert_array_equal(trajectory['video_frame_offset'].numpy(), np.arange(len(ticks)))
    cuts = np.isin(np.arange(len(ticks)), trajectory['atlas_stitch'].get('reset_frames', []))
    if 'map_id' in trajectory:
        cuts[1:] |= np.diff(trajectory['map_id'].numpy()) != 0
    cuts[0] = False
    return ticks, prefix, cuts


def hands(ticks, prefix):
    directory = Path(os.environ['OUT'])
    missing = [name for name in ('input.json', 'mano.npz') if not (directory / name).is_file()]
    if not missing:
        hand = anchor.get()
        if hand['indices'][0] != prefix:
            raise ValueError('ViDiHand2 and SLAM disagree on formal start')
        return hand, missing
    indices = np.arange(prefix, len(ticks))
    shape = (len(indices), 2)
    return dict(indices=indices, utc=ticks[prefix:], good=np.zeros(shape, bool),
                presence=np.zeros(shape), joints3d_fit=np.zeros((*shape, 21, 3))), missing


def boundary_mask(ticks, cuts, utc, valid):
    maps = cuts.cumsum()
    right = np.searchsorted(ticks, utc).clip(1, len(ticks) - 1)
    between = (ticks[right - 1] < utc) & (utc < ticks[right])
    excluded = valid & between & cuts[right]
    continuous = valid & ~excluded
    nearest = anchor.nearest(ticks, utc)
    excluded[1:] |= continuous[1:] & continuous[:-1] & (np.diff(maps[nearest]) != 0)
    return excluded


def prepare_body(mesh, model, rest, hand, ticks, cuts):
    original = anchor.camera_clock

    def guarded_clock(utc, mapping):
        camera, valid = original(utc, mapping)
        excluded = boundary_mask(ticks, cuts, utc, valid)
        camera[excluded] = np.eye(4)
        return camera, valid & ~excluded

    if cuts.any():
        anchor.camera_clock = guarded_clock
    try:
        track, stats = rebuild(mesh, model, rest, hand)
    finally:
        anchor.camera_clock = original
    utc = track['timestamps_utc_ns']
    valid = track['tracking_valid']
    if cuts.any():
        _, raw_valid = original(utc, np.eye(4))
        track['map_guard'] = raw_valid & ~valid
    else:
        track['map_guard'] = np.zeros_like(valid)
    track['map_segment'] = cuts.cumsum()[anchor.nearest(ticks, utc)]
    track['formal_ns'] = hand['utc'][track['video_frame_index']] - hand['utc'][0]
    if np.any(valid[1:] & valid[:-1] & ~track['edge']):
        raise ValueError('Unisolated discontinuity')
    return track, stats


def finalize(path, mesh, model, rest, hand):
    def load_base():
        with np.load(path, allow_pickle=False) as data:
            track = dict(data)
        np.testing.assert_allclose(track['betas'], mesh.beta.numpy().ravel(), atol=1e-7)
        np.testing.assert_array_equal(hand['indices'][track['video_frame_index']], track['source_frame_index'])
        return track

    track = load_base()
    refit = bool(track['visible'].any())
    reason = None if refit else 'NO_VISIBLE_HANDS'
    if refit:
        initial = {name: track[name].copy() for name in ('hand_pose_matrices', 'root_translation', 'camera_world')}
    stats = improve(track, mesh, model, rest, hand, refit)
    if refit:
        from mount_joint import refine
        track = refine(track, initial, mesh, model, rest, hand, stats)
    else:
        stats['mount_joint'] = 'SKIPPED_NO_VISIBLE_HANDS'
        track['predicted'] = np.zeros_like(track['visible'])
        track['goal'] = np.full((*track['visible'].shape, 3), np.nan)
    stats['hand_fit'] = reason or 'FITTED'
    return track, stats


def main(stage, output, body=None):
    torch.set_num_threads(2)
    ticks, prefix, cuts = timeline()
    hand, missing = hands(ticks, prefix)
    model, mesh, rest = body if body is not None else anchor.skeleton()
    if stage == 'prepare':
        track, stats = prepare_body(mesh, model, rest, hand, ticks, cuts)
        name = 'base.npz'
    else:
        track, stats = finalize(output.parent / 'prepare/base.npz', mesh, model, rest, hand)
        from scene_map import export_scene
        stats['scene_map'] = export_scene(track, anchor.ORB, anchor.load)
        name = 'smplh.npz'
    valid = track['tracking_valid']
    for field in ('pose_matrices', 'hand_pose_matrices', 'root_translation', 'camera_world', 'sole_y'):
        if not np.isfinite(track[field][valid]).all():
            raise ValueError('Nonfinite valid frame in ' + field)
    np.testing.assert_allclose(track['sole_y'][valid].min(1), 0., atol=2e-6)
    gaps = track['gap_seconds'] > .2
    both = gaps[:, 5:7].all(1) & valid
    degraded = missing or both.any() or not track['visible'].any() or stats.get('fallback') or stats.get('hand_fit') == 'HAND_FIT_CUDA_OOM'
    status = 'PARTIAL' if not valid.all() else 'DEGRADED' if degraded else 'SUCCESS'
    stats.update(status=status, valid=int(valid.sum()), total=len(valid), both_missing=int(both.sum()),
                 all_missing=int((gaps.all(1) & valid).sum()), visible=int(track['visible'].sum()),
                 missing_hand_files=missing, map_guard=int(track['map_guard'].sum()))
    np.savez(output / name, **track)
    (output / 'status.json').write_text(json.dumps(stats, allow_nan=False))


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]))
