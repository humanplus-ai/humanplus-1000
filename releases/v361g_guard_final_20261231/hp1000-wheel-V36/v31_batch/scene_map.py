import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def sample_camera(track, query):
    ticks = track['timestamps_utc_ns']
    right = np.searchsorted(ticks, query).clip(0, len(ticks)-1)
    left = np.where(ticks[right] == query, right, np.maximum(right-1, 0))
    gap = ticks[right]-ticks[left]
    valid = track['tracking_valid'][left] & track['tracking_valid'][right]
    valid &= (query >= ticks[left]) & (query <= ticks[right]) & (gap <= 50000000)
    valid &= track['map_segment'][left] == track['map_segment'][right]
    between = left != right
    valid[between] &= track['edge'][left[between]]
    camera = np.repeat(np.eye(4)[None], len(query), axis=0)
    if valid.any():
        start = track['camera_world'][left[valid]]
        stop = track['camera_world'][right[valid]]
        alpha = (query[valid]-ticks[left[valid]]) / np.maximum(gap[valid], 1)
        delta = start[:,:3,:3].transpose(0,2,1) @ stop[:,:3,:3]
        vector = Rotation.from_matrix(delta).as_rotvec() * alpha[:,None]
        camera[valid,:3,:3] = start[:,:3,:3] @ Rotation.from_rotvec(vector).as_matrix()
        camera[valid,:3,3] = start[:,:3,3] + alpha[:,None]*(stop[:,:3,3]-start[:,:3,3])
    return camera, valid


def align_points(track, trajectory, world, keys, points, transforms):
    if keys.shape[1] < 10 or points.shape[1] < 8 or not np.isfinite(keys).all():
        raise ValueError('Incomplete ORB keyframe export')
    stamps = trajectory['time_s'].numpy()
    right = np.searchsorted(stamps, keys[:,2]).clip(1,len(stamps)-1)
    frames = right - (abs(stamps[right-1]-keys[:,2]) <= abs(stamps[right]-keys[:,2])).astype(int)
    camera, valid = sample_camera(track, trajectory['utc_ns'].numpy()[frames])
    valid &= (abs(stamps[frames]-keys[:,2]) < .0001) & (trajectory['tracking_state'].numpy()[frames] == 2)
    if 'map_id' in trajectory:
        valid &= trajectory['map_id'].numpy()[frames] == keys[:,1]
    lookup = {(int(key),int(group)):index for index,(key,group) in enumerate(keys[:,:2]) if valid[index]}
    if len(lookup) != valid.sum():
        raise ValueError('Ambiguous keyframe IDs')
    finite = np.flatnonzero(np.isfinite(points[:,:8]).all(1))
    indices = np.array([lookup.get((int(key),int(group)),-1) for key,group in points[finite][:,[5,3]]],dtype=int)
    accepted = np.flatnonzero(indices >= 0)
    order = accepted[np.argsort(frames[indices[accepted]],kind='stable')]
    rows = finite[order]
    observations = indices[order]
    rotations = Rotation.from_quat(keys[:,6:10]).as_matrix()
    local = np.einsum('ni,nij->nj',points[rows,:3]-keys[observations,3:6],rotations[observations])
    good = local[:,2] > 0
    rows, observations, local = rows[good], observations[good], local[good]
    native = np.empty_like(local)
    for group in np.unique(points[rows,3]):
        mask = points[rows,3] == group
        warp = world @ np.asarray(transforms.get(str(int(group)),np.eye(4)))
        native[mask] = points[rows[mask],:3] @ warp[:3,:3].T + warp[:3,3]
    target = camera[observations]
    scene = np.einsum('nij,nj->ni',target[:,:3,:3],local) + target[:,:3,3]
    if not np.isfinite(scene).all() or not np.isfinite(native).all():
        raise ValueError('Nonfinite scene geometry')
    return dict(map_xyz=scene.astype('f4'), map_native_xyz=native.astype('f4'),
                map_source_frame=frames[observations], map_point_index=rows,
                map_uv=points[rows,6:8].astype('f4'),map_camera_xyz=local.astype('f4'))


def export_scene(track, orb, load):
    keys = orb/'slam_keyframe_table.txt'
    points = orb/'slam_map_points_detail.txt'
    if not keys.is_file() or not points.is_file():
        return dict(status='NO_KEYFRAME_EXPORT', points=0)
    try:
        trajectory = load(orb/'slam_trajectory.pt')
        world = load(orb/'slam_world_alignment.pt')['world_transform'].numpy()
        transforms = json.loads((orb/'slam_metadata.json').read_text())['atlas_stitch'].get('map_transforms',{})
        result = align_points(track, trajectory, world, np.loadtxt(keys,ndmin=2), np.loadtxt(points,ndmin=2), transforms)
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, EOFError, RuntimeError) as error:
        return dict(status='INVALID_MAP_EXPORT', points=0, reason=str(error)[:200])
    track.update(result)
    frames = result['map_source_frame']
    return dict(status='OBSERVATION_ALIGNED' if frames.size else 'NO_MATCH', points=len(frames),
                keyframes=int(np.unique(frames).size))


def floor_delta(points, pose, rng):
    points = points @ pose[:3,:3].T
    height = pose[1,3]
    points = points[np.isfinite(points).all(1) & (abs(points[:,1]+height) < .55)]
    if len(points) < 650:
        return None
    first, second, third = points[rng.integers(len(points), size=(3,300))]
    normals = np.cross(second-first, third-first)
    normals /= np.maximum(1.e-8, np.linalg.norm(normals,axis=1,keepdims=True))
    normals *= np.sign(normals[:,1,None])
    offsets = -(first*normals).sum(1)
    accept = (normals[:,1] > np.cos(np.deg2rad(25))) & (abs(offsets-height) < .28)
    if not accept.any():
        return None
    normals, offsets = normals[accept], offsets[accept]
    score = (abs(points[::8] @ normals.T + offsets) < .04).sum(0)
    best = score.argmax()
    normal, offset = normals[best], offsets[best]
    for radius in (.055,.04):
        group = points[abs(points @ normal+offset) < radius]
        if len(group) < max(650,.18*len(points)):
            return None
        values, vectors = np.linalg.eigh(np.cov(group.T))
        if values[1] < .035 or values[2] < .09:
            return None
        normal = vectors[:,0]*np.sign(vectors[1,0])
        offset = -np.median(group @ normal)
    if normal[1] < np.cos(np.deg2rad(25)) or abs(offset-height) > .28:
        return None
    axis = np.cross(normal,[0.,1.,0.])
    length = np.linalg.norm(axis)
    vector = axis * (np.arctan2(length,normal[1])/max(length,1.e-8))
    return np.r_[vector, offset-height]


def register_floor(track, camera_matrix, frames, times, depths, map_times):
    keys = track['map_source_frame']
    allowed = ~np.isin(frames, keys)
    vertical, horizontal = np.mgrid[:600:6,:960:6]
    rays = np.stack([horizontal,vertical,np.ones_like(vertical)],axis=2) @ np.linalg.inv(camera_matrix).T
    poses, valid = sample_camera(track,times)
    rng = np.random.default_rng(0)
    evidence = np.full((len(times),4),np.nan)
    for index in np.flatnonzero(allowed & valid):
        depth = depths(index)
        usable = np.isfinite(depth) & (depth > .3) & (depth < 3.8)
        delta = floor_delta(rays[usable]*depth[usable,None], poses[index], rng)
        if delta is not None:
            evidence[index] = delta
    ticks = track['timestamps_utc_ns']
    blocks = np.r_[0,np.cumsum(~track['edge'])]
    groups = blocks[np.searchsorted(ticks,times).clip(max=len(ticks)-1)]
    corrections = np.zeros((len(ticks),4))
    confidence = np.zeros(len(ticks))
    good = np.flatnonzero(np.isfinite(evidence[:,0]))
    for index in good:
        nearby = good[(abs(times[good]-times[index]) <= 1100000000) & (groups[good] == groups[index])]
        if len(nearby) < 2:
            continue
        median = np.median(evidence[nearby],axis=0)
        if abs(median[3]-evidence[index,3]) > .12 or np.linalg.norm(median[:3]-evidence[index,:3]) > .25:
            continue
        left,right = np.searchsorted(ticks,times[index]+np.array([-1000000000,1000000000]))
        rows = np.arange(left,right)
        rows = rows[(blocks[rows]==groups[index]) & track['tracking_valid'][rows]]
        weight = np.exp(-.5*((ticks[rows]-times[index])/320000000.)**2)
        corrections[rows] += weight[:,None]*evidence[index]
        confidence[rows] += weight
    corrections /= np.maximum(confidence[:,None],.55)
    scene = track['camera_world'].copy()
    scene[:,:3,:3] = Rotation.from_rotvec(corrections[:,:3]).as_matrix() @ scene[:,:3,:3]
    scene[:,1,3] += corrections[:,3]
    camera, covered = sample_camera(dict(track,camera_world=scene),map_times)
    if not covered.all():
        raise ValueError('A map observation has no supported camera pose')
    xyz = np.einsum('nij,nj->ni',camera[:,:3,:3],track['map_camera_xyz']) + camera[:,:3,3]
    return dict(scene_camera=scene, map_ground_xyz=xyz.astype('f4'), floor_weight=confidence,
                floor_samples=frames, floor_delta=evidence, map_point_index=track['map_point_index'])


def register_file(body, processed, output):
    import h5py
    with np.load(body,allow_pickle=False) as source:
        track = {key:source[key] for key in ('camera_world','timestamps_utc_ns','tracking_valid','edge',
                 'map_segment','map_source_frame','map_camera_xyz','map_point_index','source_frame_index','video_frame_index','formal_ns')}
    prefix = track['source_frame_index']-track['video_frame_index']
    if not np.all(prefix == prefix[0]):
        raise ValueError('Inconsistent camera prefix')
    path = processed/'release/depth_full_float32.h5'
    clock = np.load(str(path)+'.utc.npy')
    rows = np.asarray(track['map_source_frame']) - int(prefix[0])
    if rows.ndim != 1 or not np.isfinite(rows).all() or np.any(rows != rows.astype(np.int64)):
        raise ValueError('Invalid map source frame index')
    rows = rows.astype(np.int64, copy=False)
    if len(clock) == 0 or np.any((rows < 0) | (rows >= len(clock))):
        raise ValueError('Map frame outside formal depth clock')
    mask = np.load(str(path)+'.filled.npy')
    np.testing.assert_array_equal(clock[track['video_frame_index']]-clock[0],track['formal_ns'])
    indices = np.arange(0,len(clock),15)
    indices = indices[mask[indices]]
    intrinsic = json.loads((processed/'stereo_calibration.json').read_text())['rectification']['camera_matrix']
    with h5py.File(path,'r') as data:
        if data.attrs['unit'] != 'm' or data['depth'].shape != (len(clock),600,960):
            raise ValueError('Invalid stereo depth grid')
        registered = register_floor(track, intrinsic, indices+prefix[0], clock[indices],
                                    lambda index:data['depth'][indices[index]][::6,::6],
                                    clock[rows])
    with output.open('xb') as stream:
        np.savez_compressed(stream, **registered)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('body',type=Path)
    parser.add_argument('processed',type=Path)
    parser.add_argument('output',type=Path)
    arguments = parser.parse_args()
    register_file(arguments.body, arguments.processed, arguments.output)
