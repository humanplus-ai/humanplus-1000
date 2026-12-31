import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
DATA = RUN/'fresh'
CACHE = HERE/'cache'
WORK = Path(os.environ['W'])
sys.path[:0] = [str(path) for path in (RUN.parent/'v18_vi', RUN.parent/'v23_blue5_hiphi',
    WORK/'v94_stance/repo/scripts/smpl_v94_stance', Path(os.environ['V8'])/'src', RUN)]
from evidence import TIPS, geometry
from panel_assets import motion
from run import KEYS
from solve import body, MODEL, DIGEST, smooth, parts, project
import observations_v8


def rig_arrays(model, beta, feet):
    vertices = model['v_template'] + model['shapedirs'] @ beta
    joints = model['J_regressor'] @ vertices
    selected = np.concatenate((TIPS.ravel(), *feet))
    weights = model['weights'][selected]
    bones = np.argsort(-weights, axis=1)[:, :8]
    weights = np.take_along_axis(weights, bones, axis=1)
    weights /= weights.sum(1, keepdims=True)
    return (model['kintree_table'][0].astype(int), joints-joints[0], vertices[selected]-joints[0],
            weights, bones, model['posedirs'][selected].reshape(-1,459).T, len(feet[0]))


def geometry_blocks(roots, pose, rig):
    groups = [geometry(roots[start:start+256],pose[start:start+256],rig) for start in range(0,len(roots),256)]
    return [np.concatenate(values) for values in zip(*groups)]


def measure(hands, target, observed, camera, matrix, feet):
    predicted = (hands-camera[:,None,None,:3,3]) @ camera[:,None,:3,:3]
    difference = predicted-target
    distance = np.linalg.norm(difference,axis=-1)*1000
    relative = np.linalg.norm(difference[:,:,1:]-difference[:,:,:1],axis=-1)*1000
    def pixel(points):
        projected = points @ matrix.T
        return projected[...,:2]/np.where(projected[...,2:]>.04,projected[...,2:],np.nan)
    pixels = np.linalg.norm(pixel(predicted)-pixel(target),axis=-1)
    values = np.stack([distance.mean(2),pixels.mean(2),distance[:,:,0],pixels[:,:,0],
                       difference[:,:,0,2]*1000,distance[:,:,16:].mean(2),relative.mean(2)],axis=-1)
    values[~observed] = np.nan
    return np.c_[feet*100,values.reshape(len(feet),14)].astype('<f4')


def raw_slam(session, video):
    folder = session/'orbslam3'
    track = observations_v8.load(folder/'slam_trajectory.pt')
    assert track['pose_source']=='shutdown_reference_keyframes'
    transform = observations_v8.load(folder/'slam_world_alignment.pt')['world_transform'].numpy()
    indices = video['indices']
    available = indices < len(track['utc_ns'])
    rows = indices[available]
    np.testing.assert_array_equal(track['video_frame_offset'].numpy()[rows],rows)
    np.testing.assert_array_equal(track['utc_ns'].numpy()[rows],video['utc'][available])
    poses = transform @ track['camera_world'].numpy()[rows]
    valid = (track['tracking_state'].numpy()[rows]==2) & np.isfinite(poses).all((1,2))
    native = np.full((len(indices),3),np.nan,dtype='<f4')
    native[np.flatnonzero(available)[valid]] = poses[valid,:3,3]
    info = json.loads((folder/'slam_world_alignment.json').read_text())
    board = info['world_alignment']['mocap_world_definition']['mocap_board']
    resets = track['atlas_stitch'].get('reset_frames',[])
    breaks = np.isin(indices,resets)
    if 'map_id' in track:
        breaks[np.flatnonzero(available)[1:]] |= np.diff(track['map_id'].numpy()[rows])!=0
    return native,board,breaks


def pack(key, model):
    session, = (DATA/'processed').glob('*_'+key)
    observations_v8.P = session
    observations_v8.V = DATA/'vidi'/session.name
    video = observations_v8.get()
    track = dict(np.load(session/'solve5/smplh.npz'))
    item = json.loads((DATA/'panel'/f'{key}.json').read_text())
    rows = track['video_frame_index']
    valid = track['tracking_valid']
    count = len(rows)
    np.testing.assert_array_equal(rows,item['vi'])
    np.testing.assert_array_equal(video['indices'][rows],track['source_frame_index'])
    np.testing.assert_array_equal(valid,item['valid'])
    matrix = video['rectified_K']
    native,board,breaks = raw_slam(session,video)
    rig = rig_arrays(model,track['betas'],item['allfeet'])
    buffer = gzip.decompress((DATA/'panel'/f'{key}_ref.gz').read_bytes())
    anchor_root = np.frombuffer(buffer,'<f4',3*count).reshape(-1,3)
    quats = np.frombuffer(buffer,'<i2',offset=12*count).reshape(count,52,4).cumsum(0,dtype='<i2')
    anchor_pose = Rotation.from_quat(quats.reshape(-1,4)).as_matrix().reshape(count,52,3,3)
    anchor_camera = track['native_camera'].copy()
    for block in parts(valid):
        anchor_camera[block,:3,:3] = project(smooth(anchor_camera[block,:3,:3],.85))
        anchor_camera[block,:3,3] = smooth(anchor_camera[block,:3,3],1.25)
    target = video['joints3d_fit'][rows]
    observed = video['good'][rows] & valid[:,None]
    hand = track['hand_pose_matrices'].reshape(count,30,3,3)
    final_root = track['root_translation']
    cameras,stats = [],[]
    for tag in ('ref','support','new'):
        roots = anchor_root if tag=='ref' else final_root.copy()
        camera = anchor_camera if tag=='ref' else track['camera_world'].copy()
        pose = anchor_pose if tag=='ref' else np.concatenate([track['support_pose' if tag=='support' else 'pose_matrices'][:,:22],hand],axis=1)
        joints,hands,feet,head = geometry_blocks(roots,pose,rig)
        if tag=='support':
            delta = np.where(valid,-feet[:,:,1].min(1),0)
            roots[:,1] += delta
            camera[:,1,3] += delta
            hands[:,:,:,1] += delta[:,None,None]
            joints[:,:,1] += delta[:,None]
            feet[:,:,1] += delta[:,None]
            (CACHE/f'{key}_support.gz').write_bytes(motion(pose,roots,hand))
        else:
            np.testing.assert_allclose(feet[valid,:,1]*1000,np.array(item[tag])[valid],atol=.2,rtol=0)
        center = joints[:,15]+head @ track['head_camera'][:3,3]
        np.testing.assert_allclose(center[valid],camera[valid,:3,3],atol=.0002,rtol=0)
        stats.append(measure(hands,target,observed,camera,matrix,feet[:,:,1]))
        cameras.append(camera[:,:3,:].astype('<f4'))
    flags = np.c_[video['good'],breaks].astype('u1')
    hands3 = np.where(video['good'][:,:,None,None],video['joints3d_fit'],0)
    hands3 = np.rint(hands3*2000).astype('<i2')
    selected = track['visible'] & (track['hand_gain']>0)
    with gzip.open(CACHE/f'{key}_inspect.gz','wb',compresslevel=3) as stream:
        for array in [native,*cameras,*stats,hands3,flags,selected.astype('u1')]:
            stream.write(array.tobytes())
    item.update(prefix=int(video['indices'][0]),mount=track['head_camera'].tolist(),board=board,
                K=matrix.tolist(),depth=np.load(DATA/'panel'/f'{key}_depth.npy').tolist(),
                slam_count=int(np.isfinite(native[:,0]).sum()),start=int(rows[np.flatnonzero(valid)[0]]))
    assert len(item['depth'])==len(item['utc_ms'])==len(native)
    (CACHE/f'{key}.json').write_text(json.dumps(item,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    print(key,count,len(native),item['slam_count'],int(breaks.sum()),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    CACHE.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    model = body.load_model(MODEL,DIGEST)
    for key in KEYS:
        pack(key,model)
