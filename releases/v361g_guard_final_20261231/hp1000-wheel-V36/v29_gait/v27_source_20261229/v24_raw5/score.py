import json
from pathlib import Path
import sys

import numpy as np


def norm(value):
    return np.linalg.norm(value,axis=-1)


def skin(track,mesh,model):
    local = np.concatenate((track['pose_matrices'][:,:22],track['hand_pose_matrices'].reshape(-1,30,3,3)),axis=1)
    world = local.copy()
    joints = np.zeros(local.shape[:2]+(3,))
    joints[:,0] = track['root_translation']
    rest = model['v_template'] + model['shapedirs'] @ track['betas']
    bind = model['J_regressor'] @ rest
    for joint in range(1,52):
        parent = mesh.parent[joint]
        world[:,joint] = world[:,parent] @ local[:,joint]
        joints[:,joint] = joints[:,parent]+world[:,parent] @ (bind[joint]-bind[parent])
    chosen = mesh.sample
    delta = (local[:,1:]-np.eye(3)).reshape(len(local),459) @ model['posedirs'][chosen].reshape(-1,459).T
    posed = rest[chosen]+delta.reshape(-1,48,3)
    weights = model['weights'][chosen]
    feet = np.zeros_like(posed)
    for joint in np.flatnonzero(weights.max(0)>0):
        rows = np.flatnonzero(weights[:,joint]>0)
        points = (posed[:,rows]-bind[joint]) @ world[:,joint].swapaxes(1,2)+joints[:,joint,None]
        feet[:,rows] += weights[None,rows,joint,None]*points
    return joints[:,:22],feet


def summary(items):
    jerk,acceleration,penetration,unsupported,speed = [np.concatenate(values) for values in zip(*items)]
    return dict(frames=len(unsupported),jerk_samples=jerk.size,acc_samples=acceleration.size,
        floor_samples=penetration.size,near_pairs=speed.size,
        J95=float(np.quantile(jerk,.95,method='inverted_cdf')),
        A50=float(np.quantile(acceleration,.50,method='inverted_cdf')),
        P95_mm=float(np.quantile(penetration,.95,method='inverted_cdf')),
        unsupported_pct=float(np.mean(unsupported)*100),drift_mm_s=float(speed.mean()))


def samples(output,name,track,mesh,model):
    joints,feet = skin(track,mesh,model)
    valid = track['tracking_valid']
    blocks = np.flatnonzero(np.diff(np.r_[False,valid,False])).reshape(-1,2)
    values = []
    for start,stop in blocks:
        series = joints[start:stop]
        average = sum(series[offset:offset+len(series)-4] for offset in range(5))/5 if len(series)>=5 else series[:0]
        jerk = norm(np.diff(average,3,axis=0))*30**3
        acceleration = norm(np.diff(series,2,axis=0))*30**2
        height = feet[start:stop,:,1]
        near = height<.03
        speed = norm(np.diff(feet[start:stop,:,::2],axis=0))*30000
        values.append((jerk.ravel(),acceleration.ravel(),np.maximum(0,-height).ravel()*1000,~near.any(1),speed[near[1:]]))
    pooled = [np.concatenate(group) for group in zip(*values)]
    np.savez(output/f'{name}.npz',*pooled)
    print(name,summary([pooled]),flush=True)


def report(folder,label):
    from run import KEYS
    result = {}
    for name in ['anchor','support','final']:
        groups = {}
        for key in KEYS:
            session, = (folder/'processed').glob('*_'+key)
            with np.load(session/label/'smplh.npz') as track:
                sensor = str(track['sensor'])
            with np.load(session/label/f'{name}.npz') as data:
                for group in [key,'development' if key in KEYS[:2] else 'review',sensor,'all']:
                    groups.setdefault(group,[]).append(list(data.values()))
        result[name] = {group:summary(items) for group,items in groups.items()}
    print(json.dumps(result['final'],indent=2))
    with (folder/f'{label}_hiphi.json').open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    return result


if __name__=='__main__':
    report(Path(sys.argv[1]),sys.argv[2])
