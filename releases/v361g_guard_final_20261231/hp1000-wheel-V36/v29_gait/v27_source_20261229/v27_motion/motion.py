import numpy as np
from scipy.ndimage import distance_transform_edt

from anchor import body, norm, project, smooth
from hand_residual_pilot.pilot import trend_predictions


def blocks(track):
    valid,edge = track['tracking_valid'],track['edge']
    return [slice(start,stop+1) for start,stop in zip(np.flatnonzero(valid & ~np.r_[False,edge]),
                                                    np.flatnonzero(valid & ~np.r_[edge,False]))]


def rotate(rotation,points):
    return (rotation @ points[...,None])[...,0]


def unit(points):
    return points/np.maximum(norm(points)[...,None],1.e-10)


def gap_targets(track,side,prior,rotation,wrist,palm,enabled):
    visible = track['visible'][:,side]
    predicted = np.zeros(len(visible),bool)
    boundary = np.zeros(len(visible))
    for block in blocks(track):
        mask = visible[block]
        switch = np.r_[False,mask[:-1]!=mask[1:]]
        if switch.any():
            boundary[block] = np.exp(-.5*(distance_transform_edt(~switch)/4.)**2)
        if not enabled:
            continue
        anchors = np.flatnonzero(mask)+block.start
        for index in np.flatnonzero(np.diff(anchors)>1):
            first,last = anchors[index:index+2]
            if last-first>151:
                continue
            if first==block.start or last+1>=block.stop or not (visible[first-1] and visible[last+1]):
                continue
            if max(norm(wrist[first]-wrist[first-1]),norm(wrist[last+1]-wrist[last]))>.10:
                continue
            region = slice(first,last+1)
            weight = np.linspace(0.,1.,last-first+1)[None,:,None]
            endpoints = [first,last]
            estimates = trend_predictions(prior[None,region],rotation[None,region],wrist[None,endpoints],palm[None,endpoints],weight)
            _,positions,rotations = next(item for item in estimates if item[0]=='trend_half')
            interior = slice(first+1,last)
            wrist[interior] = positions[0,1:-1]
            palm[interior] = rotations[0,1:-1]
            predicted[interior] = True
    assert not (predicted & visible).any()
    return predicted,boundary


def align(source,destination):
    return body.align(source.reshape(-1,3),destination.reshape(-1,3)).reshape(source.shape[:-1]+(3,3))


def seed(track,mesh,observed,enabled):
    local = track['pose_matrices'].copy()
    initial = track['initial_local']
    prior = initial[:,16:22].astype(float)
    for block in blocks(track):
        prior[block] = project(smooth(prior[block],1.8))
    local[:,16:22] = prior
    world,joints = body.forward(local,track['root_translation'],mesh.offset,mesh.parent)
    camera = track['camera_world']
    chest = world[:,9].swapaxes(1,2)
    to_local = chest @ camera[:,:3,:3]
    shoulder = joints[:,16:18]
    upper = (joints[:,18:20]-shoulder) @ world[:,9]
    lower = (joints[:,20:22]-joints[:,18:20]) @ world[:,9]
    original = upper+lower
    original_rot = chest[:,None] @ world[:,20:22]
    wrist,palm = original.copy(),original_rot.copy()
    predicted = np.zeros_like(track['visible'])
    boundary = np.zeros_like(predicted,dtype=float)
    for side in range(2):
        use = track['visible'][:,side]
        target = observed[use,side]
        wrist[use,side] = rotate(to_local[use],target[:,0])+rotate(chest[use],camera[use,:3,3]-shoulder[use,side])
        fingers = target[:,1:16:3]-target[:,:1]
        palm[use,side] = to_local[use] @ project(fingers.swapaxes(1,2) @ mesh.offset[22+15*side:37+15*side:3])
        predicted[:,side],boundary[:,side] = gap_targets(track,side,original[:,side],original_rot[:,side],wrist[:,side],palm[:,side],enabled)
    transport = align(original,wrist)
    direction = unit(wrist)
    bent = rotate(transport,upper)
    transverse = bent-direction*(direction*bent).sum(-1,keepdims=True)
    fallback = rotate(transport,rotate(chest[:,None] @ world[:,16:18],np.array([0.,0.,-1.])))
    fallback -= direction*(direction*fallback).sum(-1,keepdims=True)
    pole = unit(transverse+unit(fallback)*np.maximum(.025-norm(transverse),0.)[...,None])
    length = np.clip(norm(wrist),.12,norm(upper)+norm(lower)-.002)
    along = (length**2+norm(upper)**2-norm(lower)**2)/(2*length)
    arm = direction*along[...,None]+pole*np.sqrt(np.maximum(0,norm(upper)**2-along**2))[...,None]
    forearm = direction*length[...,None]-arm
    humerus = align(bent,arm) @ transport @ chest[:,None] @ world[:,16:18]
    radius = align(rotate(transport,lower),forearm) @ transport @ chest[:,None] @ world[:,18:20]
    local[:,16:18] = (chest[:,None] @ world[:,13:15]).swapaxes(-1,-2) @ humerus
    local[:,18:20] = humerus.swapaxes(-1,-2) @ radius
    local[:,20:22] = radius.swapaxes(-1,-2) @ palm
    active = predicted | track['visible']
    for block in blocks(track):
        for side in range(2):
            selected = slice(16+side,22,2)
            rotations = local[block,selected]
            weight = active[block,side,None,None,None].astype(float)
            rotations[:] = project(smooth(rotations*weight,1.6)+.32*(1-smooth(weight,2.5))*prior[block,side::2])
    goal = rotate(to_local[:,None].swapaxes(-1,-2),wrist)+(shoulder-camera[:,None,:3,3]) @ camera[:,:3,:3]
    return local,prior,goal,to_local[:,None].swapaxes(-1,-2) @ palm,predicted,boundary
