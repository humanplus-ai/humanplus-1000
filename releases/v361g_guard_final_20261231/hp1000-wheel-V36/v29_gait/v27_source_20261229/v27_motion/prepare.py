import os
import time
from pathlib import Path

import numpy as np
import torch

from anchor import FOLDER, align, body, get, mesh_data, norm, pack, project, samples, skeleton, smooth, support
from pack import raw_slam


ROOT = Path(__file__).resolve().parent
KEY = FOLDER.name[-6:]
SESSION = ROOT/'processed'/FOLDER.name
OUT = ROOT/os.environ.get('EXPERIMENT','candidate')/'processed'/FOLDER.name


def segments(track, hand):
    valid = track['tracking_valid']
    rows = track['video_frame_index']
    maps = raw_slam(FOLDER,hand)[2].cumsum()[rows]
    edge = valid[1:] & valid[:-1] & (np.diff(maps)==0) & (np.diff(track['timestamps_utc_ns'])<50000000)
    starts = np.flatnonzero(valid & ~np.r_[False,edge])
    stops = np.flatnonzero(valid & ~np.r_[edge,False])+1
    return [slice(start,stop) for start,stop in zip(starts,stops)],edge


def visibility(track,hand):
    rows = track['video_frame_index']
    sync = abs(hand['utc'][rows]-track['timestamps_utc_ns'])<=20000000
    return (track['tracking_valid'] & sync)[:,None] & hand['good'][rows] & (hand['presence'][rows]>.75)


def adjust(track,hand,mesh):
    pose = track['pose_matrices']
    initial = track['initial_local']
    mount = track['head_camera']
    camera = track['camera_world']
    rows = track['video_frame_index']
    visible = visibility(track,hand)
    blocks,edge = segments(track,hand)
    track.update(visible=visible,edge=edge)
    wrist = np.where(visible[...,None],hand['joints3d_fit'][rows,:,0],0.)
    offset = wrist @ mount[:3,:3].T + mount[:3,3]
    correction = np.zeros((len(rows),3))
    differences = []
    for block in blocks:
        local = pose[block]
        prior = project(smooth(initial[block,:22].astype(float),2.1))
        parent = local[:,13:15] @ prior[:,16:18]
        arms = local[:,13:15] @ mesh.offset[16:18,:,None] + parent @ mesh.offset[18:20,:,None]
        arms += parent @ prior[:,18:20] @ mesh.offset[20:22,:,None]
        arms = arms[...,0]+mesh.offset[13:15]
        neck = local[:,12]
        relative = neck @ local[:,15]
        residual = body.vectors((prior[:,12] @ prior[:,15]) @ relative.swapaxes(1,2))
        bias = smooth(residual,10.)
        bias *= np.minimum(1.,np.deg2rad(18)/np.maximum(norm(bias),1e-8))[:,None]
        def targets(weight):
            half = body.matrices(weight*bias*.5) @ neck
            head = mesh.offset[12] + half @ mesh.offset[15]
            return head[:,None] + offset[block] @ (body.matrices(weight*bias) @ relative).swapaxes(1,2)
        original = targets(0.)
        delta = targets(1.)-original
        error = arms-original
        evidence = visible[block]/np.hypot(1.,norm(error)/.22)
        numerator = smooth(((error*delta).sum(-1)*evidence).sum(1),12.)
        denominator = smooth(((delta*delta).sum(-1)*evidence).sum(1),12.)
        weight = smooth(np.clip((numerator+.004)/(denominator+.012),0.,1.),5.)[:,None]
        change = weight*bias
        correction[block] = change
        differences.append(np.stack([norm(error),norm(arms-targets(weight)),norm(arms-targets(1.))],-1)[visible[block]])
        local[:,12] = body.matrices(.5*change) @ neck
        local[:,15] = local[:,12].swapaxes(1,2) @ body.matrices(change) @ relative
    world,joints = body.forward(pose,np.zeros((len(rows),3)),mesh.offset,mesh.parent)
    mask = track['tracking_valid']
    camera[mask,:3,:3] = world[mask,15] @ mount[:3,:3]
    track['root_translation'][mask] = camera[mask,:3,3]-joints[mask,15]-world[mask,15] @ mount[:3,3]
    track['neck_change'] = correction
    if visible.any():
        print('wrist prior vs observation mm: fixed / adaptive / full',np.percentile(np.concatenate(differences)*1000,[50,95],axis=0),flush=True)
    else:
        print('DEGRADED: no visible wrists; using body prior',flush=True)
    print('rotation change deg',np.percentile(np.rad2deg(norm(correction[mask])),[50,95,100]),flush=True)
    return joints+track['root_translation'][:,None]


def run():
    started = time.monotonic()
    SESSION.mkdir(parents=True)
    model,mesh,rest = skeleton()
    hand = get()
    track,_,_ = align(mesh,rest,hand)
    joints = adjust(track,hand,mesh)
    track['transl'] = track['root_translation']-rest[0]
    pack(track)
    feet,track['sole_y_v93'],track['anchor_hits'] = mesh_data(mesh,track)
    base = support(track,feet,joints,mesh,model)
    samples(SESSION,'support',base,mesh,model)
    base['support_seconds'] = time.monotonic()-started
    np.savez(SESSION/'base.npz',**base)
    print('prepare seconds',base['support_seconds'])


if __name__=='__main__':
    torch.set_num_threads(2)
    run()
