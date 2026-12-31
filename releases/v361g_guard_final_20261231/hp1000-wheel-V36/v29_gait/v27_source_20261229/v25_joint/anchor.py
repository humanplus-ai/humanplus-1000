import json
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp
import torch

from data.data_process import head_imu
from run import RAW
from solve import (FOLDER, ORB, MODEL, DIGEST, HERE, body, camera_clock, load, nearest,
                   mesh_data, pack, parts, project, smooth, support, transpose, get)
from score import samples, norm


def skeleton(beta=None):
    if beta is None:
        profile = Path(os.environ['ENGINE'])/'data/data_process/smpl_beta_profiles.json'
        name = os.environ['EGOGARMENT_SMPL_BETA_PROFILE']
        if not name.startswith('male_'):
            raise ValueError('Use the validated record loader for custom profiles')
        beta = np.asarray(json.loads(profile.read_text())['profiles'][name]['betas'],dtype=float)
    if beta.shape not in ((10,), (16,)) or not np.isfinite(beta).all():
        raise ValueError('Incompatible male SMPL-H profile')
    beta = np.pad(beta, (0,16-len(beta)))
    model = body.load_model(MODEL,DIGEST)
    mesh = body.Mesh(model,beta,HERE/'regions.so')
    rest = model['J_regressor'] @ (model['v_template']+model['shapedirs'] @ beta)
    return model, mesh, rest


def inertial(utc):
    source = RAW/FOLDER.name
    meta = json.loads((FOLDER/'head_imu_metadata.json').read_text())['head_imu']
    rect = json.loads((FOLDER/'stereo_calibration.json').read_text())['rectification']
    axes = np.array(rect['rotation_left']) @ np.array(meta['imu_to_camera'])
    ticks, acceleration, gyro = head_imu._load_head_imu(source/'imu.csv')
    frames, exposure, _ = head_imu._load_session_frame_clock(source)
    times = head_imu._map_imu_to_utc(ticks,frames,exposure)
    rates = (gyro-np.array(meta['gyro_bias_rad_s'])) @ axes.T
    duration = np.diff(times)*1e-9
    integral = np.cumsum((rates[:-1]+rates[1:])*.5*np.clip(duration,0,.03)[:,None],axis=0)
    angles = np.stack([np.interp(utc,times[1:],axis) for axis in integral.T],axis=1)
    distance = abs(utc-times[nearest(times,utc)])*1e-9
    bins = nearest(utc,times)
    inside = abs(times-utc[bins])<1.7e7
    count = np.bincount(bins[inside],minlength=len(utc))
    mean = np.stack([np.bincount(bins[inside],axis[inside],minlength=len(utc)) for axis in acceleration.T],axis=1)
    return mean @ axes.T/np.maximum(count[:,None],1), angles, (distance<.015)&(count>0)


def level(native,valid,utc,measurements=None):
    acceleration,angles,covered = inertial(utc) if measurements is None else measurements
    camera = native.copy()
    tilt = np.zeros(len(valid))
    for block in parts(valid):
        raw = native[block,:3,:3]
        sensed = (raw @ acceleration[block,:,None])[...,0]
        weight = covered[block]/(1+((norm(sensed)-9.81)/1.35)**2)
        up = np.broadcast_to([0.,1.,0.],sensed.shape)
        robust = weight.copy()
        for _ in range(3):
            gravity = gaussian_filter1d(sensed*robust[:,None],36.,axis=0)+.02*up
            gravity = body.unit(gravity)
            robust = weight/(1+(norm(sensed-9.81*gravity)/2.5)**2)
        correction = body.align(gravity,up)
        tilt[block] = np.rad2deg(norm(body.vectors(correction)))
        rotation = correction @ raw
        if len(raw)>1:
            measured = body.vectors(transpose(rotation[:-1]) @ rotation[1:])
            discrepancy = np.diff(angles[block],axis=0)-measured
            good = covered[block][1:] & covered[block][:-1]
            residual = np.where(good[:,None],discrepancy,0.)
            bias = np.vstack([np.zeros(3),np.cumsum(residual,axis=0)])
            rotation = rotation @ body.matrices((bias-smooth(bias,4.))*.72)
        camera[block,:3,:3] = project(smooth(rotation,.8))
        source = native[block,:3,3]
        movement = ((correction[1:]+correction[:-1])*.5 @ np.diff(source,axis=0)[...,None])[...,0]
        path = np.vstack([source[0],source[0]+np.cumsum(movement,axis=0)])
        camera[block,:3,3] = smooth(path,1.25)
    print('gravity tilt deg',np.percentile(tilt[valid],[50,95]),flush=True)
    return camera,tilt


def protect_pelvis(fused,initial,valid):
    up = np.array([0.,1.,0.])
    direction = (fused @ initial[:,1,:,None])[...,0]
    axis = np.cross(direction,up)
    length = np.linalg.norm(axis,axis=1)
    angle = np.arctan2(length,direction[:,1])
    active = valid & (angle > np.deg2rad(15.))
    result = fused.copy()
    if active.any():
        gain = np.clip((np.rad2deg(angle[active])-15.)/20.,0.,1.)
        gain = gain**2 * (3.-2.*gain)
        axis /= np.maximum(length[:,None],1.e-8)
        axis[length < 1.e-8] = [1.,0.,0.]
        turn = Rotation.from_rotvec(axis[active]*(gain*angle[active])[:,None])
        result[active] = turn.as_matrix() @ fused[active]
    return result


def orient(local,initial,target,valid,mesh):
    pose = local.copy()
    pose[:,0] = protect_pelvis(local[:,0],initial[:,0],valid)
    preserved = [3,6,9,12,13,14,15]
    pose[:,preserved] = initial[:,preserved]
    for block in parts(valid):
        segment = pose[block]
        segment[:] = project(smooth(segment,2.1))
        world,_ = body.forward(segment,np.zeros((len(segment),3)),mesh.offset,mesh.parent)
        error = target[block] @ transpose(world[:,15])
        yaw = np.unwrap(np.arctan2(error[:,0,2]-error[:,2,0],error[:,0,0]+error[:,2,2]))
        drift = smooth(yaw,65.)
        follow = .23*np.tanh((smooth(yaw,13.)-drift)/.23)
        turn = Rotation.from_euler('y',(drift+follow)[:,None]).as_matrix()
        segment[:,0] = turn @ segment[:,0]
        chest = turn @ world[:,9]
        compensation = transpose(chest) @ Rotation.from_euler('y',drift[:,None]).as_matrix() @ world[:,9]
        segment[:,13:15] = compensation[:,None] @ segment[:,13:15]
        relative = transpose(chest) @ target[block]
        prior = segment[:,12].copy()
        implied = relative @ transpose(segment[:,15])
        neck = project(1.5*prior+implied+.35*np.eye(3))
        for _ in range(10):
            near = np.pad(neck,((1,1),(0,0),(0,0)),mode='edge')
            neck = project(1.5*prior+implied+.35*np.eye(3)+3*(near[:-2]+near[2:]))
        segment[:,12] = neck
        segment[:,15] = transpose(neck) @ relative
    return pose


def calibrate(board,pose,initial,valid,mesh):
    prior = initial[:,12] @ initial[:,15]
    residual = transpose(prior) @ pose[:,12] @ pose[:,15]
    angles = body.vectors(residual[valid])
    center = np.median(angles,axis=0)
    for _ in range(5):
        weight = 1/(1+(norm(angles-center)/.32)**2)
        center = np.average(angles,axis=0,weights=weight)
    dispersion = np.median(norm(angles-center))
    confidence = 1/(1+(dispersion/.40)**2)
    offset = center*np.array([.82,.15,.70])*confidence
    revised = board.copy()
    revised[:3,:3] = body.matrices(offset[None])[0] @ board[:3,:3]
    print('head prior bias / session correction deg',np.rad2deg(center),np.rad2deg(offset),flush=True)
    return revised


def mount_fit(board,target,joints,hand,rows,valid):
    relative = (joints[:,20:22]-joints[:,15:16]) @ target-hand['joints3d_fit'][rows,:,0] @ board[:3,:3].T
    prior = np.array([-.025,.035,.145])
    seed = prior+(board[:3,3]-prior)/(1+(norm(board[:3,3]-prior)/.085)**2)
    samples = []
    for side in range(2):
        mask = valid & hand['good'][rows,side] & (hand['presence'][rows,side]>.75)
        if mask.sum()>=60:
            samples.append(relative[mask,side])
    estimate = seed.copy()
    for _ in range(6):
        total,mass = seed.copy()*1.5,1.5
        for points in samples:
            weight = 1/(1+(norm(points-estimate)/.12)**2)
            total += (points*weight[:,None]).mean(0)
            mass += weight.mean()
        estimate = total/mass
    mount = board.copy()
    mount[:3,3] = estimate
    print('board / robust mount',board[:3,3],estimate,flush=True)
    return mount


def bridge(digits,reliable):
    keys = np.flatnonzero(reliable)
    if not keys.size:
        digits[:] = np.eye(3)
        return
    ticks = np.arange(len(digits))
    if len(keys)>1:
        for joint in range(15):
            curve = Slerp(keys,Rotation.from_matrix(digits[keys,joint]))
            digits[:,joint] = curve(ticks.clip(keys[0],keys[-1])).as_matrix()
    else:
        digits[:] = digits[keys[0]]
    distance = abs(ticks-keys[nearest(keys,ticks)])
    weight = np.exp(-np.maximum(distance-6,0)**2/450.)[:,None,None]
    digits[:] = project(smooth(body.matrices(body.vectors(digits)*weight),1.8))


def align(mesh,rest,hand,*,measurements=None,defer_mesh=False):
    fused = load(FOLDER/'fused_pre_ik.pt')
    clock = load(FOLDER/'timestamps_utc_ns_lip.pt').numpy()
    keep = (clock>=hand['utc'][0]) & (clock<=hand['utc'][-1])
    utc = clock[keep]
    rows = nearest(hand['utc'],utc)
    alignment = load(ORB/'slam_world_alignment.pt')
    board = alignment['head_camera'].numpy()
    native,valid = camera_clock(utc,alignment['world_transform'].numpy())
    camera,tilt = level(native,valid,utc,measurements)
    initial = load(FOLDER/'pose_base_lip.pt').numpy()[keep]
    local = fused['fused_local'].numpy()[keep].astype(float)
    target = project(camera[:,:3,:3] @ board[:3,:3].T)
    pose = orient(local,initial,target,valid,mesh)
    calibrated = calibrate(board,pose,initial,valid,mesh)
    target = project(camera[:,:3,:3] @ calibrated[:3,:3].T)
    pose = orient(local,initial,target,valid,mesh)
    _,joints = body.forward(pose,np.zeros((len(pose),3)),mesh.offset,mesh.parent)
    mount = mount_fit(calibrated,target,joints,hand,rows,valid)
    root = camera[:,:3,3]-joints[:,15]-target @ mount[:3,3]
    fingers = fused['hand_pose'].numpy()[keep].astype(float)
    for block in parts(valid):
        for side in range(2):
            reliable = hand['good'][rows[block],side] & (hand['presence'][rows[block],side]>.75)
            bridge(fingers[block,side],reliable)
    track = dict(pose_matrices=pose,hand_pose_matrices=fingers,initial_local=initial,tracking_valid=valid,
        timestamps_utc_ns=utc,video_frame_index=rows,source_frame_index=hand['indices'][rows],
        camera_world=camera,native_camera=native,gravity_tilt_deg=tilt,head_camera=mount,board_head_camera=board,
        root_translation=root,transl=root-rest[0],betas=mesh.beta.numpy().ravel().astype(float),
        model_sha256=DIGEST,units='m',coordinate_up='Y',sensor=json.loads((ORB/'slam_metadata.json').read_text())['sensor'])
    if defer_mesh:
        return track,None,None
    pack(track)
    feet,track['sole_y_v93'],track['anchor_hits'] = mesh_data(mesh,track)
    return track,feet,joints+root[:,None]


def prepare(folder):
    folder.mkdir(parents=True,exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError(folder)
    model,mesh,rest = skeleton()
    track,feet,joints = align(mesh,rest,get())
    samples(folder,'anchor',track,mesh,model)
    np.savez(folder/'anchor_pose.npz',**{key:track[key] for key in ('camera_world','pose_matrices','root_translation','sole_y_v93')})
    base = support(track,feet,joints,mesh,model)
    samples(folder,'support',base,mesh,model)
    np.savez(folder/'base.npz',**base)


if __name__=='__main__':
    torch.set_num_threads(2)
    prepare(Path(os.environ['RUN25'])/'calibrated'/FOLDER.name)
