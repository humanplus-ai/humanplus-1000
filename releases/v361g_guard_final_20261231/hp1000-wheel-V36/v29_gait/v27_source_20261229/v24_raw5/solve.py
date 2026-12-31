import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

import body
import ground
from bench import MODEL, HERE
from refine_stance import validate
from observations_v8 import get, load, nearest


FOLDER = Path(os.environ['T'])
ORB = FOLDER/'orbslam3'
DIGEST = 'be42bff1ff0589cf0467893bcfbbeb3f9b533ba151031c8cdfb64ca1dcb34947'
if os.environ.get('EGOGARMENT_SMPL_BETA_PROFILE') == 'record':
    from model36 import selection
    MODEL, DIGEST = selection(FOLDER.parents[1], MODEL)


def parts(valid):
    for start, stop in np.flatnonzero(np.diff(np.r_[False,valid,False])).reshape(-1,2):
        yield slice(start, stop)


def transpose(value):
    return value.swapaxes(-1,-2)


def project(value):
    left, _, right = np.linalg.svd(value)
    left[..., -1] *= np.sign(np.linalg.det(left @ right))[..., None]
    return left @ right


def smooth(value, sigma):
    return gaussian_filter1d(value, sigma, axis=0, mode='nearest')


def camera_clock(utc, mapping):
    track = load(ORB/'slam_trajectory.pt')
    source = track['utc_ns'].numpy()
    good = track['tracking_state'].numpy() == 2
    world = track['camera_world'].numpy()
    assert track['pose_source'] == 'shutdown_reference_keyframes'
    good &= np.isfinite(world).all((1,2))
    clock = (source-source[0])*1e-9
    query = (utc-source[0])*1e-9
    index = nearest(source,utc)
    valid = good[index] & (abs(source[index]-utc)<=25000000) & (utc<=source[-1]) & (utc>=source[0])
    camera = np.broadcast_to(np.eye(4), (len(utc),4,4)).copy()
    camera[valid] = mapping @ world[index[valid]]
    for block in parts(good):
        times = clock[block]
        if len(times)<2:
            continue
        rows = (query>=times[0]) & (query<=times[-1]) & valid
        if not rows.any():
            continue
        observed = mapping @ world[block]
        camera[rows,:3,:3] = Slerp(times,Rotation.from_matrix(observed[:,:3,:3]))(query[rows]).as_matrix()
        for axis in range(3):
            camera[rows,axis,3] = np.interp(query[rows],times,observed[:,axis,3])
    return camera, valid


def head_pose(local, target, mesh, valid):
    result = local.copy()
    for block in parts(valid):
        pose = result[block]
        pose[:] = project(smooth(pose, 2.1))
        world, _ = body.forward(pose, np.zeros((len(pose),3)), mesh.offset, mesh.parent)
        residual = target[block] @ transpose(world[:,15])
        yaw = np.arctan2(residual[:,0,2]-residual[:,2,0],residual[:,0,0]+residual[:,2,2])
        turn = Rotation.from_euler('y', smooth(np.unwrap(yaw), 15.)[:,None]).as_matrix()
        pose[:,0] = turn @ pose[:,0]
        chest = turn @ world[:,9]
        for joint in (13,14):
            pose[:,joint] = transpose(chest) @ world[:,joint]
        relative = transpose(chest) @ target[block]
        gap = relative @ transpose(pose[:,12] @ pose[:,15])
        pose[:,12] = body.matrices(smooth(body.vectors(gap), 1.5)*.5) @ pose[:,12]
        pose[:,15] = transpose(pose[:,12]) @ relative
        updated, _ = body.forward(pose, np.zeros((len(pose),3)), mesh.offset, mesh.parent)
        np.testing.assert_allclose(updated[:,15],target[block],atol=2e-6)
        np.testing.assert_allclose(updated[:,13:15],world[:,13:15],atol=2e-6)
    return result


def mesh_data(mesh, track):
    count = len(track['tracking_valid'])
    buffers = np.empty((count,48,3)),np.empty((count,2)),np.zeros((count,3),bool)
    mesh.evaluate(track,track['pose_matrices'],np.arange(count),buffers)
    return buffers


def mount_offset(mount,target,camera,joints,hand,row,valid,utc):
    wrist = hand['joints3d_fit'][row,:,0] @ transpose(camera[:,:3,:3])
    relative = (joints[:,20:22]-joints[:,15:16]-wrist) @ target
    estimates = []
    for side in range(2):
        use = valid & hand['good'][row,side] & (np.abs(hand['utc'][row]-utc)<20000000)
        if use.sum()<60:
            continue
        samples = relative[use,side]
        center = np.median(samples,axis=0)
        for _ in range(4):
            weight = 1/(1+np.sum((samples-center)**2,axis=1)/.10**2)
            center = np.average(samples,axis=0,weights=weight)
        estimates.append(center)
    if len(estimates)!=2:
        return mount
    prior = np.array([-.03,.04,.13])
    fit = np.mean(estimates,axis=0)
    weight = 1/(1+(np.linalg.norm(estimates[0]-estimates[1])/.18)**2)
    corrected = mount.copy()
    corrected[:3,3] = np.clip(.20*prior+.80*(weight*fit+(1-weight)*mount[:3,3]),[-.08,-.06,.05],[.06,.15,.21])
    print('head mount',mount[:3,3],corrected[:3,3],flush=True)
    return corrected


def pack(track):
    pose = track['pose_matrices']
    track['poses'] = body.vectors(pose).reshape(len(pose),72)
    track['body_pose'] = track['poses'][:,3:]
    track['global_orient'] = track['poses'][:,:3]
    digits = body.vectors(track['hand_pose_matrices']).reshape(len(pose),90)
    track['smplh_poses'] = np.column_stack((track['poses'][:,:66],digits))
    validate(track)


def align(mesh, rest, hand):
    fused = load(FOLDER/'fused.pt')
    clock = load(FOLDER/'timestamps_utc_ns_lip.pt').numpy()
    keep = (clock>=hand['utc'][0]) & (clock<=hand['utc'][-1])
    utc = clock[keep]
    row = nearest(hand['utc'],utc)
    alignment = load(ORB/'slam_world_alignment.pt')
    mount = alignment['head_camera'].numpy()
    camera, valid = camera_clock(utc,alignment['world_transform'].numpy())
    assert valid.any()
    local = fused['fused_local'].numpy()[keep].astype(float)
    raw_camera = camera.copy()
    for block in parts(valid):
        camera[block,:3,:3] = project(smooth(camera[block,:3,:3],.85))
        camera[block,:3,3] = smooth(camera[block,:3,3],1.25)
    target = project(camera[:,:3,:3] @ mount[:3,:3].T)
    pose = head_pose(local,target,mesh,valid)
    _, joints = body.forward(pose,np.zeros((len(pose),3)),mesh.offset,mesh.parent)
    original_mount = mount.copy()
    mount = mount_offset(mount,target,camera,joints,hand,row,valid,utc)
    root = camera[:,:3,3]-joints[:,15]-target @ mount[:3,3]
    track = dict(pose_matrices=pose,hand_pose_matrices=fused['hand_pose'].numpy()[keep].astype(float),
        initial_local=load(FOLDER/'pose_base_lip.pt').numpy()[keep],tracking_valid=valid,timestamps_utc_ns=utc,
        video_frame_index=row,source_frame_index=hand['indices'][row],camera_world=camera,native_camera=raw_camera,
        head_camera=mount,board_head_camera=original_mount,root_translation=root,transl=root-rest[0],betas=mesh.beta.numpy().ravel().astype(float),
        model_sha256=DIGEST,units='m',coordinate_up='Y',sensor=json.loads((ORB/'slam_metadata.json').read_text())['sensor'])
    pack(track)
    feet, floor, track['anchor_hits'] = mesh_data(mesh,track)
    track['sole_y_v93'] = floor
    return track,feet, joints + root[:,None]


def planted(track,feet,joints,mesh):
    valid = track['tracking_valid']
    pose = track['pose_matrices']
    floor = track['sole_y_v93']
    displacement = np.zeros((len(valid),2,3))
    for block in parts(valid):
        segment = feet[block].reshape(-1,2,24,3).mean(2)
        if len(segment)<8:
            continue
        velocity = np.gradient(smooth(segment,1.6),axis=0)*30
        speed = np.linalg.norm(velocity[:,:,::2],axis=2)
        relative = np.linalg.norm(velocity[:,0,::2]-velocity[:,1,::2],axis=1)
        stable = 1/(1+(speed/.26)**4)
        height = floor[block]-floor[block].min(1,keepdims=True)
        stance = stable * np.exp(-(height/.085)**4)
        evidence = speed-speed[:,::-1]+np.clip((height-height[:,::-1])*2,-.1,.1)
        swing = np.clip((evidence-.04)/.36,0,1)*np.clip((relative[:,None]-.1)/.42,0,1)
        desired = np.maximum(height*(1-stance),.072*swing)
        lift = desired-height
        lift -= lift.min(1,keepdims=True)
        displacement[block,:,1] = smooth(np.clip(lift,0,.09),1.7)
    world,_ = body.forward(pose,track['root_translation'],mesh.offset,mesh.parent)
    def adjust(move):
        target = joints[:,7:9]+move
        candidate = pose
        current,positions = world,joints
        for _ in range(3):
            candidate = body.leg_ik(candidate,current,positions,target-positions[:,7:9],np.zeros((len(valid),2)))
            current,positions = body.forward(candidate,track['root_translation'],mesh.offset,mesh.parent)
        return candidate

    candidate = adjust(displacement)
    changed = dict(track,pose_matrices=candidate)
    updated,level,hits = mesh_data(mesh,changed)
    prior = track['anchor_hits']
    blocked = np.zeros(len(valid),bool)
    limit = np.maximum(9.,ground.angular_step(pose)+.001)
    for _ in range(15):
        unsafe = (hits & ~prior).any(1)
        abrupt = (ground.angular_step(candidate)>limit)&valid[1:]&valid[:-1]
        unsafe[1:] |= abrupt
        unsafe[:-1] |= abrupt
        if not unsafe.any():
            break
        blocked |= unsafe
        fade = np.ones(len(valid))
        for block in parts(valid):
            if blocked[block].any():
                fade[block] = np.clip(ground.distance_transform_edt(~blocked[block])/10,0,1)
        revised = adjust(displacement*fade[:,None,None])
        rows = np.flatnonzero((revised!=candidate).any((1,2,3)))
        candidate[:] = revised
        mesh.evaluate(changed,candidate,rows,(updated,level,hits))
    else:
        raise RuntimeError('Unresolved stance safety checks')
    changed['sole_y_v93'] = level
    pack(changed)
    _,joints = body.forward(candidate,track['root_translation'],mesh.offset,mesh.parent)
    return changed,updated,joints


def stabilize(feet,joints,valid):
    delta = np.zeros((len(valid),3))
    for block in parts(valid):
        if len(feet[block])<8:
            continue
        velocity = np.diff(feet[block,:,::2],axis=0)
        level = feet[block,:,1]
        height = np.maximum(level[1:],level[:-1])
        support = np.clip((.042-height)/.024,0,1)**2
        support /= np.maximum(4.,support.sum(1,keepdims=True))
        center = joints[block,:16,::2].mean(1)
        offset = np.zeros_like(center)
        for _ in range(6):
            error = np.linalg.norm(velocity+np.diff(offset,axis=0)[:,None],axis=2)
            weights = support*(.002/np.hypot(error,.00065))
            mass = weights.sum(1)
            target = np.einsum('nki,nk->ni',velocity,weights)/np.maximum(1.e-10,mass[:,None])
            offset = ground.smooth_path(target,8000*mass,center,2300.,4.)
            offset *= np.minimum(1.,.09/np.maximum(1.e-12,np.linalg.norm(offset,axis=1,keepdims=True)))
        path = center+offset
        delta[block,::2] = smooth(path,1.15)-center
    return delta


def support(track, feet, joints, mesh, model):
    track,feet,joints = planted(track,feet,joints,mesh)
    start = ground.translate(track,feet,joints,strength=12500.,bending=1700.,prior=2.,limit=.14)
    start['sole_y_v93'] = start.pop('sole_y_v23')
    result = ground.refine(start,mesh,model,sigma=1.6)
    valid = result['tracking_valid']
    from score import skin
    joints,feet = skin(result,mesh,model)
    delta = stabilize(feet,joints,valid)
    result['root_translation'] += delta
    result['transl'] += delta
    result['camera_world'][:,:3,3] += delta
    np.testing.assert_allclose(result['sole_y_v23'][valid].min(1),0,atol=2e-6)
    for field in ['sole_y_v93','shift_v23']:
        result.pop(field)
    for field in ('sole_y','confidence','gain'):
        result[field] = result.pop(field+'_v23')
    return result


def main():
    from refit24 import refit
    from score import samples
    started = time.monotonic()
    output = FOLDER/os.environ['STEP']
    output.mkdir()
    profile = Path(os.environ['ENGINE'])/'data/data_process/smpl_beta_profiles.json'
    beta = np.pad(json.loads(profile.read_text())['profiles']['male_171']['betas'], (0,6))
    model = body.load_model(MODEL,DIGEST)
    mesh = body.Mesh(model,beta,HERE/'regions.so')
    rest = model['J_regressor'] @ (model['v_template']+model['shapedirs'] @ beta)
    hand = get()
    track,feet,joints = align(mesh,rest,hand)
    valid = track['tracking_valid']
    print('coverage', valid.sum(),len(valid),track['sensor'],flush=True)
    samples(output,'anchor',track,mesh,model)
    grounded = feet.copy()
    grounded[:,:,1] -= track['sole_y_v93'].min(1)[:,None]
    base = support(track,feet,joints,mesh,model)
    print('support elapsed',time.monotonic()-started,flush=True)
    samples(output,'support',base,mesh,model)
    final = refit(base,hand,mesh,rest)
    assert np.array_equal(base['pose_matrices'][:,:16],final['pose_matrices'][:,:16])
    assert np.array_equal(base['root_translation'][:,::2],final['root_translation'][:,::2])
    assert np.all(np.diff(final['timestamps_utc_ns'])==33333333)
    pack(final)
    world,joints = body.forward(final['pose_matrices'],final['root_translation'],mesh.offset,mesh.parent)
    center = joints[:,15] + world[:,15] @ final['head_camera'][:3,3]
    np.testing.assert_allclose(center[valid],final['camera_world'][valid,:3,3],atol=2.e-6)
    samples(output,'final',final,mesh,model)
    from score import skin, norm
    _,points = skin(final,mesh,model)
    check = np.arange(0,len(valid),137)
    buffers = np.empty_like(points),np.empty_like(final['sole_y']),np.empty_like(track['anchor_hits'])
    mesh.evaluate(final,final['pose_matrices'],check,buffers)
    np.testing.assert_allclose(points[check],buffers[0][check],atol=5e-6,rtol=0)
    np.testing.assert_allclose(final['sole_y'][check],buffers[1][check],atol=2e-6,rtol=0)
    fixed = (grounded[1:,:,1]<.03)&(valid[:-1]&valid[1:])[:,None]
    stats = [norm(np.diff(data[:,:,::2],axis=0))[fixed]*30000 for data in (grounded,points)]
    np.savez(output/'fixed.npz',before=stats[0],after=stats[1])
    print('fixed contact',len(stats[0]),[value.mean() for value in stats],flush=True)
    np.savez(output/'smplh.npz',**final)
    print('completed', time.monotonic()-started,flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    main()
