import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter1d
import torch

from anchor import FOLDER, body, get, mesh_data, norm, pack, parts, project, samples, skeleton, smooth
from pack import DATA, rig_arrays
from ablate import arm, cost, evaluate, exp, tensor


def full(track):
    return np.concatenate([track['pose_matrices'][:,:22],track['hand_pose_matrices'].reshape(-1,30,3,3)],1)


def rig_for(model,track):
    info = json.loads((DATA/'panel'/f'{FOLDER.name[-6:]}.json').read_text())
    rig = rig_arrays(model,track['betas'],info['allfeet'])
    rig[0][0] = -1
    return rig


def initialize(side,pose,upper,joints,observed,visible,valid,offsets):
    ids = arm(side)
    local = pose[:,ids].copy()
    rows = np.flatnonzero(visible[:,side])
    if not rows.size:
        return local
    shoulder,elbow,wrist = (joints[rows,joint] for joint in ids[:3])
    target = observed[rows,side]
    first,second = elbow-shoulder,wrist-elbow
    axis = body.unit(target[:,0]-shoulder)
    length = np.clip(norm(target[:,0]-shoulder),.15,norm(first)+norm(second)-.003)
    pole = body.unit(first-axis*(first*axis).sum(1)[:,None])
    along = (length**2+norm(first)**2-norm(second)**2)/(2*length)
    bent = axis*along[:,None]+pole*np.sqrt(np.maximum(0,norm(first)**2-along**2))[:,None]
    parent = upper[rows]
    original = parent @ local[rows,0]
    arm_world = body.align(first,bent) @ original
    lower = body.align(second,axis*length[:,None]-bent) @ original @ local[rows,1]
    palm = target[:,[1,4,7,10,13]]-target[:,:1]
    hand = project(palm.transpose(0,2,1) @ offsets[ids[3::3]])
    for slot,rotation in enumerate((arm_world,lower,hand)):
        local[rows,slot] = parent.transpose(0,2,1) @ rotation
        parent = rotation
    for block in parts(valid):
        weight = visible[block,side,None,None,None].astype(float)
        mass = smooth(weight,3.)
        prior = pose[block,ids[:3]]
        local[block,:3] = project(smooth(local[block,:3]*weight,2.)+.14*(1-mass)*prior+1e-4*prior)
    return local


def regularize(rotations):
    for _ in range(32):
        step = body.vectors(rotations[1:] @ rotations[:-1].swapaxes(-1,-2))
        excess = np.maximum(norm(step)-.23,0.)
        if not excess.size or excess.max()<.03:
            break
        movement = .43*step*(excess/(excess+.23))[...,None]
        tangent = np.zeros(rotations.shape[:-1])
        tangent[:-1] += movement
        tangent[1:] -= movement
        rotations[:] = body.matrices(tangent) @ rotations
    return rotations


def optimize(side,pose,rig,camera,joints,hands,observed,visible,valid,matrix):
    ids = arm(side)
    parents,rest,vertices = rig[:3]
    offsets = rest-rest[parents]
    upper = camera[:,:,:3].transpose(0,2,1)
    for joint in (0,3,6,9,13+side):
        upper = upper @ pose[:,joint]
    base = tensor(initialize(side,pose,upper,joints,observed,visible,valid,offsets))
    upper = tensor(upper)
    prior = tensor(pose[:,ids[:3]])
    shoulder = tensor(joints[:,ids[0]])
    humerus,forearm = tensor(offsets[ids[1:3]])
    digits = tensor(offsets[ids[3:]].reshape(5,3,3))
    order = [4,0,1,3,2]
    tips = tensor(vertices[5*side:5*side+5]-rest[ids[3]+np.array(order)*3+2])
    coords,center = tensor(camera[:,:,:3].transpose(0,2,1)),tensor(camera[:,:,3])
    focal,principal = tensor(np.diag(matrix)[:2]),tensor(matrix[:2,2])
    target = tensor(np.where(visible[:,side,None,None],observed[:,side],np.array([0.,0.,1.])))
    confidence = tensor(visible[:,side])
    reach = torch.linalg.vector_norm(target[:,0]-shoulder,dim=-1)
    confidence = confidence/(1+(torch.relu(reach-humerus.norm()-forearm.norm())/.10).square())
    pair = torch.as_tensor(np.flatnonzero(valid[1:]&valid[:-1]),device='cuda')
    triple = torch.as_tensor(np.flatnonzero(valid[2:]&valid[1:-1]&valid[:-2]),device='cuda')
    weights = tensor([.28]+[.022]*15+[.078]*5)
    scales = tensor([.4,.5,.8]+[.19]*15)[None,:,None]
    palm = [0,2,5,8,11,14,16,17,18,19,20]
    body_ids = [0,3,6,9,12,15,1,2,4,5,19-side]
    chest = camera[:,:,:3].transpose(0,2,1)
    for joint in (0,3,6,9):
        chest = chest @ pose[:,joint]
    torso = joints[:,[0,3,6,9]].copy()
    torso[:,1] += .036*chest[:,:,2]
    torso = np.concatenate([torso,(torso[:,1:]+torso[:,:-1])*.5],1)
    across = chest[:,None,:,0]*.061
    thigh = np.concatenate([(1-weight)*joints[:,1:3]+weight*joints[:,4:6] for weight in (.16,.36,.56,.76)],1)
    proxy = tensor(np.concatenate([joints[:,body_ids],hands[:,1-side,palm],torso+across,torso-across,thigh],1))
    radii = tensor([.143,.133,.141,.145,.078,.095,.112,.112,.075,.075,.045,.019,.014,.014,.013,.014,.014,.011,.011,.011,.011,.011]+[.132,.129,.127,.131,.133,.130,.129]*2+[.119,.119,.109,.109,.098,.098,.089,.089])
    sizes = tensor([.054,.043]+[.024]*5+[.015]*5+[.055,.054,.049,.043,.037])
    fractions = tensor([.18,.36,.54,.72,.90])[None,:,None]
    transition = np.zeros(len(pose))
    for block in parts(valid):
        active = visible[block,side]
        edges = np.r_[False,active[1:]!=active[:-1]]
        if edges.any():
            transition[block] = np.exp(-.5*(distance_transform_edt(~edges)/7.)**2)
    fade = tensor(transition)
    groups = [[2,3,17],[5,6,18],[8,9,20],[11,12,19],[14,15,16]]
    pairs = [(first,second) for index,group in enumerate(groups) for other in groups[index+1:] for first in group for second in other]
    left,right = torch.tensor(pairs,device='cuda').T

    def gaps(points,elbow):
        forearm_points = elbow[:,None]+(points[:,:1]-elbow[:,None])*fractions
        sample = torch.cat([elbow[:,None],points[:,palm],forearm_points],1)
        distances = torch.cdist(sample,proxy,compute_mode='donot_use_mm_for_euclid_dist')-radii[None,None]-sizes[None,:,None]
        spacing = torch.linalg.vector_norm(points[:,left]-points[:,right],dim=-1)-.018
        return torch.cat([distances.flatten(1),spacing],1)

    def pixel(points):
        return points[...,:2]/points[...,2:].clamp(min=.08)*focal+principal

    allowed = gaps(tensor(hands[:,side]),tensor(joints[:,ids[1]])).clamp(min=-.002,max=0.)
    image = pixel(target)
    delta = torch.zeros((len(pose),18,3),device='cuda',requires_grad=True)
    optimizer = torch.optim.Adam([delta],lr=.036)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,165,eta_min=.00025)
    for step in range(165):
        optimizer.zero_grad(set_to_none=True)
        local = base @ exp(delta)
        arm_rot = upper @ local[:,0]
        lower = arm_rot @ local[:,1]
        elbow = shoulder+arm_rot @ humerus
        wrist = elbow+lower @ forearm
        orientation = (lower @ local[:,2])[:,None]
        position = wrist[:,None]
        chain = []
        fingers = local[:,3:].reshape(-1,5,3,3,3)
        for part in range(3):
            position = position+(orientation @ digits[None,:,part,:,None]).squeeze(-1)
            chain.append(position)
            orientation = orientation @ fingers[:,:,part]
        ends = position[:,order]+(orientation[:,order] @ tips[None,:,:,None]).squeeze(-1)
        points = torch.cat([wrist[:,None],torch.stack(chain,2).flatten(1,2),ends],1)
        data = .65*cost((points-target)/.014)+.86*cost((pixel(points)-image)/17.)
        fit = ((data @ weights)*confidence).mean()
        reg = .085*(delta/scales).square().mean()+.24*(local[:,:3]-prior).square().mean()
        velocity = local[1:]-local[:-1]
        turn = (velocity[pair]/.045).square().mean()+((velocity[triple+1]-velocity[triple])/.024).square().mean()
        trajectory = torch.cat([elbow[:,None],points[:,palm]],1) @ coords+center[:,None]
        speed = trajectory[1:]-trajectory[:-1]
        temporal = cost((speed[triple+1]-speed[triple])/.005).mean()+.055*cost(speed[pair]/.025).mean()
        boundary = (cost(speed[pair]/.010).mean(1)*fade[pair]).mean()
        penetration = (allowed-gaps(points,elbow)).relu()/.008
        physical = (torch.sqrt(1+penetration.square())-1).sum(1).mean()
        loss = fit+reg+.22*turn+.45*temporal+1.15*boundary+.39*physical
        loss.backward()
        optimizer.step()
        schedule.step()
    result = (base @ exp(delta.detach())).cpu().numpy()
    assert np.isfinite(result).all()
    for block in parts(valid):
        rotations = result[block]
        quick = smooth(rotations,1.30)
        product = rotations[1:,:3] @ rotations[:-1,:3].swapaxes(-1,-2)
        turn = np.r_[0.,norm(body.vectors(product)).max(1)]
        unstable = np.clip((maximum_filter1d(turn,9)-.28)/.45,0,1)
        blend = np.maximum(smooth(unstable,1.6),transition[block])[:,None,None,None]
        filtered = project(quick+blend*(smooth(rotations,6.5)-quick))
        filtered[:,:3] = regularize(filtered[:,:3])
        pose[block,ids] = filtered
    print('side, observations, objective',side,int(visible[:,side].sum()),float(loss.detach()),flush=True)


def run():
    start = time.monotonic()
    folder = Path('calibrated')/FOLDER.name
    output = folder/os.environ.get('TRIAL','temporal')
    output.mkdir()
    base = dict(np.load(folder/'base.npz'))
    model,mesh,rest = skeleton()
    hand = get()
    rows = base['video_frame_index']
    valid = base['tracking_valid']
    visible = valid[:,None]&hand['good'][rows]&(hand['presence'][rows]>.75)
    visible &= (abs(hand['utc'][rows]-base['timestamps_utc_ns'])<=20000000)[:,None]
    rig = rig_for(model,base)
    camera = base['camera_world'][:,:3]
    pose = full(base)
    joints,hands = evaluate(base['root_translation'],pose,camera,rig)
    for side in range(2):
        optimize(side,pose,rig,camera,joints,hands,hand['joints3d_fit'][rows],visible,valid,hand['rectified_K'])
    print('fit seconds',time.monotonic()-start,flush=True)
    original = base['pose_matrices']
    updated = original.copy()
    updated[:,16:22] = pose[:,16:22]
    final = dict(base,pose_matrices=updated,hand_pose_matrices=pose[:,22:].reshape(-1,2,15,3,3),
                 support_pose=original,visible=visible)
    _,before,hits = mesh_data(mesh,base)
    _,sole,after = mesh_data(mesh,final)
    shift = np.where(valid,-sole.min(1),0.)
    final['root_translation'][:,1] += shift
    final['camera_world'][:,1,3] += shift
    final.update(sole_y=sole+shift[:,None],transl=final['root_translation']-rest[0],support_hits=hits,final_hits=after)
    pack(final)
    world,points = body.forward(updated,final['root_translation'],mesh.offset,mesh.parent)
    center = points[:,15]+world[:,15] @ final['head_camera'][:3,3]
    np.testing.assert_allclose(center[valid],camera[valid,:,3],atol=2e-6)
    np.testing.assert_allclose(final['sole_y'][valid].min(1),0,atol=2e-6)
    np.testing.assert_array_equal(original[:,:16],updated[:,:16])
    print('mesh before, after, new',hits[valid].sum(0),after[valid].sum(0),(after&~hits)[valid].sum(0),flush=True)
    samples(output,'final',final,mesh,model)
    np.savez(output/'smplh.npz',**final)
    print('elapsed',time.monotonic()-start,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run()
