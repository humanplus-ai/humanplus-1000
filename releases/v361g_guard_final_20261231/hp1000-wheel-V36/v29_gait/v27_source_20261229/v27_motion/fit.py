import os
import time

import numpy as np
import torch

from prepare import FOLDER, OUT, ROOT, SESSION, body, get, mesh_data, norm, pack, project, samples, segments, skeleton, smooth, visibility
from hands import cost, exp, regularize, tensor
from motion import blocks, seed


def optimize(track,mesh,model,rest,hand,enabled):
    observations = hand['joints3d_fit'][track['video_frame_index']]
    local,prior,goal,palm,predicted,boundary = seed(track,mesh,observations,enabled)
    visible = track['visible']
    valid = track['tracking_valid']
    camera = track['camera_world']
    world,joints = body.forward(local,track['root_translation'],mesh.offset,mesh.parent)
    coords = camera[:,:3,:3].swapaxes(1,2)
    video = (joints-camera[:,None,:3,3]) @ camera[:,:3,:3]
    parent = tensor(coords[:,None] @ world[:,13:15])
    shoulder = tensor(video[:,16:18])
    elbow_seed = tensor(video[:,18:20])
    chest = coords @ world[:,9]
    torso = video[:,[0,3,6,9]].copy()
    torso[:,1] += .036*chest[:,:,2]
    across = chest[:,None,:,0]*.061
    torso = np.concatenate([torso,.5*(torso[:,1:]+torso[:,:-1])],1)
    thighs = [(1-weight)*video[:,1:3]+weight*video[:,4:6] for weight in (.16,.36,.56,.76)]
    proxy = tensor(np.concatenate([torso+across,torso-across,*thighs,video[:,[12,15]]],1))
    radii = tensor([.132,.129,.127,.131,.133,.130,.129]*2+[.119,.119,.109,.109,.098,.098,.089,.089,.078,.095])
    sizes = tensor([.054,.052,.049,.043,.037,.043]+[.024]*5+[.015]*5)
    steps = tensor([0.,.18,.36,.54,.72,.90])[None,None,:,None]
    humerus,forearm = tensor(mesh.offset[18:20]),tensor(mesh.offset[20:22])
    digits = tensor(mesh.offset[22:].reshape(2,5,3,3))
    order = [4,0,1,3,2]
    vertices = model['v_template']+model['shapedirs'] @ track['betas']
    tips = tensor(vertices[[[2746,2319,2445,2556,2673],[6191,5782,5905,6016,6133]]]-rest[22:].reshape(2,5,3,3)[:,order,2])
    def pairs(array):
        return array.reshape(-1,3,2,3,3).swapaxes(1,2)
    base = tensor(np.concatenate([pairs(local[:,16:22]),track['hand_pose_matrices']],axis=2))
    reference = tensor(pairs(prior))
    weight = tensor([.28]+[.022]*15+[.078]*5)
    target = tensor(np.where(visible[...,None,None],observations,[0.,0.,1.]))
    confidence = tensor(visible)/(1+(torch.relu((target[:,:,0]-shoulder).norm(dim=-1)-humerus.norm(dim=-1)-forearm.norm(dim=-1))/.10).square())
    gap,position,rotation = tensor(predicted),tensor(goal),tensor(palm)
    matrix = hand['rectified_K']
    focal = tensor(np.diag(matrix)[:2])
    edge = torch.as_tensor(np.flatnonzero(track['edge']),device='cuda')
    triple = torch.as_tensor(np.flatnonzero(track['edge'][1:]&track['edge'][:-1]),device='cuda')
    transition = tensor(boundary)[edge]
    directions,center = tensor(coords),tensor(camera[:,:3,3])
    neutral = torch.eye(3,device='cuda')
    longitudinal = forearm/forearm.norm(dim=-1,keepdim=True)
    scales = tensor([.5,.6,1.]+[.19]*15)[None,None,:,None]
    mask = tensor(valid)[:,None]
    def pixel(points):
        return points[...,:2]/points[...,2:].clamp(min=.08)*focal
    image = pixel(target)
    groups = [[2,3,17],[5,6,18],[8,9,20],[11,12,19],[14,15,16]]
    distinct = [(left,right) for index,group in enumerate(groups) for other in groups[index+1:] for left in group for right in other]
    first,second = torch.tensor(distinct,device='cuda').T
    def collision(elbow,wrist,points):
        samples = torch.cat([elbow[:,:,None]+steps*(wrist-elbow)[:,:,None],points[:,:,[1,4,7,10,13,16,17,18,19,20]]],2)
        distance = torch.cdist(samples.flatten(1,2),proxy,compute_mode='donot_use_mm_for_euclid_dist')
        gap = (distance-radii).amin(-1).reshape(-1,2,16)-sizes
        cross = torch.cdist(samples[:,0],samples[:,1],compute_mode='donot_use_mm_for_euclid_dist')-sizes[None,:,None]-sizes
        loss = torch.relu(-gap/.012).square().sum(2)+torch.relu(-cross/.012).square().sum((1,2))[:,None]
        spread = (points[:,:,first]-points[:,:,second]).norm(dim=-1)
        return loss+torch.relu((.018-spread)/.008).square().sum(2)
    delta = torch.zeros((*base.shape[:3],3),device='cuda',requires_grad=True)
    optimizer = torch.optim.Adam([delta],lr=.043)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,145,eta_min=.0004)
    for _ in range(145):
        optimizer.zero_grad(set_to_none=True)
        rotations = base @ exp(delta)
        upper = parent @ rotations[:,:,0]
        lower = upper @ rotations[:,:,1]
        elbow = shoulder+(upper @ humerus[...,None]).squeeze(-1)
        wrist = elbow+(lower @ forearm[...,None]).squeeze(-1)
        hand_rotation = lower @ rotations[:,:,2]
        finger_rotation = hand_rotation[:,:,None]
        finger_position = wrist[:,:,None]
        fingers = rotations[:,:,3:].reshape(-1,2,5,3,3,3)
        chain = []
        for part in range(3):
            finger_position = finger_position+(finger_rotation @ digits[:,:,part,:,None]).squeeze(-1)
            chain.append(finger_position)
            finger_rotation = finger_rotation @ fingers[:,:,:,part]
        ends = finger_position[:,:,order]+(finger_rotation[:,:,order] @ tips[...,None]).squeeze(-1)
        points = torch.cat([wrist[:,:,None],torch.stack(chain,3).flatten(2,3),ends],2)
        visual = (.65*cost((points-target)/.014)+.86*cost((pixel(points)-image)/17.)) @ weight
        estimated = .68*cost((wrist-position)/.04)+.13*(hand_rotation-rotation).square().sum((-1,-2))
        difference = (rotations[:,:,:3]-reference).square().sum((-1,-2))
        fidelity = .29*difference[:,:,0]+.36*difference[:,:,1]+.12*difference[:,:,2]
        fidelity += .32*cost((elbow-elbow_seed)/.075)
        wrist_delta = rotations[:,:,2]-neutral
        bend = (wrist_delta @ longitudinal[...,None]).square().sum((-1,-2))
        fidelity += 1.5*torch.relu(bend-.68).square()+.65*torch.relu(wrist_delta.square().sum((-1,-2))-2.5).square()
        penalty = .13*collision(elbow,wrist,points)
        velocity = rotations[1:]-rotations[:-1]
        turn = (velocity[edge]/.045).square().mean()+((velocity[triple+1]-velocity[triple])/.024).square().mean()
        path = torch.cat([elbow[:,:,None],points[:,:,[0,2,5,8,11,14,16,17,18,19,20]]],2) @ directions[:,None]+center[:,None,None]
        speed = path[1:]-path[:-1]
        temporal = cost((speed[triple+1]-speed[triple])/.005).mean()+.055*cost(speed[edge]/.025).mean()
        switch = (cost(speed[edge]/.012).mean(2)*transition).mean()
        loss = (visual*confidence+estimated*gap+mask*(fidelity+penalty)).mean()
        loss = loss+.085*(delta/scales).square().mean()+.22*turn+.45*temporal+.72*switch
        loss.backward()
        optimizer.step()
        schedule.step()
    result = (base @ exp(delta.detach())).cpu().numpy().astype(float)
    assert np.isfinite(result).all()
    for block in blocks(track):
        for side in range(2):
            segment = result[block,side]
            blend = boundary[block,side,None,None,None]
            filtered = project((1-blend)*smooth(segment,1.35)+blend*smooth(segment,3.4))
            track['pose_matrices'][block,16+side:22:2] = regularize(filtered[:,:3])
            track['hand_pose_matrices'][block,side] = regularize(filtered[:,3:])
    track.update(predicted=predicted,goal=goal)
    print('fit',float(loss.detach()),'visible',visible.sum(),'residual',predicted.sum(),flush=True)


def run():
    started = time.monotonic()
    output = OUT/'result'
    output.mkdir(parents=True)
    model,mesh,rest = skeleton()
    hand = get()
    previous = os.environ.get('PREVIOUS_SUPPORT') == '1'
    source = ROOT.parent/'v25_joint/calibrated'/FOLDER.name if previous else SESSION
    track = dict(np.load(source/'base.npz'))
    if previous:
        assert OUT.parents[1].name != 'candidate'
        track.update(visible=visibility(track,hand),edge=segments(track,hand)[1])
    valid = track['tracking_valid']
    _,_,track['support_hits'] = mesh_data(mesh,track)
    track['support_pose'] = track['pose_matrices'].copy()
    optimize(track,mesh,model,rest,hand,os.environ.get('TREND','1')=='1')
    print('optimizer seconds',time.monotonic()-started,flush=True)
    _,sole,hits = mesh_data(mesh,track)
    shift = np.where(valid,-sole.min(1),0.)
    track['camera_world'][:,1,3] += shift
    track['root_translation'][:,1] += shift
    track.update(sole_y=sole+shift[:,None],transl=track['root_translation']-rest[0],final_hits=hits)
    pack(track)
    samples(output,'final',track,mesh,model)
    track['fit_seconds'] = time.monotonic()-started
    np.savez(output/'smplh.npz',**track)
    print('seconds',track['fit_seconds'],'hits',hits[valid].sum(0),flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run()
