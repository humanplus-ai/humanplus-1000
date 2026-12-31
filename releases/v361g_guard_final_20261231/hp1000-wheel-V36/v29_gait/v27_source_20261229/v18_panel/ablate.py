import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from evidence import ROOT, PROJECT, KEYS, geometry, norm, project, read, rig

HERE = Path(__file__).resolve().parent
OLD = ROOT.parent / 'v12_general'
MODES = ('on', 'noWrist', 'off')
DEVICE = 'cuda'


def clean_pose(key, count):
    order = json.loads((OLD / f'results/{key}/web.json').read_text())['order']
    buf = read(OLD / f'web/assets/{key}_all.gz')
    stride = 428*count + (count+3)//4*4
    assert len(buf) == stride*len(order) and order['clean'] == list(order)[0]
    start = list(order).index('clean')*stride
    root = np.frombuffer(buf, '<f4', 3*count, start).reshape(-1, 3)
    delta = np.frombuffer(buf, '<i2', 208*count, start+12*count) + np.frombuffer(buf, '<i2', 208*count, 12*count)
    quat = delta.reshape(count, 52, 4).cumsum(0, dtype=np.int16)
    valid = np.frombuffer(buf, 'u1', count, start+428*count).astype(bool)
    return root, Rotation.from_quat(quat.reshape(-1, 4)).as_matrix().reshape(count, 52, 3, 3).astype('f'), valid


def evaluate(root, pose, camera, model):
    chunks = [geometry(root[start:start+256], pose[start:start+256], model)[:2] for start in range(0, len(root), 256)]
    joints, hands = [np.concatenate(part) for part in zip(*chunks)]
    return ((joints-camera[:, None, :, 3]) @ camera[:, :, :3],
            (hands-camera[:, None, None, :, 3]) @ camera[:, None, :, :3])


def tensor(value):
    return torch.tensor(value, dtype=torch.float32, device=DEVICE)


def exp(vector):
    first, second, third = vector.unbind(-1)
    zero = first*0
    skew = torch.stack([zero, -third, second, third, zero, -first, -second, first, zero], -1).reshape(*vector.shape[:-1], 3, 3)
    angle = (vector.square().sum(-1)+1e-10).sqrt()[..., None, None]
    return torch.eye(3, device=DEVICE) + torch.sinc(angle/torch.pi)*skew + .5*torch.sinc(angle/(2*torch.pi)).square()*(skew@skew)


def cost(residual):
    return (1+residual.square().sum(-1)).sqrt()-1


def arm(side):
    return [16+side, 18+side, 20+side, *range(22+15*side, 37+15*side)]


def optimize(side, rows, edge, times, model, camera, pose, joints, hands, target, pixels, ref, bias):
    parents, rest, verts = model[:3]
    offsets = rest-rest[parents]
    ids = arm(side)
    consecutive = np.flatnonzero((np.diff(rows)==1) & edge[rows[:-1]])
    triples = np.intersect1d(consecutive, consecutive-1)
    if not len(triples):
        return None
    pairs = torch.as_tensor(consecutive, device=DEVICE)
    triple = torch.as_tensor(triples, device=DEVICE)
    scale = tensor((1/30)/np.maximum(np.diff(times[rows]), .005))[:, None, None]
    local = tensor(pose[rows[:, None], ids])
    orient = camera[rows, :, :3].transpose(0, 2, 1)
    chain = []
    parent = parents[ids[0]]
    while parent >= 0:
        chain.append(parent)
        parent = parents[parent]
    for joint in reversed(chain):
        orient = orient @ pose[rows, joint]
    upper = tensor(orient)
    shoulder = tensor(joints[rows, ids[0]])
    elbow_offset, wrist_offset = tensor(offsets[ids[1:3]])
    fingers = tensor(offsets[ids[3:]].reshape(5, 3, 3))
    order = [4, 0, 1, 3, 2]
    tips = tensor(verts[5*side:5*side+5] - rest[ids[3]+np.array(order)*3+2])
    obs, image = tensor(target[rows, side]), tensor(pixels[rows, side])
    rect, dist = tensor(ref['rotL']), tensor(ref['D'].ravel())
    focal, principal = tensor(np.diag(ref['K'])[:2]), tensor(ref['K'][:2, 2])
    coords, center = tensor(camera[rows, :, :3].transpose(0, 2, 1)), tensor(camera[rows, :, 3])
    correction = tensor(bias)

    def projection(points):
        raw = points @ rect
        plane = raw[..., :2]
        length = (plane.square().sum(-1)+1e-12).sqrt()
        theta = torch.atan2(length, raw[..., 2].clamp(min=.035))
        radius = theta.square()
        factor = theta/length*(1+radius*(dist[0]+radius*(dist[1]+radius*(dist[2]+radius*dist[3]))))
        return plane*factor[..., None]*focal+principal

    def forward(delta):
        rot = local @ exp(delta)
        arm_rot = upper @ rot[:, 0]
        lower = arm_rot @ rot[:, 1]
        elbow = shoulder + arm_rot @ elbow_offset
        wrist = elbow + lower @ wrist_offset
        palm = lower @ rot[:, 2]
        orientation, position = palm[:, None], wrist[:, None]
        chain_points = []
        finger_rot = rot[:, 3:].reshape(-1, 5, 3, 3, 3)
        for part in range(3):
            position = position+(orientation@fingers[None, :, part, :, None]).squeeze(-1)
            chain_points.append(position)
            orientation = orientation @ finger_rot[:, :, part]
        ends = position[:, order]+(orientation[:, order]@tips[None, :, :, None]).squeeze(-1)
        return elbow, torch.cat([wrist[:, None], torch.stack(chain_points, 2).flatten(1, 2), ends], 1), palm

    palm_ids = [0, 2, 5, 8, 11, 14, 16, 17, 18, 19, 20]
    joint_ids = [0, 3, 6, 9, 12, 15, 1, 2, 4, 5, 19-side]
    proxy = tensor(np.concatenate([joints[rows][:, joint_ids], hands[rows, 1-side][:, palm_ids]], 1))
    radii = tensor([.135,.127,.135,.14,.078,.095,.095,.095,.075,.075,.045,.019,.014,.014,.013,.014,.014,.011,.011,.011,.011,.011])
    sizes = tensor([.04, .033]+[.012]*10+[.011])
    groups = [[2,3,17],[5,6,18],[8,9,20],[11,12,19],[14,15,16]]
    cross = [(first, second) for index, group in enumerate(groups) for other in groups[index+1:] for first in group for second in other]
    left, right = torch.tensor(cross, device=DEVICE).T

    def gaps(points, elbow):
        sample = torch.cat([elbow[:, None], points[:, palm_ids], (elbow+points[:, 0])[:, None]*.5], 1)
        distances = torch.cdist(sample, proxy, compute_mode='donot_use_mm_for_euclid_dist')-radii[None, None]-sizes[None, :, None]
        spacing = torch.linalg.vector_norm(points[:, left]-points[:, right], dim=-1)-.018
        return torch.cat([distances.flatten(1), spacing], 1)

    initial = tensor(hands[rows, side])
    allowed = gaps(initial, tensor(joints[rows, ids[1]])).clamp(max=0.)
    weights = tensor([.11,.13,.20]+[.14]*15)[None,:,None]
    landmark = tensor([.28]+[.022]*15+[.078]*5)
    landmark = landmark/landmark.sum()
    result = {}
    for mode in MODES:
        delta = torch.zeros((len(rows), 18, 3), device=DEVICE, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=.011)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 135, eta_min=.00018)
        for step in range(135):
            optimizer.zero_grad(set_to_none=True)
            elbow, points, palm = forward(delta)
            if step == 0:
                assert (points[:, 0]-initial[:, 0]).abs().max().item() < .0001
            skeletal = .45*cost((points[:, 0]-obs[:, 0])/.012)
            if mode == 'on':
                skeletal = skeletal+cost((projection(points[:, :1])[:, 0]-image[:, 0])/7.)
            shifted = torch.cat([points[:, :1]+(palm@correction)[:, None], points[:, 1:]], 1)
            data = .65*cost((shifted-obs)/.014)
            if mode != 'off':
                data = data+.48*cost((projection(shifted)-image)/17.)
            scaled = delta/weights
            reg = .033*scaled[:, :3].square().mean()+.07*scaled[:, 3:].square().mean()
            velocity = delta[pairs+1]-delta[pairs]
            accel = delta[triple+2]-2*delta[triple+1]+delta[triple]
            reg = reg+.075*(velocity/.03).square().mean()+.15*(accel/.025).square().mean()
            trajectory = torch.cat([elbow[:, None], points[:, [0,1,4,7,10,13,16,17,18,19,20]]], 1) @ coords+center[:, None]
            speed = trajectory[1:]-trajectory[:-1]
            change = speed[triple+1]*scale[triple+1]-speed[triple]*scale[triple]
            temporal = cost(change/.009).mean()+.035*cost(speed[pairs]/.025).mean()
            physical = ((allowed-gaps(points, elbow)).relu()/.009).square().sum(1).mean()
            loss = (data@landmark).mean()+.17*skeletal.mean()+reg+.12*temporal+.05*physical
            loss.backward()
            optimizer.step()
            schedule.step()
        result[mode] = delta.detach().cpu().numpy()
        assert np.isfinite(result[mode]).all()
        print(side, mode, len(rows), round(float(loss.detach()), 5), flush=True)
    return result


def run(key, model):
    dest = HERE / f'fits/{key}.npz'
    if dest.exists():
        return
    start = time.monotonic()
    print(key, flush=True)
    evidence = dict(np.load(ROOT / f'evidence/{key}.npz'))
    frame = evidence['frame']
    count = len(frame)
    root, pose, valid = clean_pose(key, count)
    assert not (valid & ~evidence['valid']).any()
    camera = evidence['camera']
    original = np.frombuffer(read(OLD/f'web/assets/{key}_camset.gz'), '<f4', count*48).reshape(4, count, 3, 4)[-1]
    assert np.array_equal(camera[valid], original[valid])
    ref = dict(np.load(PROJECT/f'clean11/results/{key}/reference.npz'))
    bias = json.loads((OLD/f'results/{key}/v12.ready').read_text())
    good = np.zeros((count, 2), bool)
    covered = np.zeros(count, bool)
    for raw in sorted((PROJECT/f'full/vidi/session_20261221_{key}').glob('part*/raw.npz')):
        with np.load(raw) as part:
            _, rows, idx = np.intersect1d(frame, part['indices'], return_indices=True)
            good[rows] = part['valid'][idx] & (part['presence'][idx]>.75)
            covered[rows] = True
    assert covered.all()
    joints, hands = evaluate(root, pose, camera, model)
    target = evidence['target'].astype(float)
    target[:, :, 0] = ref['obs']
    pixels = project(target, ref)
    selected = valid[:, None] & evidence['visible'] & good & np.isfinite(pixels).all((2,3)) & (norm(hands[:,:,0]-target[:,:,0])<.32)
    edge = (np.diff(evidence['time'])<.05) & (np.diff(evidence['mesh_id'])==0)
    output = {mode:np.zeros((count, 2, 18, 3), 'f') for mode in MODES}
    for side in range(2):
        rows = np.flatnonzero(selected[:, side])
        result = optimize(side, rows, edge, evidence['time'], model, camera, pose, joints, hands, target, pixels, ref, bias[str(side)]['bias'])
        if result is None:
            selected[:, side] = False
        else:
            for mode in MODES:
                output[mode][rows, side] = result[mode]
    np.savez_compressed(dest, selected=selected, valid=valid, **output)
    print('done', key, selected.sum(0), round(time.monotonic()-start, 1), torch.cuda.max_memory_allocated()/2**30, flush=True)


if __name__ == '__main__':
    torch.cuda.set_per_process_memory_fraction(.25)
    torch.set_num_threads(2)
    (HERE/'fits').mkdir(exist_ok=True)
    model = rig()
    for key in sorted(KEYS, key=lambda item:item!='172032'):
        run(key, model)
