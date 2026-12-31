"""Rectified left ViDiHand2 observations on the LIP clock. No old hand record required."""
import os,json,hashlib,sys
from pathlib import Path
import numpy as np,torch
from scipy.spatial.transform import Rotation
from scipy.ndimage import median_filter
P=Path(os.environ['T']);O=P/'orbslam3';V=Path(os.environ['OUT']);W=Path(os.environ['W'])
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get():
 meta=json.load(open(V/'input.json'))
 assert meta['session']==P.name and meta['model_sha256']==sha(V/'mano.npz') and meta['calibration_sha256']==sha(P/'stereo_calibration.json')
 d=dict(np.load(V/'mano.npz',allow_pickle=False))
 n=meta['frames'];assert np.array_equal(d['indices'],np.arange(meta['prefix'],meta['prefix']+n))
 assert np.all(np.diff(d['utc'])>0)
 doc=json.load(open(P/'stereo_calibration.json'));assert np.allclose(doc['rectification']['camera_matrix'],d['rectified_K'])
 valid=d['valid']&(d['presence']>=.5)&(d['fit_error_m']<=.018)&np.isfinite(d['joints3d_fit']).all((2,3))
 valid&=np.isfinite(d['hand_pose']).all((2,3,4))&(d['joints3d_fit'][:,:,0,2]>.09)&(d['joints3d_fit'][:,:,0,2]<1.25)
 d['good']=valid&(median_filter(valid.astype(int),size=(3,1),mode='nearest')>0)
 return d
def nearest(source,t):
 r=np.clip(np.searchsorted(source,t),1,len(source)-1)
 return r-(np.abs(t-source[r-1])<=np.abs(t-source[r])).astype(int)
def hand_areas(path):
 doc=np.load(P/'vidi_areas.npz')
 return {i:float(v) for i,v in enumerate(doc['area']) if v>0}
def make():
 from EgoGarment.stage_a.noise import temporal_so3_confidence
 from EgoGarment.real_stage_a.prepare_recording_online import _time_since_last_observation
 sys.path.insert(0,str(W/'ego_scene_16/src'))
 from extended import m
 d=get();xyz=d['joints3d_fit'].astype('d');t=load(P/'timestamps_utc_ns_lip.pt').numpy();s=(t-t[0])*1e-9;n=len(t)
 slam=load(O/'slam_trajectory.pt');A=load(O/'slam_world_alignment.pt')['world_transform'].double().numpy()
 assert np.array_equal(slam['utc_ns'].numpy()[d['indices']],d['utc'])
 idx=nearest(d['utc'],t);ii=d['indices'][idx];gap=abs(d['utc'][idx]-t)
 ok=(t>=d['utc'][0])&(t<=d['utc'][-1])&(gap<=min(25000000,.55*np.median(np.diff(d['utc']))))&(slam['tracking_state'].numpy()[ii]==2)
 C=A@slam['camera_world'].numpy()[ii];valid=ok[:,None]&d['good'][idx]
 eye=torch.eye(3,dtype=torch.float32).expand(n,-1,-1).clone();zeros=torch.zeros(n)
 obs=dict(R_head=eye,mask_h=zeros.clone(),conf_h=zeros.clone(),dt_h=_time_since_last_observation(zeros,s),source_frame_indices=torch.tensor(ii,dtype=torch.int64),timestamps_s=torch.tensor(s,dtype=torch.float64))
 rest=m['J_regressor']@m['v_template'];digits=np.broadcast_to(np.eye(3),(n,2,15,3,3)).copy()
 for k,suf in enumerate(('l','r')):
  # Match five palm bases in the SMPL-H rest frame. The fitted points already carry handedness.
  where=np.flatnonzero(valid[:,k]);pts=xyz[idx[where],k];palm=pts[:,[1,4,7,10,13]]-pts[:,:1]
  model=rest[22+15*k:37+15*k:3]-rest[20+k]
  u,_,v=np.linalg.svd(palm.transpose(0,2,1)@model);u[:,:,2]*=np.linalg.det(u@v)[:,None]
  R=C[where,:3,:3]@u@v;rot=eye.clone();rot[where]=torch.from_numpy(R).float()
  mask=torch.from_numpy(valid[:,k].astype('f'))
  conf=temporal_so3_confidence(rot,mask,torch.tensor(s,dtype=torch.float32),jump_reference_deg=60.)
  obs['R_hand_'+suf]=rot;obs['mask_'+suf]=mask;obs['conf_'+suf]=conf*torch.from_numpy(np.where(valid[:,k],d['presence'][idx,k],0.).astype('f'));obs['dt_'+suf]=_time_since_last_observation(mask,s)
  local=d['hand_pose'][idx[where],k].astype('d')
  if not k:
   L=np.diag([-1.,1.,1.]);local=L@local@L
  digits[where,k]=local
 obs['hand_pose']=torch.from_numpy(digits.astype('f'));obs['hand_mask']=torch.from_numpy(valid.astype('f'))
 for v in obs.values():assert torch.isfinite(v).all() and len(v)==n
 assert np.max(abs(np.linalg.det(digits)-1))<5e-4
 torch.save(obs,P/'observations.pt')
 uv=xyz@d['rectified_K'].T;uv=uv[...,:2]/np.maximum(.05,uv[...,2:]);uv=np.clip(uv,[0,0],[960,600])
 areas=np.where(d['good'],np.prod(np.ptp(uv,axis=2),axis=-1),0).sum(1)
 assert np.isfinite(areas).all()
 np.savez(P/'vidi_areas.npz',area=areas,utc=d['utc'])
 np.savez(P/'vidi_link.npz',idx=idx,valid=valid,utc=t)
 rep=dict(session=P.name,source='ViDiHand2',clock='exposure_mid_utc',total=n,formal=int(((t>=d['utc'][0])&(t<=d['utc'][-1])).sum()),per_hand=valid.sum(0).tolist(),rgb_frames=len(xyz),support=int((areas>0).sum()),max_gap_ms=float(gap[ok].max()/1e6),missing='masked identity for Stage A, body prior for wrist IK')
 (P/'vidi_link.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
