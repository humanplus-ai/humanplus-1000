"""Load the supplied Extended SMPL+H in memory, without executing archive code."""
import os,io,hashlib,zipfile
from pathlib import Path
import numpy as np,torch
from smplx.lbs import lbs
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as src:
    for b in iter(lambda:src.read(1<<22),b''):h.update(b)
 return h.hexdigest()
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
def ten(x):return torch.as_tensor(np.ascontiguousarray(x),dtype=torch.float32)
from model36 import fusion_bytes
raw = fusion_bytes(Path(os.environ['ROOT']))
with np.load(io.BytesIO(raw),allow_pickle=False) as model:
 m={k:model[k] for k in ('weights','kintree_table','v_template','shapedirs','posedirs','J_regressor','f')}
del raw
weights=m['weights'];parent=m['kintree_table'][0].astype('int64').copy();parent[0]=-1
assert parent.shape==(52,) and parent[22]==20 and parent[37]==21
assert m['shapedirs'].shape==(6890,3,16) and m['f'].shape==(13776,3)
faces=m['f'][~np.isin(weights.argmax(1)[m['f']],[12,15]).any(1)]
for table in (m['f'],faces):
 mat=coo_matrix((np.ones(table.size),(table.flatten(),np.roll(table,1,axis=1).flatten())),shape=(6890,6890))
 ids=connected_components(mat,directed=False)[1]
 assert len(np.unique(ids[np.unique(table)]))==1
 assert set(np.flatnonzero(weights.argmax(1)>=20)).issubset(set(table.flatten()))
args=[ten(m['v_template']),ten(m['shapedirs']),ten(m['posedirs'].reshape(-1,459).T),ten(m['J_regressor']),torch.tensor(parent),ten(weights)]
def expand_betas(beta):
 assert beta.numel()==10
 return torch.cat((beta.reshape(1,10),beta.new_zeros((1,6))),1)
