"""Build the training data for the one-network picker + height refiner.
Per image, per candidate (top 10):
  tiles   : real / simulated 48x48 tiles (from bench/out/tiles_*)
  tab     : the 55 picker features (from bench/out/pick_*.parquet; label column removed)
  rms[s]  : official StructureMatcher rms after scaling the candidate's heights about its centre by s,
            for s in SCALES (NaN = no match). rms[s=1] is the unrefined candidate.
  pairs   : neighbour pairs for physics losses: in-plane distance^2, vertical offset dz, sum of covalent
            radii (so distance(s) = sqrt(dxy^2 + (s*dz)^2) is differentiable in s)
  nodes   : column graph from the tiles: peaks of the simulated and of the real tile, with values
usage: prep.py   (writes data_<set>.pkl in this folder; our own files)"""
import os,sys,json,hashlib,pickle
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from multiprocessing import Pool
import numpy as np,pandas as pd
import warnings;warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/chenchuhuihu/hackthon/bench')
from official_score import target,pred
from pymatgen.analysis.structure_matcher import StructureMatcher
M=StructureMatcher(stol=0.5,angle_tol=10,ltol=0.3)
HERE=Path(__file__).resolve().parent;O=Path('/home/chenchuhuihu/hackthon/bench/out');D=Path('/home/chenchuhuihu/hackthon/data')
SCALES=[.7,.8,.9,.95,1.,1.05,1.1,1.2,1.35]
P=pd.read_csv('/home/chenchuhuihu/hackthon/repo/runtime/00_baseline/element_properties_complete.csv').set_index('element')
RAD=P.covalent_A.to_dict()
SETS={'train2209':('fwd2_train','tiles_train','pick_train','structures.jsonl'),'validation':('fwd2_val','tiles_val','pick_val','structures.jsonl'),
 'internal':('fwd2_int','tiles_int','pick_int','structures_internal_SEALED.jsonl'),'test':('fwd2_test','tiles_test','pick_test','test_structures_EVAL_ONLY.jsonl')}
def scaled(c,s):
 L=np.array(c['lattice']);cc=L[2][2];f=np.array(c['frac'],float);z=f[:,2]*cc;zc=z.mean();z=zc+s*(z-zc)
 f=f.copy();f[:,2]=(z/cc)%1;return dict(lattice=c['lattice'],frac=f.tolist(),elements=c['elements'])
def pairs(c):
 L=np.array(c['lattice']);cc=L[2][2];A=L[:2,:2];f=np.array(c['frac']);e=c['elements'];n=len(e);z=f[:,2]*cc
 out=[]
 for i in range(n):
  for j in range(n):
   for u in (-1,0,1):
    for v in (-1,0,1):
     if i==j and u==0 and v==0:continue
     d=((f[j,:2]+[u,v])-f[i,:2])@A;d2=float(d@d)
     if d2<16:out.append((i,d2,z[j]-z[i],RAD[e[i]]+RAD[e[j]]))
 a=np.array(out,float) if out else np.zeros((0,4));return a.astype(np.float32)
def peaks(t,thr=.5):
 m=t>thr
 for dx in (-1,0,1):
  for dy in (-1,0,1):
   if dx or dy:m&=t>=np.roll(t,(dx,dy),(0,1))
 return np.argwhere(m)
def nodes(tile):
 r,s=tile.astype(np.float32);P_=np.unique(np.r_[peaks(s),peaks(r)],axis=0)[:40]
 isS=np.array([s[a,b]>=s[(a+da)%48,(b+db)%48] for a,b in P_ for da,db in [(0,0)]],float) # placeholder flag (filled below)
 fs=set(map(tuple,peaks(s)));fr=set(map(tuple,peaks(r)))
 x=np.array([[a/48,b/48,s[a,b],r[a,b],(a,b) in fs,(a,b) in fr] for a,b in P_],np.float32)
 return x if len(x) else np.zeros((1,6),np.float32)
def one(args):
 name,i,truth=args;fd,td,_,_=SETS[name];key=hashlib.sha256(i.encode()).hexdigest()[:24]
 d=json.load(open(O/fd/(key+'.json')));z=np.load(O/td/(key+'.npz'));T=target(truth)
 tiles=dict(zip(z['candidate_id'].tolist(),z['tiles']))
 C=[]
 for c in d['candidates']:
  r=[]
  for s in SCALES:
   try:q=M.get_rms_dist(pred(scaled(c,s)),T);r.append(np.nan if q is None else float(q[0]))
   except Exception:r.append(np.nan)
  C.append(dict(candidate_id=c['candidate_id'],rms=np.array(r,np.float32),pairs=pairs(c),nodes=nodes(tiles[c['candidate_id']]),tile=tiles[c['candidate_id']],struct=c))
 return i,C
if __name__=='__main__':
 for name,(fd,td,pq,tf) in SETS.items():
  truth={s['hf_id']:s for s in map(json.loads,open(D/tf))}
  tab=pd.read_parquet(O/(pq+'.parquet'))
  ids=sorted(tab.id.unique())
  with Pool(220) as p:res=dict(p.map(one,[(name,i,truth[i]) for i in ids],chunksize=1))
  data=[]
  for i,g in tab.groupby('id'):
   g=g.set_index('candidate_id');C=res[i];data.append(dict(id=i,src=name,cands=C,tab=g.drop(columns=['id','fold','rms'],errors='ignore').loc[[c['candidate_id'] for c in C]]))
  pickle.dump(data,open(HERE/f'data_{name}.pkl','wb'));print(name,len(data),'images',flush=True)
