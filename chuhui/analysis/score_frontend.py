"""Score front-end outputs against reference structures (training split only).
Lattice: 2D metric up to integer basis change (|det|=1 exact; |det|=k sub/super period), relative Gram error < TOL.
Columns: map predicted fractional columns into the true basis, best global shift (and equivalent basis), one-to-one match within CTOL Å.
usage: score_frontend.py RUNDIR OUT_CSV"""
import sys,json,itertools
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parents[1]
TOL=.045;CTOL=.30;MERGE=.30;P=1.7
Zs=pd.read_csv(ROOT/'starter/05_Candidate_Generation/data/element_properties_complete.csv') if False else None
from pymatgen.core import Element
ZC={}
def Z(e):
 if e not in ZC:ZC[e]=Element(e).Z
 return ZC[e]
r=range(-4,5);ALL=np.array([m for m in itertools.product(r,r,r,r)]).reshape(-1,2,2);DET=np.rint(np.linalg.det(ALL)).astype(int)
def gram_err(Lp,Lt,dets):
 """min relative Gram error of (M Lp) vs Lt over M with |det| in dets; returns (err, M list within tol)"""
 M=ALL[np.isin(abs(DET),dets)];G=M@(Lp@Lp.T)@M.transpose(0,2,1);Gt=Lt@Lt.T
 e=np.linalg.norm(G-Gt,axis=(1,2))/np.linalg.norm(Gt)
 return e.min(),M[e<max(TOL,e.min()+1e-9)],e
def classify(Lp,Lt):
 e1,M1,_=gram_err(Lp,Lt,[1])
 if e1<TOL:return 'exact',1,e1,M1
 for k in (2,3,4):
  e,_,_=gram_err(Lp,Lt,[k])
  if e<TOL:return 'sub',k,e,None   # candidate cell k times too small (true = integer combos of candidate)
  e,_,_=gram_err(Lt,Lp,[k])
  if e<TOL:return 'super',k,e,None # candidate cell k times too large
 return 'wrong',0,e1,None
def truth(s):
 a,b,c=s['abc'];al,be,ga=np.radians(s['angles'])
 Lt=np.array([[a,0],[b*np.cos(ga),b*np.sin(ga)]])
 uv=np.array(s['frac'])[:,:2]%1;cols=[]
 for e,q in zip(s['elements'],uv):
  for col in cols:
   d=q-col['uv'];d-=np.round(d)
   if np.linalg.norm(d@Lt)<MERGE:col['el'].append(e);break
  else:cols.append(dict(uv=q,el=[e]))
 w=np.array([sum(Z(e)**P for e in c['el']) for c in cols]);wd=np.array([sum(Z(e)**P for e in set(c['el'])) for c in cols])
 return Lt,np.array([c['uv'] for c in cols]),w/w.max(),wd/wd.max(),[c['el'] for c in cols]
def projected(Lt,ut,els):
 """Projected primitive cell: all fractional translations mapping the column pattern (position + element multiset) onto itself."""
 key=['-'.join(sorted(e)) for e in els];T=[]
 for j in range(len(ut)):
  if key[j]!=key[0]:continue
  t=(ut[j]-ut[0])%1
  if j and np.linalg.norm(((t+.5)%1-.5)@Lt)<.5:continue
  q=(ut+t)%1;dd=q[None]-ut[:,None];dd-=np.round(dd);D=np.linalg.norm(dd@Lt,axis=2)
  ok=all(any(D[i,m]<.2 and key[i]==key[m] for i in range(len(ut))) for m in range(len(ut)))
  if ok:
   from fractions import Fraction
   T.append(np.array([float(Fraction(float(x)).limit_denominator(12))%1 for x in t]))
 k=len(T)
 if k==1:return Lt,ut,1,list(range(len(ut)))
 V=np.array([t+[i,j] for t in T for i in (-1,0,1) for j in (-1,0,1)]);V=V[np.linalg.norm(V@Lt,axis=1)>1e-6];V=V[np.argsort(np.linalg.norm(V@Lt,axis=1))]
 v1=V[0];v2=next(v for v in V if abs(abs(np.linalg.det([v1,v]))-1/k)<2e-2)
 F=np.array([v1,v2]);Lp=F@Lt;q=(ut@np.linalg.inv(F))%1;keep=[]
 for i,x in enumerate(q):
  if not any(np.linalg.norm(((x-q[j]+.5)%1-.5)@Lp)<.2 for j in keep):keep.append(i)
 return Lp,q[keep],k,keep
def match_cols(Lp,up,Lt,ut,Ms):
 """best over equivalent bases M and shifts: returns (n_matched, matched mask over true cols, pred matched mask, mean err)"""
 best=(-1,None,None,9)
 for M in Ms:
  q=(up@np.linalg.inv(M))%1   # predicted in true fractional basis (up to isometry)
  for mir in (False,):
   shifts=(q[:,None]-ut[None]).reshape(-1,2)
   for s in shifts:
    d=q[None]-s-ut[:,None];d-=np.round(d);D=np.linalg.norm(d@Lt,axis=2)
    i,j=linear_sum_assignment(D);ok=D[i,j]<CTOL;n=ok.sum()
    err=D[i,j][ok].mean() if n else 9
    if n>best[0] or (n==best[0] and err<best[3]):
     mt=np.zeros(len(ut),bool);mt[i[ok]]=True;mp=np.zeros(len(q),bool);mp[j[ok]]=True;best=(n,mt,mp,err)
 return best
if __name__=='__main__':
 run=Path(sys.argv[1]);S={json.loads(l)['sample_id']:json.loads(l) for l in open(ROOT/'data/structures.jsonl')}
 out=[];colrows=[]
 for f in sorted(run.glob('*.json')):
  d=json.load(open(f));s=S[d['sample_id']];assert s['split']=='train'
  Lt3,ut3,wt3,_,els3=truth(s);Lt,ut,k3,keep=projected(Lt3,ut3,els3);wt=wt3[keep];els=[els3[i] for i in keep];wtd=wt
  cls3=[classify(np.array(r['L']),Lt3)[0] for r in sorted([r for r in d['rows'] if r['method']=='symmetry'],key=lambda r:r['loss'])]
  sym=sorted([r for r in d['rows'] if r['method']=='symmetry'],key=lambda r:r['loss'])
  orig=[r for r in d['rows'] if r['method']=='original']
  rec=dict(sample_id=s['sample_id'],proj_index=k3,top1_class3d=cls3[0] if cls3 else 'none',exact3d_rank=(cls3.index('exact')+1) if 'exact' in cls3 else np.nan,formula=s['formula'],n_atoms=len(s['elements']),n_cols=len(ut),n_weak=int((wt<.1).sum()),min_w=wt.min(),
   gamma=round(s['angles'][2]),a=s['abc'][0],b=s['abc'][1],seconds=d['seconds'],n_cand=len(sym))
  cls=[classify(np.array(r['L']),Lt) for r in sym]
  rec['top1_class']=cls[0][0] if cls else 'none';rec['top1_k']=cls[0][1] if cls else 0
  ranks=[i for i,c in enumerate(cls) if c[0]=='exact'];rec['exact_rank']=ranks[0]+1 if ranks else np.nan
  rec['any_sub']=any(c[0]=='sub' for c in cls);rec['any_exact_or_sub']=bool(ranks) or rec['any_sub']
  if orig and orig[0]['L']!=[[0.1,0],[0,0.1]]:
   co=classify(np.array(orig[0]['L']),Lt);rec['detect_class']=co[0];rec['detect_k']=co[1]
  else:rec['detect_class']='none'
  # columns for the top-ranked exact candidate (and whether it is rank 1)
  if ranks:
   r=sym[ranks[0]];Lp=np.array(r['L']);up=np.array(r['uv']).reshape(-1,2);wp=np.array(r['weights'])
   n,mt,mp,err=match_cols(Lp,up,Lt,ut,cls[ranks[0]][3])
   rec.update(n_pred=len(up),col_matched=n,col_recall=n/len(ut),col_precision=n/len(up),col_err=err if n else np.nan,
    cols_exact=bool(n==len(ut)==len(up)),weak_recall=mt[wt<.1].mean() if (wt<.1).any() else np.nan,strong_recall=mt[wt>=.1].mean(),group=r.get('group'))
   for i in range(len(ut)):colrows.append(dict(sample_id=s['sample_id'],w=wt[i],w_distinct=wtd[i],els='-'.join(sorted(els[i])),n_atoms=len(els[i]),found=bool(mt[i])))
  out.append(rec)
 df=pd.DataFrame(out);df.to_csv(sys.argv[2],index=False);pd.DataFrame(colrows).to_csv(Path(sys.argv[2]).with_name(Path(sys.argv[2]).stem+'_columns.csv'),index=False)
 print('scored',len(df))
