import sys,os,json,gzip,inspect,types
from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
os.chdir(D/'runtime');sys.path[:0]=['.','10_ML2_candidate_pool','00_baseline']
import cartesian as c
from forward_model_independent import render
def sim(t,sign=1):
 f=np.array(t['frac']);f[:,2]=.5+sign*(f[:,2]-.5)
 return render(dict(xyz=f,L=t['lattice'],Z=[c.Z[e] for e in t['elements']],miller=[0,0,1]),sigma=.48,p=1.8,ratio=.5,lor=.5,match=True)
pred={t['sample_id']:t for t in json.load(open(D/'validation/BH3_predictions.json'))}
truth={q['sid']:q for q in (json.loads(l)['raw'] for l in gzip.open(next(D.parent.glob('Hack*Latest/02*/validation_evaluation_only.jsonl.gz'))))}
def mode(expr):
 g=vars(c).copy();exec(inspect.getsource(c.align).replace('for sign in [1,-1]:','for sign in '+expr+':'),g);return types.FunctionType(c.score.__code__,g)
fixed=mode('[1]');proper=mode('[int(np.sign(np.linalg.det(B)*np.linalg.det(L)))]')
def run():
 rows=[]
 for i,t in pred.items():
  f=np.array(t['frac']);L=np.array(t['lattice']);h=L[2,2];z=(f[:,2]-.5)*h
  a=dict(L=L[:2,:2],z=z,c=h,xy=f[:,:2],elements=t['elements'],valid=True);b=dict(a,z=-z);q=truth[i]
  orig=c.score(a,q);mir=c.score(b,q);p=fixed(a,q);m=fixed(b,q)
  own=dict(frac=f,L_A=L,Z=[c.Z[e] for e in t['elements']])
  # Slab comparison centered on its gap. Use only exact metric automorphisms for self-equivalence.
  g=vars(c).copy();g['basis']=lambda l,T:(0,[op for op in c.basis(l,T)[1] if np.linalg.norm(op[2]-np.reshape(T,(2,2)))<1e-6])
  selfscore=types.FunctionType(proper.__code__,dict(proper.__globals__,basis=g['basis']))(b,own)
  d=dict(sample_id=i,max_pixel_diff=np.max(abs(sim(t)-sim(t,-1))),proper_self_A=selfscore['rms'],proper_equivalent=selfscore['max_site']<1e-5)
  for k,v in [('original',p),('mirror',m),('frozen',orig),('frozen_mirror',mir)]:
   for key in ['rms','hit','inverted','op','sign','permutation']:d[k+'_'+key]=v.get(key)
  if 'rms' in orig:
   P=json.loads(orig['permutation']);v=np.array(q['frac'])[:,2]%1;s=np.sort(v);cut=s[(np.diff(np.r_[s,s[0]+1]).argmax()+1)%len(s)]
   v=((v-cut+1e-9)%1)*q['L_A'][2][2];w=z[P]*orig['sign']
   inv=(v[:,None]-v>.12)&(w[:,None]-w<-.12)
   d.update(unlike_inversion=bool((inv&(np.array(q['Z'])[:,None]!=q['Z'])).any()),assignment_changes=p['permutation']!=m['permutation'],basis_nonidentity=not np.array_equal(c.U[orig['op']],np.eye(2)),xy=orig['xy'],dz=orig['dz'])
  rows.append(d)
 r=pd.DataFrame(rows);assert len(r)==473 and np.allclose(r.frozen_rms,r.frozen_mirror_rms,equal_nan=True)
 assert np.allclose(r.frozen_rms,pd.read_csv(D/'validation/BH3_per_sample.csv').set_index('sample_id').loc[r.sample_id].rms,equal_nan=True)
 r.to_csv(D/'final_audit/mirror.csv',index=False)
 print(r[['original_hit','mirror_hit','frozen_hit','frozen_mirror_hit','proper_equivalent']].sum(),r.max_pixel_diff.max())
 v=r[(r.frozen_rms>1)&r.frozen_inverted.eq(True)]
 print(len(v),v[['unlike_inversion','assignment_changes','basis_nonidentity','proper_equivalent']].sum(),(v.xy>.1).sum(),(v.dz>1).sum())
if __name__=='__main__':run()
