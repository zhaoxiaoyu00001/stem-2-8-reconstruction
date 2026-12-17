"""Score only after saving blind selection. Reconstruct exact exported coordinates."""
import sys,json,gzip,os
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import binomtest
D=Path(__file__).resolve().parents[1];sys.path.insert(0,str(D))
from evaluate import evaluate,summarize
from predict import check,package
M=D.parent/'06ML_independent_machine_learning';V=M/'10_ML2_candidate_pool/val';O=D/'training'
s=pd.read_csv(O/'blind_selection.csv',dtype=str);s.sample_id=s.sample_id.astype(int);s=s.set_index('sample_id')
assert len(s)==s.index.nunique()==473
pick={(i,u) for i,r in s.iterrows() for u in r}
byid={}
for line in gzip.open(V/'pool.jsonl.gz'):
 t=json.loads(line);k=(t['sample_id'],t['uid'])
 if k not in pick:continue
 assert t['valid'];c=t['c'];L=np.array(t['L']);f=np.c_[np.array(t['xy'])%1,(.5+np.array(t['z'])/c)%1]
 if np.linalg.det(L)<0:L[:,1]*=-1;f[:,2]=(-f[:,2])%1
 a=dict(sample_id=k[0],uid=k[1],lattice=[[float(i),float(j),0] for i,j in L]+[[0,0,c]],frac=f.tolist(),elements=t['elements'])
 check(a);byid[k]=a
assert set(byid)==pick
items=[byid[i,u] for i,u in s.frozen800.items()]
(D/'validation/frozen800_predictions.json').write_text(json.dumps(items,allow_nan=False))
package({str(t['sample_id']):t for t in items},list(map(str,s.index)),D/'validation/validation_800_model.csv.zip')
refs=next(D.parent.glob('Hack*Latest/02*/validation_evaluation_only.jsonl.gz'))
y=pd.read_parquet(V/'cartesian_labels.parquet').set_index(['sample_id','uid'])
b=pd.read_csv(D/'validation/BH3_per_sample.csv').set_index('sample_id')
four=pd.read_csv(D.parent/'Official_Audit_2_8/400_per_sample.csv').set_index('sample_id')
eight=evaluate(items,refs).set_index('sample_id')
eight.to_csv(D/'validation/800_per_sample.csv')
assert np.allclose(eight.rms,y.loc[list(zip(s.index,s.frozen800)),'rms'],equal_nan=True)
models={'BH3':b,'ML400':four,'ML800':eight}
for name,u in s.items():
 a=y.loc[list(zip(s.index,u))].reset_index().set_index('sample_id');a['n']=b.n;a['valid']=1
 models[name]=a
summary=pd.DataFrame({k:summarize(a) for k,a in models.items()}).T
summary.to_csv(O/'comparison.csv');print(summary.round(4).to_string())
joined=pd.concat({k:a[['rms','hit','matched','raw_a','ce']] for k,a in list(models.items())[:3]},axis=1)
joined.to_csv(O/'paired_cases.csv')
common=joined.xs('rms',axis=1,level=1).dropna()
common.describe().to_csv(O/'common_three.csv')
stats=[];rng=np.random.default_rng(28)
for k,a in models.items():
 q=a.join(b,rsuffix='_b');w=q.rms-q.rms_b;g=(q.hit>q.hit_b).sum();l=(q.hit<q.hit_b).sum()
 row=dict(model=k,rescues=g,regressions=l,net=g-l,mcnemar=binomtest(g,g+l).pvalue if g+l else 1,shared=w.count(),mean_change=w.mean(),median_change=w.median(),shared_new=q.rms[w.notna()].mean(),shared_base=q.rms_b[w.notna()].mean())
 for p in [.25,.5,1.,2.]:
  v=(q.rms.fillna(p)-q.rms_b.fillna(p)).values
  ci=np.quantile(rng.choice(v,size=(2000,len(v))).mean(1),[.025,.975])
  row.update({f'delta{p}':v.mean(),f'lo{p}':ci[0],f'hi{p}':ci[1]})
 stats.append(row)
pd.DataFrame(stats).to_csv(O/'paired.csv',index=False)
