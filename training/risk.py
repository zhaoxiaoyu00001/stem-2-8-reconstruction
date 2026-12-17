"""Train only on frozen OOF shards. Selection never reads Validation outcomes."""
import os,sys,time,json,hashlib,joblib
from pathlib import Path
import numpy as np,pandas as pd
from xgboost import XGBClassifier,XGBRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
threadpool_limits(1)
D=Path(__file__).resolve().parents[1];M=D.parent/'06ML_independent_machine_learning';B=M/'18_precision800';O=D/'training'
P=[.25,.5,1.,2.]
opts=dict(n_estimators=45,max_depth=4,n_jobs=1,random_state=18,tree_method='hist',learning_rate=.1,max_bin=128)
def safe_features(x):
 # In the feature table dz is an integer count of free z parameters, never the measured error.
 v=x.dz.dropna();assert (v>=0).all() and (v==v.round()).all()
 return x.rename(columns={'dz':'z_free_dof'})
def build(x,y,F):
 X=x[F].astype('float32').fillna(-999)
 w=1/x.groupby('sample_id').sample_id.transform('size');w/=w.mean()
 a=y.rms.notna()
 m={}
 for k,t in [('hit',y.legacy_hit),('align',a.astype(int))]:
  m[k]=XGBClassifier(**opts).fit(X,t,sample_weight=w)
 for k in ['rms','xy','dz']:
  m[k]=XGBRegressor(**opts).fit(X[a],y.loc[a,k],sample_weight=w[a])
 return m
def raw(m,x,F):
 X=x[F].astype('float32').fillna(-999)
 return pd.DataFrame({k:(v.predict_proba(X)[:,1] if k in ('hit','align') else np.maximum(0,v.predict(X))) for k,v in m.items()},index=x.index)
def strategies(r,x):
 p=r['align'];h=r.hit
 z=pd.DataFrame(dict(M1=h,M2=-r.rms,M3=-np.hypot(r.xy,r.dz),M4=p,H3=x.tag.eq('BH3').astype(float)))
 assert z.H3.groupby(x.sample_id).sum().eq(1).all()
 for penalty in P:
  z['M5_'+str(penalty)]=-p*r.rms-(1-p)*penalty
 for w in [.25,.50,.75]:
  z['M6_'+str(w)]=w*h+(1-w)*p*np.exp(-r.rms/.1)
 return z
def choices(z,x):
 return pd.DataFrame({k:v.groupby(x.sample_id).idxmax() for k,v in z.items()})
def summary(ix,y):
 a=y.loc[ix];return dict(hits=a.legacy_hit.sum(),matched=a.matched.sum(),fail=a.rms.isna().sum(),a=a.raw_a.mean(),c=a.ce.mean(),aligned_mean=a.rms.mean(),**{'risk'+str(p):a.rms.fillna(p).mean() for p in P})
def report(c,y):
 return pd.DataFrame({k:summary(v,y) for k,v in c.items()}).T
def select(t):
 # Economic loss in Å, using mean of four predeclared sensitivity scenarios.
 q=t.loc[t.a.lt(.3)]
 if not len(q):q=t
 return (q.filter(regex='^risk').mean(axis=1)).idxmin()
def conservative(z,x,k,t):
 return z[k]+z.H3*t
def fit():
 start=time.time();F=json.load(open(B/'feature_schema.json'))['features']
 x=pd.read_parquet(B/'training_800_candidate_features.parquet');y=pd.read_parquet(B/'training_800_candidate_labels.parquet')
 assert x[['sample_id','uid']].equals(y[['sample_id','uid']])
 y=y[x.valid].reset_index(drop=True);x=x[x.valid].reset_index(drop=True)
 assert x.sample_id.nunique()==800 and x.groupby('formula').bank.nunique().max()==1
 x=safe_features(x);F=['z_free_dof' if k=='dz' else k for k in F]
 assert not set(F)&set(y.columns)
 parts=[];splits=[]
 for bank,g in x[['sample_id','formula','bank']].drop_duplicates().groupby('bank'):
  for j,(tr,te) in enumerate(GroupKFold(3).split(g,groups=g.formula)):
   t=g.iloc[tr];v=g.iloc[te];assert not set(t.formula)&set(v.formula)
   a=x.sample_id.isin(t.sample_id);b=x.sample_id.isin(v.sample_id)
   assert set(x[a].bank)==set(x[b].bank)=={bank}
   parts.append(raw(build(x[a],y[a],F),x[b],F));splits.append(v.assign(inner=j))
   print(bank,j,len(t),len(v),time.time()-start,flush=True)
 pd.concat(splits).to_csv(O/'cv.csv',index=False)
 r=pd.concat(parts).sort_index();assert r.index.equals(x.index)
 z=strategies(r,x);c=choices(z,x);summary0=report(c,y)
 k=select(summary0.loc[summary0.index.str.startswith('M6')])
 for t in [0,.025,.05,.1,.2,.4,1.]:z['M7_'+str(t)]=conservative(z,x,k,t)
 c=choices(z,x);tab=report(c,y);tab.to_csv(O/'oof_comparison.csv')
 frozen={key:select(tab.loc[tab.index.str.startswith(key)]) for key in ['M5','M6','M7']}
 winner=select(tab);conf=dict(selected=winner,variants=frozen,features=F,options=opts,penalties=P,seconds_before_final=time.time()-start)
 (O/'selection.json').write_text(json.dumps(conf,indent=2))
 pd.concat([x[['sample_id','uid']],r],axis=1).to_parquet(O/'oof_scores.parquet',index=False)
 model=build(x,y,F);joblib.dump((model,conf),O/'risk800.joblib',compress=2)
 print(winner,frozen,time.time()-start,flush=True)
def predict():
 model,conf=joblib.load(O/'risk800.joblib')
 V=M/'10_ML2_candidate_pool/val';x=pd.read_parquet(V/'frame.parquet');x=x[x.valid].reset_index(drop=True)
 x=safe_features(x);r=raw(model,x,conf['features']);z=strategies(r,x);k=conf['variants']['M6']
 for t in [0,.025,.05,.1,.2,.4,1.]:z['M7_'+str(t)]=conservative(z,x,k,t)
 idx=choices(z,x);assert len(idx)==473
 selected=pd.DataFrame({k:x.loc[v,'uid'].values for k,v in idx.items()},index=idx.index)
 selected['frozen800']=selected[conf['selected']]
 selected.to_csv(O/'blind_selection.csv')
 pd.concat([x[['sample_id','uid']],r],axis=1).to_parquet(O/'validation_scores.parquet',index=False)
if __name__=='__main__':fit();predict()
