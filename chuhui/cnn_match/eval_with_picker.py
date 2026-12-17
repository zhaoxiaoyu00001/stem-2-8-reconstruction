"""Add the CNN image-match scores as features to the LightGBM picker and compare, on the same
10% formula holdout and on the official test, against: old B3+H3 pick, picker without CNN, CNN alone."""
import sys,hashlib,json,numpy as np,pandas as pd
from pathlib import Path
sys.path.insert(0,'/home/chenchuhuihu/hackthon/bench');import picker_train as pt
HERE=Path(__file__).resolve().parent;O='/home/chenchuhuihu/hackthon/bench/out/'
cnn=pd.read_parquet(HERE/'cnn_scores.parquet')
def add_cnn(d):
 d=d.merge(cnn,on=['id','candidate_id'],how='left',validate='1:1');assert d.cnn_score.notna().all()
 d=d.sort_values(['id','B3_rank']);g=d.groupby('id')
 for k in ['cnn_score','cnn_rms']:d[k+'_d1']=d[k]-g[k].transform('first');d[k+'_dmax' if k=='cnn_score' else k+'_dmin']=d[k]-(g[k].transform('max') if k=='cnn_score' else g[k].transform('min'))
 return d
form={}
for f in ['structures.jsonl','structures_internal_SEALED.jsonl']:
 for l in open('/home/chenchuhuihu/hackthon/data/'+f):x=json.loads(l);form[x['hf_id']]=x['formula']
parts={'train2209':pt.tr,'validation':pt.va,'internal':pt.prep(pd.read_parquet(O+'pick_int.parquet'))}
al=add_cnn(pd.concat([d.assign(src=k) for k,d in parts.items()],ignore_index=True))
al['hold']=al.id.map(lambda i:int(hashlib.sha256(form[i].encode()).hexdigest(),16)%10==0)
te=add_cnn(pt.prep(pd.read_parquet(O+'pick_test.parquet')))
F0=list(pt.F);FC=F0+['cnn_score','cnn_rms','cnn_score_d1','cnn_score_dmax','cnn_rms_d1','cnn_rms_dmin']
def run(train,evald,title):
 rows=[dict(model='B3+H3 rank 1 (old pick)',**pt.base(evald)),
       dict(model='CNN alone (highest CNN score)',**pt.score(evald,evald.cnn_score.values,10,0))]
 for name,FF in [('picker without CNN',F0),('picker + CNN features',FC)]:
  pt.F=FF;m=pt.fit(train);rows.append(dict(model=name,**pt.score(evald,m.predict(evald[FF]),10,0)))
 print('\n'+title);print(pd.DataFrame(rows).to_string(index=False));return m
run(al[~al.hold],al[al.hold],'HOLDOUT (10% of formulas; CNN and picker never trained on them)')
m=run(al,te,'OFFICIAL TEST (352), picker trained on all 3155')
import joblib;joblib.dump((m,FC),HERE/'picker_lgbm_cnn.joblib')
