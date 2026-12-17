"""Score every run's 352 test predictions with the leaderboard-identical scorer (bench/official_score.py):
RMSE over matched structures (AtomGen leaderboard) and lattice a/b/c MAE (stem_a/b/c leaderboards).
Each run is exported to bench/out/official_runs/<run>.jsonl first."""
import sys,json,glob,pickle,subprocess,os
from pathlib import Path
import numpy as np,pandas as pd,joblib
R=Path('/home/chenchuhuihu/hackthon');O=R/'bench/out';X=O/'official_runs';X.mkdir(exist_ok=True)
sys.path[:0]=[str(R/'bench'),str(R/'learning_based/physnet'),str(R/'learning_based/cnn_match')]
import picker_train as pt
from prep import scaled
TRUTH=str(R/'data/test_structures_EVAL_ONLY.jsonl')
def dump(name,rows):
 with open(X/f'{name}.jsonl','w') as f:
  for i,c in rows:f.write(json.dumps(dict(id=i,lattice=c['lattice'],frac=c['frac'],elements=c['elements']))+'\n')
# candidate structures of the test images (same for all pickers)
S={}
for p in glob.glob(str(O/'fwd_test/*.json')):
 d=json.load(open(p));S[d['id']]={c['candidate_id']:c for c in d['candidates']}
te=pt.prep(pd.read_parquet(O/'pick_test.parquet'))
def lgbm(name,path,extra=None):
 m,F=joblib.load(path);d=te if extra is None else extra(te);d=d.assign(s=m.predict(d[F]))
 rows=[]
 for i,g in d.groupby('id',sort=False):
  r1=g.iloc[0];b=g.loc[g.s.idxmax()];c=b if b.s>r1.s else r1;rows.append((i,S[i][int(c.candidate_id)]))
 dump(name,rows)
runs=[]
# predict.py runs (folders of JSON written by repo/predict.py)
for name,folder in [('01 old B3+H3 (team original)','test_run/pred'),('02 B3 alone','test_run_b3/pred'),('05 LightGBM picker 3155, predict.py','test_run_pick/pred')]:
 rows=[(json.load(open(p))['id'],json.load(open(p))) for p in glob.glob(str(O/folder/'*.json'))]
 dump(name,rows);runs.append(name)
# forward-image switch rule (frozen on validation): top3, switch if forward better by >0.02
rows=[]
for i,cs in S.items():
 c=sorted(cs.values(),key=lambda c:c['B3_rank'])[:3];r1=c[0];b=min(c,key=lambda c:c['fwd_nrmse'])
 rows.append((i,b if b['fwd_nrmse']<r1['fwd_nrmse']-.02 else r1))
dump('03 B3+H3 + forward-image switch',rows);runs.append('03 B3+H3 + forward-image switch')
lgbm('04 LightGBM picker 2209',O/'picker_lgbm.joblib');runs.append('04 LightGBM picker 2209')
lgbm('06 LightGBM sample-hidden practice',O/'picker_lgbm_sample.joblib');runs.append('06 LightGBM sample-hidden practice')
cnn=pd.read_parquet(R/'learning_based/cnn_match/cnn_scores.parquet')
def addcnn(d):
 d=d.merge(cnn,on=['id','candidate_id'],how='left').sort_values(['id','B3_rank']);g=d.groupby('id')
 for k in ['cnn_score','cnn_rms']:d[k+'_d1']=d[k]-g[k].transform('first');d[k+'_dmax' if k=='cnn_score' else k+'_dmin']=d[k]-(g[k].transform('max') if k=='cnn_score' else g[k].transform('min'))
 return d
lgbm('07 LightGBM + CNN features',R/'learning_based/cnn_match/picker_lgbm_cnn.joblib',addcnn);runs.append('07 LightGBM + CNN features')
# neural networks (pick + height correction)
for k,v in enumerate(['none_set','none_mlp','fourier_set','cnn_mlp','cnn_set','gnn_set']):
 P=pickle.load(open(R/f'learning_based/physnet/pred_test_{v}.pkl','rb'));name=f'{8+k:02d} NN {v.replace("_"," + ")} + height corr.'
 dump(name,[(p['id'],scaled(p['struct'],p['s'])) for p in P]);runs.append(name)
rows=[dict(run='00 Leader MicroscopyGPT (published)',matched=272,rmse=0.1098,a_mae=0.3358,b_mae=0.4009,c_mae=0.6174,under_0_1=156)]
for name in sorted(runs):
 out=X/f'{name}.csv'
 subprocess.run([sys.executable,str(R/'bench/official_score.py'),str(X/f'{name}.jsonl'),'--truth',TRUTH,'--out',str(out)],capture_output=True)
 d=pd.read_csv(out);m=d.rms.notna()
 rows.append(dict(run=name,matched=int(m.sum()),rmse=round(d.rms[m].mean(),4),a_mae=round(d.da.mean(),4),b_mae=round(d.db.mean(),4),c_mae=round(d.dc.mean(),4),under_0_1=int((d.rms<.1).sum())))
t=pd.DataFrame(rows);t.to_csv(O/'official_table.csv',index=False);print(t.to_string(index=False))
