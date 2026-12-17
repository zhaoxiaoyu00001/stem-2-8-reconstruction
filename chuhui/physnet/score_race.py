"""Official scoring of every raced variant on the 315-image holdout (or test with --test):
picked candidate as is, and after the predicted height scale; StructureMatcher run live."""
import sys,glob,json,pickle
from pathlib import Path
from multiprocessing import Pool
import numpy as np,pandas as pd
import warnings;warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/chenchuhuihu/hackthon/bench');sys.path.insert(0,str(Path(__file__).resolve().parent))
from official_score import target,pred
from prep import scaled,M
TEST='--test' in sys.argv
TF='/home/chenchuhuihu/hackthon/data/'+('test_structures_EVAL_ONLY.jsonl' if TEST else None or '')
T={}
for f in (['test_structures_EVAL_ONLY.jsonl'] if TEST else ['structures.jsonl','structures_internal_SEALED.jsonl']):
 for l in open('/home/chenchuhuihu/hackthon/data/'+f):x=json.loads(l);T[x['hf_id']]=x
def rms(st,i):
 try:r=M.get_rms_dist(pred(st),target(T[i]));return np.nan if r is None else float(r[0])
 except Exception:return np.nan
def one(r):return rms(r['struct'],r['id']),rms(scaled(r['struct'],r['s']),r['id'])
def summ(x):x=np.array(x);ok=~np.isnan(x);return int(ok.sum()),round(float(x[ok].mean()),4),int((x<.1).sum())
if __name__=='__main__':
 rows=[]
 for p in sorted(glob.glob(str(Path(__file__).resolve().parent/('pred_test_*.pkl' if TEST else 'pred_holdout_*.pkl')))):
  R=pickle.load(open(p,'rb'))
  with Pool(100) as pool:res=pool.map(one,R)
  a,b=zip(*res);name=Path(p).stem.split('_',2)[2]
  m,e,u=summ(a);m2,e2,u2=summ(b)
  rows.append(dict(variant=name,pick_matched=m,pick_error=e,pick_under01=u,with_height_matched=m2,with_height_error=e2,with_height_under01=u2))
 print(pd.DataFrame(rows).sort_values('with_height_error').to_string(index=False))
