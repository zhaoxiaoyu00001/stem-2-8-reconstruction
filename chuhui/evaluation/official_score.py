"""Leaderboard-identical scoring (jarvis_leaderboard rebuild.py, AtomGen rmse branch):
StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3).get_rms_dist(pred, target)[0], averaged over MATCHED items only;
unreadable / unmatched predictions are skipped. Also lattice a/b/c MAE (the stem_a/b/c leaderboards).
Additionally reports the match rate, which the leaderboard number hides.

usage: official_score.py PRED_DIR_OR_JSONL [--split validation]
PRED: a predict.py output folder (*.json with id, lattice, frac, elements) or JSONL of the same records.
ids must be HF ids (e.g. MoSSe-de7ac5fc6945_1x1x1_001)."""
import sys,json,argparse
from pathlib import Path
import numpy as np
from pymatgen.core import Structure,Lattice
from pymatgen.analysis.structure_matcher import StructureMatcher
ROOT=Path(__file__).resolve().parents[1]
def target(s):
 a,b,c=s['abc'];al,be,ga=s['angles']
 return Structure(Lattice.from_parameters(a,b,c,al,be,ga),s['elements'],s['frac'])
def pred(t):
 return Structure(np.array(t['lattice'],float),t['elements'],np.array(t['frac'],float))
def load(p):
 p=Path(p)
 if p.is_dir():return [json.loads(f.read_text()) for f in sorted(p.glob('*.json'))]
 return [json.loads(l) for l in open(p)]
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('pred');ap.add_argument('--out');ap.add_argument('--truth',default=str(ROOT/'data/structures.jsonl'))
 a=ap.parse_args()
 S={s['hf_id']:s for s in map(json.loads,open(a.truth))}
 m=StructureMatcher(stol=0.5,angle_tol=10,ltol=0.3)
 rows=[]
 for t in load(a.pred):
  s=S[t['id']];assert s['split']!='internal'
  T=target(s);r=None
  try:
   P=pred(t);d=m.get_rms_dist(P,T);r=None if d is None else float(d[0])
   abc=P.lattice.abc
  except Exception:abc=(np.nan,)*3
  rows.append(dict(id=t['id'],rms=r,da=abs(abc[0]-T.lattice.abc[0]),db=abs(abc[1]-T.lattice.abc[1]),dc=abs(abc[2]-T.lattice.abc[2])))
 import pandas as pd
 d=pd.DataFrame(rows);n=len(d);mt=d.rms.notna()
 print(f'N={n}  matched={mt.sum()} ({mt.mean():.1%})')
 print(f'OFFICIAL rmse (mean over matched) = {d.rms[mt].mean():.4f}   [leader MicroscopyGPT: 0.1098]')
 print(f'lattice MAE a={d.da.mean():.4f} b={d.db.mean():.4f} c={d.dc.mean():.4f}   [leader a=0.3358 b=0.4009 c=0.6174]')
 print(f'matched rms < 0.1: {(d.rms<.1).sum()}  median rms {d.rms[mt].median():.4f}')
 if a.out:d.to_csv(a.out,index=False)
