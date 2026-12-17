"""Independent final evaluator for Task 2.8 (frozen predictions vs official answers).
Answer text (HF knc6/microscopygpt-c2db-stem, column 'answer'): line1 a b c, line2 alpha beta gamma, then 'El x y z'
lines; trailing '. The miller index is (...)'. Truth cell: a along x, b in-plane at gamma, c along z (same convention
as the local Training structures L_A). Metrics are kept separate:
  JARVIS  : StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3).get_rms_dist(pred, target)[0]  (dimensionless,
            normalised by (V/N)^(1/3)); mean over matched only, as jarvis_leaderboard rebuild.py L467-500.
  CART    : Final_Submission/runtime/10_ML2_candidate_pool/cartesian.py score() in Angstrom.
  LATTICE : |a|,|b|,|c| from predicted lattice vector norms vs answer; angles from pymatgen Lattice.
modes:
  parser_check : parse TRAIN answers and compare with local Training structures (no test data touched)
  score --confirmed : read sealed TEST answers once and write aggregate results (only after permission is confirmed)"""
import sys,json,re,hashlib,os
from pathlib import Path
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent;T=H.parent;RT=T/'Final_Submission/runtime'
DATA=T/'data/official_hf_c2db_stem'
def parse_answer(s):
    body=s.split('. The miller index')[0].strip().splitlines()
    a,b,c=map(float,body[0].split());al,be,ga=map(float,body[1].split())
    el=[];fr=[]
    for line in body[2:]:
        p=line.split();el.append(p[0]);fr.append([float(v) for v in p[1:4]])
    g=np.radians(ga);assert abs(al-90)<1e-6 and abs(be-90)<1e-6,(al,be)
    L=np.array([[a,0,0],[b*np.cos(g),b*np.sin(g),0],[0,0,c]])
    return dict(abc=[a,b,c],angles=[al,be,ga],elements=el,frac=fr,L_A=L.tolist())
def zmap():
    import csv
    return {r['element']:int(float(r['Z'])) for r in csv.DictReader(open(RT/'00_baseline/element_properties_complete.csv'))}
def cart_truth(t,Z):return dict(frac=t['frac'],L_A=t['L_A'],Z=[Z[e] for e in t['elements']])
def parser_check():
    sys.path.insert(0,str(T/'.venv_hfread/lib'));import subprocess
    out=subprocess.run([str(T/'.venv_hfread/bin/python'),'-I','-c',
        "import pyarrow.parquet as pq,json,sys;t=pq.read_table(sys.argv[1],columns=['id','answer']);json.dump(t.to_pylist(),sys.stdout)",
        str(DATA/'train_meta/train-00000-of-00001.parquet')],capture_output=True,text=True,check=True).stdout
    A={r['id']:parse_answer(r['answer']) for r in json.loads(out)}
    Z=zmap();loc={}
    for l in open(T/'Hackathon_2.8_CS_Handoff_v1/02_Data_and_Splits/structures/train.jsonl'):
        r=json.loads(l)['raw'];loc[r['id']]=r
    common=[i for i in loc if i in A];dl=df=0.;bad=0
    for i in common:
        a=A[i];r=loc[i]
        same_el=[Z[e] for e in a['elements']]==list(r['Z'])
        if not same_el:bad+=1;continue
        dl=max(dl,np.abs(np.array(a['L_A'])-np.array(r['L_A'])).max());d=np.array(a['frac'])-np.array(r['frac']);df=max(df,np.abs(d-np.round(d)).max())  # periodic
    res=dict(train_answers=len(A),local_training_structures=len(loc),common=len(common),element_order_mismatch=bad,max_lattice_diff=dl,max_frac_diff=df)
    (H/'parser_check.json').write_text(json.dumps(res,indent=1));print(res)
if __name__=='__main__':
    if sys.argv[1]=='parser_check':parser_check()
    elif sys.argv[1]=='score':
        assert '--confirmed' in sys.argv,'test answers may only be read after permission is confirmed'
        raise SystemExit('scoring step is enabled separately after confirmation')
