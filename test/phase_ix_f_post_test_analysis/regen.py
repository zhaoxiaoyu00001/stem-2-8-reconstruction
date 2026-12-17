"""Phase IX-F step 1: select the post-test analysis set and reconstruct the frozen candidate pools.

Selection (rule fixed before any figure/diagnostic was looked at):
  9 unregistered, 5 Cartesian RMSD > 1 A, 17 with 0.5 < RMSD <= 1 A (all of them), and 10 controls with RMSD < 0.05 A
  chosen deterministically as the first 10 by sha256(id) (no hand picking).
Pool reconstruction: the frozen inference stored only the pick + Top-10 ids/scores. The full candidate pool is
regenerated with the frozen code (Independent_Test_Evaluation/frozen_model, unmodified, imported as a library) from the
official test inputs only (image + question formula). Reproduction is verified per sample: Top-10 candidate ids and
LightGBM scores must equal the stored independent_run record exactly, and the pick must be identical. Nothing here
changes any prediction; output goes to Post_Test_Failure_Analysis/work (local only).
usage: regen.py select | regen.py run W NW"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,gzip,hashlib,time,traceback
from pathlib import Path
A=Path(__file__).resolve().parents[1];E=A.parent;T=E.parent
WORK=A/'work';SEL=WORK/'selection.json'
def h24(i):return hashlib.sha256(i.encode()).hexdigest()[:24]
def select():
    import pandas as pd
    d=pd.read_csv(E/'eval_only/per_sample_scores_independent_run.csv')
    g=dict(unregistered=d[d.registered==0].id.tolist(),gt1=d[d.rms>1].id.tolist(),
           r05_1=d[(d.rms>.5)&(d.rms<=1)].id.tolist(),
           control_lt005=sorted(d[d.rms<.05].id.tolist(),key=lambda i:hashlib.sha256(i.encode()).hexdigest())[:10])
    SEL.write_text(json.dumps(g,indent=1));print({k:len(v) for k,v in g.items()})
def run(w,nw):
    sys.path.insert(0,str(E/'frozen_model/inference'))
    import infer_2209 as I
    import numpy as np,pandas as pd
    from PIL import Image
    from imaging import Cell
    g=json.loads(SEL.read_text());ids=[i for v in g.values() for i in v]
    man={m['id']:m for m in json.load(open(T/'data/official_hf_c2db_stem/test_inputs/manifest.json'))}
    base=T/'data/official_hf_c2db_stem/test_inputs'
    for i in ids[w::nw]:
        out=WORK/'pools'/(h24(i)+'.json.gz')
        if out.exists():continue
        t0=time.time()
        try:
            m=man[i];b=(base/m['image']).read_bytes();assert hashlib.sha256(b).hexdigest()==m['image_sha256']
            im=np.asarray(Image.open(base/m['image']),float);q=I.formula_from_question(m['question'])
            d=I.generate_candidates(im,q,config={'oof':True})
            bs,strings=I.physical(d,-1);raw={json.loads(s)['candidate_id']:json.loads(s) for s in strings};p=I.finish(pd.DataFrame(bs))
            p=p[[('z' in raw[j]) for j in p.candidate_id]].copy()
            p['_r']=p.B3_rank.fillna(1e9);p=p.sort_values(['_r'],kind='stable')
            ranked=p[p.B3_rank.notna()]
            hv=dict(zip(p.candidate_id,I.pool.heights(p)));cells={};cs=[]
            for r in p.itertuples():
                t=raw[r.candidate_id];s,cc,frac=I.b3h3(t,hv[r.candidate_id]);Li=np.array(t['L'],float);key=np.round(Li,6).tobytes()
                if key not in cells:cells[key]=Cell(im,Li)
                mm=I.match(im,Li,I.render(Li,cc,frac,t['elements']),cell=cells[key])
                cs.append(dict(s,candidate_id=int(r.candidate_id),B3_rank=None if pd.isna(r.B3_rank) else int(r.B3_rank),
                    B3_score=float(r.B3_score) if pd.notna(r.B3_score) else None,R5=float(r.R5),fit_rmse=float(r.rmse),image_term=float(r.image),
                    scatter_term=float(r.scatter),k=int(r.k),fwd_nrmse=mm['nrmse'],fwd_pearson=mm['pearson'],fwd_shift=mm['shift'],
                    L_img=Li.tolist(),c=float(cc),generation_path=r.generation_path,wp=r.wp,gp=r.gp,layer_group=r.layer_group,
                    period_index=int(r.period_index),area_ratio=float(r.area_ratio),columns=int(r.columns),atoms=int(r.atoms)))
            top=[c for c in cs if c['B3_rank'] is not None][:10]
            sc=I.BOOSTER.predict(I.table(top),num_threads=1).tolist();j=int(np.argmax(sc))
            ref=json.load(open(E/'predictions/independent_run'/(h24(i)+'.json')))
            rep=dict(top10_ids_equal=[c['candidate_id'] for c in top]==ref['candidate_ids'],scores_equal=sc==ref['scores'],
                     pick_equal=top[j]['candidate_id']==ref['candidate_id'] and top[j]['frac']==ref['frac'] and top[j]['lattice']==ref['lattice'])
            for k,c in enumerate(cs):c['in_top10']=int(c['B3_rank'] is not None and k<len(top) and c is top[k]);c['picker_score']=sc[k] if c['in_top10'] else None
            rec=dict(id=i,formula=q,pick=ref['candidate_id'],reproduction=rep,n_pool=len(cs),n_ranked=int(len(ranked)),
                     n_periods=len(d['lat']),candidates=cs,seconds=time.time()-t0)
        except Exception:
            rec=dict(id=i,status='error',error=traceback.format_exc()[-1500:])
        tmp=out.with_suffix('.part');tmp.write_bytes(gzip.compress(json.dumps(rec).encode()));tmp.replace(out)
        print(i,rec.get('n_pool'),rec.get('reproduction'),round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    select() if sys.argv[1]=='select' else run(int(sys.argv[2]),int(sys.argv[3]))
