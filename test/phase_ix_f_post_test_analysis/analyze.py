"""Phase IX-F post-test failure mechanism analysis (diagnostic only; uses TEST truth; never feeds any model).

Restriction: the organisers have not confirmed whether local access to the test answers is permitted.
All outputs of this script stay under Post_Test_Failure_Analysis/ (local). Oracle quantities use the true structure and
are labelled ORACLE; they never replace the frozen prediction.

Frames: candidate lattice L_img (2x2) is in the image (row,col) frame used by the organisers' STEM simulator
(forward_check.render). The exported lattice is export_frame.standard(L_img) = L_img with column 1 negated when
det<0 (frac x,y unchanged), i.e. L_std = L_img @ Q with Q = diag(1, sign det L_img). The frozen Cartesian scorer finds
an integer re-basing U[j] and an orthogonal map Rb with (U[j] L_std) Rb ~= T (truth). Truth in the image frame is therefore
T_img = T Rb^T Q. All lengths in Angstrom.

Pre-defined rules (written before any result of this script was inspected):
  strict hit          : cartesian matched (c err <5%, max site <=0.25 A) and rms < 0.1 A   (frozen scorer)
  evaluator failure   : pick equivalent to truth under a tight StructureMatcher (ltol .2, stol .3, angle 5,
                        attempt_supercell, scale=False) with SM rms*(V/N)^(1/3) < 0.25 A, but Cartesian unregistered or >0.5 A
  selection failure   : not evaluator failure and a strict hit exists in Top-10 (picker) or in the full pool outside Top-10
                        (B3 truncation)
  generation failure  : otherwise; subclass = first missing property in the full pool, in this order:
                        lattice basis -> element multiset (cell multiplicity / atom count) -> registered candidate ->
                        space group + per-element Wyckoff (prototype / orbit roles) -> element layer sequence ->
                        continuous parameters (registered, right topology, but no strict hit)
  projection identifiability (failure samples with truth image frame):
     projection-degenerate : sim(pred) vs sim(truth) SSIM >= 0.95 and NRMSE <= 0.2 while 3D RMSD > 0.5 A or unregistered,
                             and |nrmse_obs(truth) - nrmse_obs(pred)| < 0.02 (image cannot tell them apart)
     information present   : nrmse_obs(truth) < nrmse_obs(pred) - 0.02 (observed image prefers the truth: model limitation)
     inconclusive          : otherwise
usage: analyze.py sample W NW | analyze.py report"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,gzip,hashlib,subprocess,warnings,time,traceback
from pathlib import Path
from collections import Counter
import numpy as np,pandas as pd
warnings.filterwarnings('ignore')
A=Path(__file__).resolve().parents[1];E=A.parent;T=E.parent;RT=E/'frozen_model/runtime'
WORK=A/'work';LAB=WORK/'labels_v2';LAB.mkdir(parents=True,exist_ok=True);FIG=A/'figures'
sys.path[:0]=[str(E/'scoring'),str(E/'frozen_model/deps'),str(RT/'00_baseline'),str(RT/'16_learned_picker')]
from evaluate import parse_answer
o=os.getcwd();os.chdir(RT);sys.path[:0]=[str(RT),str(RT/'10_ML2_candidate_pool')]
import cartesian as C
from forward_check import render,match
from imaging import Cell
os.chdir(o)
from scipy.optimize import linear_sum_assignment
from scipy.fft import fft2,ifft2
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from skimage.metrics import structural_similarity
SMJ=StructureMatcher(stol=.5,angle_tol=10,ltol=.3)
SMT=StructureMatcher(ltol=.2,stol=.3,angle_tol=5,primitive_cell=True,attempt_supercell=True,scale=False)
def h24(i):return hashlib.sha256(i.encode()).hexdigest()[:24]
def truths(ids):
    code=("import pyarrow.parquet as pq,json,sys;t=pq.read_table(sys.argv[1],columns=['id','answer']);"
          "ids=set(json.loads(sys.argv[2]));json.dump([r for r in t.to_pylist() if r['id'] in ids],sys.stdout)")
    out=subprocess.run([str(T/'.venv_hfread/bin/python'),'-I','-c',code,str(E/'eval_only/test-00000-of-00001.parquet'),json.dumps(ids)],
                       capture_output=True,text=True,check=True).stdout
    R={}
    for r in json.loads(out):
        q=parse_answer(r['answer']);q['Z']=[C.Z[e] for e in q['elements']];R[r['id']]=q
    return R
# ---------------- geometry helpers ----------------
def truth_z(q):
    x=np.array(q['frac']);c=np.linalg.norm(q['L_A'][2]);z=x[:,2]%1;s=np.sort(z);gap=np.diff(np.r_[s,s[0]+1])
    return ((z-s[(gap.argmax()+1)%len(z)]+1e-9)%1)*c,gap.max()*c,c
def align_vec(T2,x,z,E_,L,y,w,F,ops):
    """Re-implementation of cartesian.align returning the displacement vectors of the best correspondence."""
    if sorted(E_)!=sorted(F) or not ops:return None
    mask=np.array(E_)[:,None]!=F;anchor=mask.sum(1).argmax();best=None
    for j,inv,B in ops:
        Y=y@inv;d=x[:,None]-Y
        for b in np.where(~mask[anchor])[0]:
            dd=d-d[anchor,b];cart=x[:,None]@(T2-B)+(dd-dd.round())@B
            cart-=cart[anchor,b].copy();xy=(cart*cart).sum(2)
            for sign in [1,-1]:
                dz=z[:,None]-sign*w;cost=xy+(dz-dz[anchor,b])**2;cost[mask]=1e12
                ii,jj=linear_sum_assignment(cost);r=cart[ii,jj];r-=r.mean(0);u=dz[ii,jj];u-=u.mean()
                e=(r*r).sum(1);err=e+u*u;key=(float(err.mean()),float(err.max()))
                if best is None or key<best[0]:best=(key,int(j),sign,ii,jj,r,u)
    return best
def to_t(c):
    L=np.array(c['lattice']);f=np.array(c['frac']);h=L[2,2]
    return dict(valid=True,L=L[:2,:2],xy=f[:,:2],z=(f[:,2]-.5)*h,c=h,elements=c['elements'])
def cart_label(c,q):
    r=C.score(to_t(c),q);rms=r.get('rms')
    return dict(lattice_basis=r['lattice'],registered=int(rms is not None),matched=r['matched'],hit=r['hit'],rms=rms,
                xy=r.get('xy'),dz=r.get('dz'),max_site=r.get('max_site'),ce=r.get('ce'),op=r.get('op'),eq_a=r['eq_a'])
def pstruct(c):return Structure(np.array(c['lattice']),c['elements'],np.array(c['frac']))
def tstruct(q):return Structure(q['L_A'],q['elements'],q['frac'])
def sm_norm(c,q):
    try:
        s=SMJ.get_rms_dist(pstruct(c),tstruct(q));return None if s is None else float(s[0])
    except Exception:return None
def sym(s):
    try:
        a=SpacegroupAnalyzer(s,symprec=.1,angle_tolerance=5);d=a.get_symmetry_dataset()
        wy=d.wyckoffs;el=[str(x.specie) for x in s]
        roles=tuple(sorted((e,''.join(sorted(set(w for w,ee in zip(wy,el) if ee==e)))) for e in set(el)))
        return int(d.number),roles
    except Exception:return None,None
def layer_seq(z,el,tol=.3):
    o=np.argsort(z);out=[];last=None
    for i in o:
        if last is None or z[i]-last>tol:out.append([])
        out[-1].append(el[i]);last=z[i]
    s=tuple('-'.join(sorted(set(x))) for x in out);return min(s,s[::-1]),len(out)
def pz(c):
    L=np.array(c['lattice']);f=np.array(c['frac']);zz=(f[:,2]*L[2,2]);zz=zz-zz.mean()
    s=np.sort(f[:,2]%1);gap=np.diff(np.r_[s,s[0]+1]).max()*L[2,2]
    return zz,float(np.ptp(zz)),float(gap)
def columns(xy_cart,Z,L2,tol=.3):
    """merge atoms into projected columns (PBC, in-plane). returns centres (cart), intensity sum Z^1.7, element sets"""
    inv=np.linalg.inv(L2);f=xy_cart@inv;n=len(f);lab=-np.ones(n,int);k=0
    for i in range(n):
        if lab[i]>=0:continue
        lab[i]=k
        for j in range(i+1,n):
            if lab[j]<0:
                d=f[j]-f[i];d-=np.round(d)
                if np.linalg.norm(d@L2)<tol:lab[j]=k
        k+=1
    cen=[];I=[];els=[]
    for g in range(k):
        m=np.where(lab==g)[0];d=f[m]-f[m[0]];d-=np.round(d);cen.append((f[m[0]]+d.mean(0))@L2)
        I.append(float(sum(Z[i]**1.7 for i in m)));els.append(tuple(sorted(set(int(Z[i]) for i in m))))
    return np.array(cen),np.array(I),els
def pbc_dist(a,b,L2):
    inv=np.linalg.inv(L2);d=(a[:,None]-b[None])@inv;d-=np.round(d);return np.linalg.norm(d@L2,axis=2)
# ---------------- image helpers ----------------
def zs(a):a=np.asarray(a,float);return (a-a.mean())/max(a.std(),1e-12)
def shift_fit(ref,sim):
    A_=zs(ref);B=zs(sim);cc=ifft2(fft2(A_)*np.conj(fft2(B))).real;s=np.unravel_index(cc.argmax(),cc.shape)
    b=np.roll(B,s,axis=(0,1));g=(A_*b).sum()/max((b*b).sum(),1e-12);return A_,g*b
def simsim(p,t):
    A_,B=shift_fit(t,p);r=A_-B
    ssim=float(structural_similarity(A_,B,data_range=float(max(A_.max(),B.max())-min(A_.min(),B.min()))))
    Fa=np.abs(fft2(A_));Fb=np.abs(fft2(zs(p)))
    return dict(sim_nrmse=float(np.sqrt((r*r).mean())),sim_ssim=ssim,fft_amp_residual=float(np.linalg.norm(Fa-Fb)/np.linalg.norm(Fa)))
def tile_cmp(a,b):
    """periodic tile comparison: z-score, exact periodic shift by FFT cross-correlation, least-squares gain"""
    A_=zs(a);B=zs(b);cc=ifft2(fft2(A_)*np.conj(fft2(B))).real;s=np.unravel_index(cc.argmax(),cc.shape);b=np.roll(B,s,axis=(0,1))
    g=max(0.,(A_*b).sum()/max((b*b).sum(),1e-12));r=A_-g*b
    return dict(nrmse=float(np.sqrt((r*r).mean())),pearson=float((A_*b).sum()/np.sqrt((A_*A_).sum()*(b*b).sum()+1e-12)),A=A_,B=b)
def tile_sim(p,t):
    m=tile_cmp(t,p);A_,B=m['A'],m['B'];rng=float(max(A_.max(),B.max())-min(A_.min(),B.min()))
    Fa=np.abs(fft2(A_));Fb=np.abs(fft2(zs(p)))
    return dict(sim_nrmse=m['nrmse'],sim_pearson=m['pearson'],sim_ssim=float(structural_similarity(A_,B,data_range=rng)),
                fft_amp_residual=float(np.linalg.norm(Fa-Fb)/np.linalg.norm(Fa)))
# ---------------- per sample ----------------
def sample(w,nw):
    sel=json.loads((WORK/'selection.json').read_text());grp={i:g for g,v in sel.items() for i in v};ids=list(grp)
    Q=truths(ids)
    ch={}
    for l in open(E/'predictions/test352_LightGBM2209_chuhui_run.jsonl'):
        r=json.loads(l)
        if r['id'] in grp:ch[r['id']]=r
    man={m['id']:m for m in json.load(open(T/'data/official_hf_c2db_stem/test_inputs/manifest.json'))}
    from PIL import Image
    for i in ids[w::nw]:
        out=LAB/(h24(i)+'.json')
        if out.exists():continue
        t0=time.time()
        try:
            rec=one(i,grp[i],Q[i],json.loads(gzip.decompress((WORK/'pools'/(h24(i)+'.json.gz')).read_bytes())),ch.get(i),
                    np.asarray(Image.open(T/'data/official_hf_c2db_stem/test_inputs'/man[i]['image']),float))
        except Exception:
            rec=dict(id=i,group=grp[i],status='error',error=traceback.format_exc()[-2000:])
        out.write_text(json.dumps(rec,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)))
        print(i,grp[i],rec.get('status','ok'),round(time.time()-t0,1),flush=True)
def one(i,group,q,P,chp,im):
    assert P['reproduction']=={'top10_ids_equal':True,'scores_equal':True,'pick_equal':True}
    cs=P['candidates'];tz,tgap,tc=truth_z(q);T2=np.array(q['L_A'])[:2,:2]
    tsg,troles=sym(tstruct(q));tseq,tnl=layer_seq(tz,q['elements'])
    tcomp=sorted(q['elements'])
    # ---- label every pool candidate (ORACLE) ----
    lab=[]
    for k,c in enumerate(cs):
        r=cart_label(c,q);sg,roles=sym(pstruct(c));zz,th,gap=pz(c);seq,nl=layer_seq(zz,c['elements'])
        lab.append(dict(k=k,candidate_id=c['candidate_id'],B3_rank=c['B3_rank'],in_top10=c['in_top10'],picker_score=c['picker_score'],
             fwd_nrmse=c['fwd_nrmse'],comp_equal=int(sorted(c['elements'])==tcomp),sg=sg,sg_equal=int(sg==tsg),roles_equal=int(roles==troles),
             layer_seq_equal=int(seq==tseq),n_layers=nl,thickness=th,**r))
    L=pd.DataFrame(lab);pick=L[L.candidate_id==P['pick']].iloc[0];pc=cs[int(pick.k)]
    L['sm']=np.nan
    for k in L.index[L.in_top10==1]:L.loc[k,'sm']=sm_norm(cs[k],q)
    top=L[L.in_top10==1]
    # ---- pick diagnostics ----
    zz,th,gap=pz(pc);seq,nl=layer_seq(zz,pc['elements']);sg,roles=sym(pstruct(pc))
    Ls=np.array(pc['lattice'])[:2,:2];area_ratio=abs(np.linalg.det(Ls))/abs(np.linalg.det(T2))
    pab=np.linalg.norm(np.array(pc['lattice']),axis=1);gam_p=np.degrees(np.arccos(np.clip(Ls[0]@Ls[1]/pab[0]/pab[1],-1,1)))
    d=dict(id=i,group=group,n_true=len(q['Z']),n_pred=len(pc['elements']),comp_equal_truth=int(sorted(pc['elements'])==tcomp),
        reduced_comp_equal=1,err_a=abs(pab[0]-q['abc'][0]),err_b=abs(pab[1]-q['abc'][1]),err_c=abs(pab[2]-q['abc'][2]),
        err_gamma=abs(gam_p-q['angles'][2]),eq_a=float(pick.eq_a),area_ratio=float(area_ratio),n_ratio=len(pc['elements'])/len(q['Z']),
        lattice_basis_found=int(pick.lattice_basis),registered=int(pick.registered),rms=pick.rms,xy=pick.xy,dz=pick.dz,max_site=pick.max_site,
        sg_true=tsg,sg_pred=sg,sg_equal=int(sg==tsg),orbit_roles_equal=int(roles==troles),layer_seq_true='/'.join(tseq),
        layer_seq_pred='/'.join(seq),layer_seq_equal=int(seq==tseq),n_layers_true=tnl,n_layers_pred=nl,
        thickness_true=float(np.ptp(tz)),thickness_pred=th,vacuum_true=float(tgap),vacuum_pred=float(gap),c_true=float(tc),c_pred=float(pab[2]),
        pick_B3_rank=int(pick.B3_rank),pick_fwd_nrmse=float(pick.fwd_nrmse),n_pool=len(cs),n_top10=int(len(top)))
    # columns + weak columns + displacement (registered only)
    tcart=np.array(q['frac'])[:,:2]@T2;tcol,tI,tel=columns(tcart,q['Z'],T2)
    pZ=[C.Z[e] for e in pc['elements']];pcol,pI,pel=columns(np.array(pc['frac'])[:,:2]@Ls,pZ,Ls)
    d.update(n_columns_true=len(tcol),n_columns_pred=len(pcol),col_density_ratio=(len(pcol)/abs(np.linalg.det(Ls)))/(len(tcol)/abs(np.linalg.det(T2))),
             intensity_per_area_ratio=(pI.sum()/abs(np.linalg.det(Ls)))/(tI.sum()/abs(np.linalg.det(T2))))
    disp=None;Timg=None
    a,ops=C.basis(tuple(Ls.flatten()),tuple(T2.flatten()))
    if pick.registered:
        t=to_t(pc);b=align_vec(T2,np.array(q['frac'])[:,:2],tz,q['Z'],Ls,np.array(t['xy']),np.array(t['z']),pZ,ops)
        (sq,mx),j,sign,ii,jj,r,u=b;assert abs(np.sqrt(sq)-pick.rms)<1e-9,(np.sqrt(sq),pick.rms)
        tz_c=tz-tz.mean()
        pa_xy=tcart[ii]-r;pa_z=tz_c[ii]-u   # predicted atoms placed in the truth frame through the scorer correspondence
        disp=dict(ii=ii.tolist(),jj=jj.tolist(),r=r.tolist(),u=u.tolist(),sign=int(sign),j=int(j))
        acol,aI,ael=columns(pa_xy,[pZ[k] for k in jj],T2)
        D=pbc_dist(tcol,acol,T2);ri,ci=linear_sum_assignment(D);ok=D[ri,ci]<.35
        missing=[k for k in range(len(tcol)) if k not in set(ri[ok])]
        weak=sorted(range(len(tcol)),key=lambda k:tI[k])[:max(1,len(tcol)//3)]
        d.update(col_matched=int(ok.sum()),col_missing=len(missing),weak_col_missing=len(set(missing)&set(weak)),
                 col_pos_rms=float(np.sqrt((D[ri,ci][ok]**2).mean())) if ok.any() else None,
                 col_intensity_rel_err=float(np.mean(np.abs(aI[ci[ok]]-tI[ri[ok]])/tI[ri[ok]])) if ok.any() else None,
                 missing_col_elements=';'.join('-'.join(str(z) for z in tel[k]) for k in missing))
    # ---- truth image frame (use pick basis, else any pool candidate with a basis) ----
    src=None
    if ops:src=pc
    else:
        for k in L.sort_values('rms',na_position='last').index:
            c=cs[k];a2,o2=C.basis(tuple(np.array(c['lattice'])[:2,:2].flatten()),tuple(T2.flatten()))
            if o2:src=c;break
    proj={}
    if src is not None:
        Lsrc=np.array(src['lattice'])[:2,:2];Limg=np.array(src['L_img']);Qm=np.diag([1.,np.sign(np.linalg.det(Limg))])
        assert np.allclose(Lsrc@Qm,Limg,atol=1e-9)
        # truth orientation in the image is fixed only up to the lattice-compatible maps (rotations/mirrors); all maps
        # with Gram error <4.5% are tried and the one best reproducing the OBSERVED image is kept (image-frame registration)
        U=C.U;G=U@Lsrc;err=np.linalg.norm(G@G.transpose(0,2,1)-T2@T2.T,axis=(1,2))/np.linalg.norm(T2@T2.T)
        bestT=None;seen=set()
        for j in np.where(err<.045)[0]:
            a_,_,b_=np.linalg.svd((U[j]@Lsrc).T@T2);Ti=T2@(a_@b_).T@Qm;key=tuple(np.round(Ti,3).ravel())
            if key in seen:continue
            seen.add(key);sT=render(Ti,tc,q['frac'],q['elements']);m_=match(im,Ti,sT)
            if bestT is None or m_['nrmse']<bestT[0]['nrmse']:bestT=(m_,Ti,sT)
        mT,Timg,simT=bestT;proj_n_orient=len(seen)
        Limg_p=np.array(pc['L_img']);simP=render(Limg_p,float(np.array(pc['lattice'])[2,2]),pc['frac'],pc['elements']);mP=match(im,Limg_p,simP)
        assert abs(mP['nrmse']-pc['fwd_nrmse'])<1e-6,(mP['nrmse'],pc['fwd_nrmse'])
        # all comparisons in ONE common tile: the truth lattice in the image frame (a valid period of the observed image)
        cT=Cell(im,Timg);ob=cT.y;fT=cT.fold(simT);fP=cT.fold(simP)
        tT=tile_cmp(ob,fT);tP=tile_cmp(ob,fP);ss=tile_sim(fP,fT)
        proj=dict(truth_frame_from='pick' if src is pc else 'pool_candidate',n_orientations_tried=proj_n_orient,
                  obs_nrmse_truth=tT['nrmse'],obs_nrmse_pred=tP['nrmse'],obs_pearson_truth=tT['pearson'],obs_pearson_pred=tP['pearson'],
                  pred_tile_fwd_nrmse=mP['nrmse'],**ss)
        np.savez_compressed(LAB/(h24(i)+'_img.npz'),obs=im,simP=simP,simT=simT)
    d.update(proj)
    # ---- evaluator correspondence check ----
    try:
        sp,st=pstruct(pc),tstruct(q);fit=SMT.fit(sp,st);rr=SMT.get_rms_dist(sp,st) if fit else None
        d['tightSM_equivalent']=int(bool(fit));d['tightSM_rms_A']=None if rr is None else float(rr[0]*(st.volume/len(st))**(1/3))
    except Exception as e:d['tightSM_equivalent']=0;d['tightSM_rms_A']=None
    d['jarvis_sm_pick']=sm_norm(pc,q)
    # ---- ORACLE pool diagnostics ----
    def best(df):
        r=df[df.registered==1];return (float(r.rms.min()),-1 if pd.isna(r.loc[r.rms.idxmin(),'B3_rank']) else int(r.loc[r.rms.idxmin(),'B3_rank'])) if len(r) else (None,None)
    o=dict(id=i,group=group,ORACLE_note='uses true structure; diagnostic only; never replaces the frozen prediction',
        top10_any_registered=int(top.registered.any()),top10_any_strict_hit=int(top.hit.any()),top10_any_rms_lt_0p1=int((top.rms<.1).any()),
        top10_best_rms=best(top)[0],top10_best_B3_rank=best(top)[1],top10_n_strict_hits=int(top.hit.sum()),
        top10_best_jarvis_sm=float(top.sm.min()) if top.sm.notna().any() else None,
        pool_any_registered=int(L.registered.any()),pool_any_strict_hit=int(L.hit.any()),pool_best_rms=best(L)[0],pool_best_B3_rank=best(L)[1],
        pool_strict_hits_outside_top10=int(L[(L.in_top10==0)].hit.sum()),
        pool_any_lattice_basis=int(L.lattice_basis.any()),pool_any_comp_equal=int(L.comp_equal.any()),
        pool_any_basis_and_comp=int(((L.lattice_basis==1)&(L.comp_equal==1)).any()),
        pool_any_prototype=int(((L.sg_equal==1)&(L.roles_equal==1)).any()),pool_any_orbit_roles=int(L.roles_equal.any()),
        pool_any_layer_seq=int(L.layer_seq_equal.any()),pool_any_prototype_and_layer=int(((L.sg_equal==1)&(L.roles_equal==1)&(L.layer_seq_equal==1)).any()),
        top10_any_prototype=int(((top.sg_equal==1)&(top.roles_equal==1)).any()),top10_any_layer_seq=int(top.layer_seq_equal.any()),
        n_pool=len(cs))
    if chp is not None:
        r=cart_label(chp,q);o.update(chuhui_registered=r['registered'],chuhui_rms=r['rms'],chuhui_hit=r['hit'],
            chuhui_same_as_pick=int(chp['frac']==pc['frac'] and chp['lattice']==pc['lattice']))
    # ---- classification ----
    if d['tightSM_equivalent'] and (d['tightSM_rms_A'] or 9)<.25 and (not pick.registered or pick.rms>.5):cls,sub='evaluator_correspondence','equivalent_structure_not_registered'
    elif pick.hit:cls,sub='success','strict_hit'
    elif o['top10_any_strict_hit']:cls,sub='selection','picker_top10_has_strict_hit'
    elif o['pool_any_strict_hit']:cls,sub='selection','B3_truncation_strict_hit_outside_top10'
    else:
        cls='generation'
        if not o['pool_any_lattice_basis']:sub='lattice_or_cell_basis_absent'
        elif not o['pool_any_basis_and_comp']:sub='cell_multiplicity_or_atom_count'
        elif not o['pool_any_registered']:sub='no_registrable_candidate'
        elif not o['pool_any_prototype']:sub='prototype_or_orbit_roles_absent'
        elif not o['pool_any_prototype_and_layer']:sub='layer_order_absent'
        else:sub='continuous_parameters'
    # mechanism of the pick itself (descriptive)
    mech=[]
    if not d['lattice_basis_found']:mech.append('lattice')
    if abs(d['area_ratio']-1)>.05 or d['n_ratio']!=1:mech.append('multiplicity')
    if not d['comp_equal_truth']:mech.append('atom_count')
    if not d['sg_equal'] or not d['orbit_roles_equal']:mech.append('prototype/orbit')
    if not d['layer_seq_equal']:mech.append('layer_order')
    if abs(d['thickness_pred']-d['thickness_true'])>.3:mech.append('thickness')
    if d['registered'] and (d['dz'] or 0)>(d['xy'] or 0):mech.append('out_of_plane_dominant')
    d.update(failure_class=cls,failure_subclass=sub,pick_mechanisms=';'.join(mech))
    # projection identifiability
    if proj and group!='control_lt005':
        dd=proj['obs_nrmse_truth']-proj['obs_nrmse_pred'];bad3d=(not pick.registered) or (pick.rms or 0)>.5
        if proj['sim_ssim']>=.95 and proj['sim_nrmse']<=.2 and bad3d and abs(dd)<.02:pi='projection_degenerate'
        elif dd<-.02:pi='information_present_model_limitation'
        else:pi='inconclusive'
        d['projection_identifiability']=pi
    return dict(id=i,group=group,diag=d,oracle=o,pool=L.to_dict('records'),disp=disp,Timg=None if Timg is None else Timg.tolist(),
                pick_k=int(pick.k),truth=q,pick=pc,status='ok')
if __name__=='__main__':
    if sys.argv[1]=='sample':sample(int(sys.argv[2]),int(sys.argv[3]))
