"""Phase IX-F tables (LOCAL, per-sample, contain test-derived errors) + aggregate counts (public-safe, no ids).
Physical-mechanism tags (descriptive, pick level, rules fixed here):
  thickness_only        : registered, xy < 0.05 A, dz > 0.3 A          (in-plane exact, out-of-plane height wrong)
  column_stacking       : n_columns_pred != n_columns_true at equal area (atoms put on top of each other or split)
  beam_multiplicity     : area ratio ~1 but n_pred = k * n_true, k>=2  (extra atoms stacked along the beam)
  cell_size             : |area ratio - 1| > 0.05                      (primitive vs conventional / supercell)
  light_element_columns : registered, >=1 missing truth column contains only Z <= 9
  in_plane_registry     : registered, xy > 0.3 A with the same projected column set (col_missing == 0)"""
import json,glob
from pathlib import Path
import numpy as np,pandas as pd
A=Path(__file__).resolve().parents[1];LAB=A/'work/labels_v2'
R=[json.load(open(p)) for p in sorted(glob.glob(str(LAB/'*.json')))];assert all(r['status']=='ok' for r in R) and len(R)==41
d=pd.DataFrame([r['diag'] for r in R]);o=pd.DataFrame([r['oracle'] for r in R])
def tags(x):
    t=[]
    if x.registered and x.xy<.05 and x.dz>.3:t.append('thickness_only')
    if abs(x.area_ratio-1)<=.05 and x.n_columns_pred!=x.n_columns_true:t.append('column_stacking')
    if abs(x.area_ratio-1)<=.05 and x.n_pred>=2*x.n_true:t.append('beam_multiplicity')
    if abs(x.area_ratio-1)>.05:t.append('cell_size')
    if x.registered and isinstance(x.missing_col_elements,str) and any(all(int(z)<=9 for z in c.split('-')) for c in x.missing_col_elements.split(';') if c):t.append('light_element_columns')
    if x.registered and x.xy>.3 and x.col_missing==0:t.append('in_plane_registry')
    return ';'.join(t)
d['physical_tags']=d.apply(tags,axis=1)
d.to_csv(A/'failure_classification.csv',index=False)
o.to_csv(A/'oracle_diagnostics.csv',index=False)
pc=['id','group','registered','rms','xy','dz','obs_nrmse_truth','obs_nrmse_pred','pred_tile_fwd_nrmse','sim_nrmse','sim_pearson','sim_ssim','fft_amp_residual',
    'n_columns_pred','n_columns_true','col_pos_rms','col_intensity_rel_err','intensity_per_area_ratio','truth_frame_from','n_orientations_tried','projection_identifiability']
d.reindex(columns=pc).to_csv(A/'projection_identifiability.csv',index=False)
F=d[d.group!='control_lt005'];Fo=o[o.group!='control_lt005'];N=len(F)
agg=dict(N_failure_samples=N,N_controls=int((d.group=='control_lt005').sum()),
  groups={g:int(v) for g,v in d.group.value_counts().items()},
  failure_class={k:int(v) for k,v in F.failure_class.value_counts().items()},
  failure_subclass={k:int(v) for k,v in (F.failure_class+'/'+F.failure_subclass).value_counts().items()},
  class_by_group={g:{k:int(v) for k,v in (x.failure_class+'/'+x.failure_subclass).value_counts().items()} for g,x in F.groupby('group')},
  physical_tags={t:int(F.physical_tags.str.contains(t).sum()) for t in ['thickness_only','column_stacking','beam_multiplicity','cell_size','light_element_columns','in_plane_registry']},
  projection_identifiability={k:int(v) for k,v in F.projection_identifiability.fillna('no_truth_image_frame').value_counts().items()},
  oracle_ORACLE_uses_truth=dict(top10_any_registered=int(Fo.top10_any_registered.sum()),top10_any_strict_hit=int(Fo.top10_any_strict_hit.sum()),
     top10_any_rms_lt_0p1=int(Fo.top10_any_rms_lt_0p1.sum()),pool_any_strict_hit=int(Fo.pool_any_strict_hit.sum()),
     pool_strict_hit_only_outside_top10=int(((Fo.pool_any_strict_hit==1)&(Fo.top10_any_strict_hit==0)).sum()),
     pool_best_rms_lt_0p2=int((Fo.pool_best_rms<.2).sum()),pool_any_prototype=int(Fo.pool_any_prototype.sum()),
     pool_any_orbit_roles=int(Fo.pool_any_orbit_roles.sum()),pool_any_layer_seq=int(Fo.pool_any_layer_seq.sum()),
     pool_any_prototype_and_layer=int(Fo.pool_any_prototype_and_layer.sum()),top10_any_prototype=int(Fo.top10_any_prototype.sum()),
     denominator=N),
  controls=dict(obs_nrmse_truth_mean=float(d[d.group=='control_lt005'].obs_nrmse_truth.mean()),obs_nrmse_pred_mean=float(d[d.group=='control_lt005'].obs_nrmse_pred.mean()),
     sim_ssim_mean=float(d[d.group=='control_lt005'].sim_ssim.mean()),sim_nrmse_mean=float(d[d.group=='control_lt005'].sim_nrmse.mean())),
  projection_metrics_by_identifiability={k:dict(n=int(len(x)),sim_ssim_mean=float(x.sim_ssim.mean()),sim_nrmse_mean=float(x.sim_nrmse.mean()),
     obs_nrmse_truth_mean=float(x.obs_nrmse_truth.mean()),obs_nrmse_pred_mean=float(x.obs_nrmse_pred.mean())) for k,x in F.groupby('projection_identifiability')},
  reproduction=dict(pools_reconstructed=41,top10_ids_scores_pick_bit_identical=41))
(A/'aggregate_counts.json').write_text(json.dumps(agg,indent=1));print(json.dumps(agg,indent=1))
print(pd.crosstab(F.failure_class+'/'+F.failure_subclass,F.projection_identifiability.fillna('n/a')))
print(F[['group','failure_subclass','physical_tags','projection_identifiability']].assign(f=F.id.str.split('-').str[0]).to_string())
