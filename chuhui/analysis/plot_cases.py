"""Draw test failure cases: input image, top view and side view of prediction vs truth."""
import json,hashlib,sys
import numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0,'/home/chenchuhuihu/hackthon/bench');from official_score import target,pred
from pymatgen.core import Element
R='/home/chenchuhuihu/hackthon/'
T={s['hf_id']:s for s in map(json.loads,open(R+'data/test_structures_EVAL_ONLY.jsonl'))}
ids=sys.argv[2:];out=sys.argv[1]
els=sorted({e for i in ids for e in T[i]['elements']},key=lambda e:Element(e).Z)
col={e:plt.cm.tab10(k%10) for k,e in enumerate(els)}
fig,ax=plt.subplots(len(ids),4,figsize=(15,3.6*len(ids)))
for r,i in enumerate(ids):
 p=json.load(open(R+'bench/out/test_run/pred/'+hashlib.sha256(i.encode()).hexdigest()+'.json'))
 S={'ours':pred(p),'truth':target(T[i])}
 ax[r,0].imshow(np.array(Image.open(R+f'data/test_images/{i}.png')),cmap='gray');ax[r,0].axis('off');ax[r,0].set_title(i.split('-')[0]+'  (input image)',fontsize=10)
 for c,(name,st) in enumerate(S.items()):
  a=ax[r,1+c];M=st.lattice.matrix;F=st.frac_coords
  for u in range(-1,2):
   for v in range(-1,2):
    xyz=(F+[u,v,0])@M
    for e,(x,y,z) in zip(st.species,xyz):a.scatter(x,y,s=40+4*e.Z,color=col[e.symbol],edgecolor='k',lw=.4,zorder=z)
  for q in [[0,0],[1,0],[1,1],[0,1],[0,0]]:pass
  o=np.zeros(2);A,B=M[0,:2],M[1,:2];a.plot(*np.array([o,A,A+B,B,o]).T,'k-',lw=.8)
  a.set_aspect('equal');a.set_title(f'{name}: top view  ({len(st)} atoms/cell)',fontsize=10);a.set_xticks([]);a.set_yticks([])
 a=ax[r,3]
 for name,st,dx in [('ours',S['ours'],0),('truth',S['truth'],1)]:
  xyz=st.cart_coords;z=xyz[:,2]-xyz[:,2].mean()
  # side view: in-plane coordinate along a vs height
  x=(st.frac_coords[:,0]%1)
  for e,xx,zz in zip(st.species,x,z):a.scatter(dx*1.6+xx,zz,s=40+4*e.Z,color=col[e.symbol],edgecolor='k',lw=.4)
  a.text(dx*1.6+.5,a.get_ylim()[1] if False else 4.2,name,ha='center',fontsize=9)
 a.set_ylim(-4.5,4.8);a.set_xticks([]);a.set_ylabel('height z (Å)');a.set_title('side view (heights)',fontsize=10)
 rms=None
 from pymatgen.analysis.structure_matcher import StructureMatcher
 d=StructureMatcher(stol=.5,angle_tol=10,ltol=.3).get_rms_dist(S['ours'],S['truth'])
 ax[r,1].text(.02,.02,'official error: '+('NO MATCH' if d is None else f'{d[0]:.3f}'),transform=ax[r,1].transAxes,fontsize=9,color='r',bbox=dict(fc='w',ec='none'))
h=[plt.Line2D([],[],marker='o',ls='',color=col[e],markeredgecolor='k',label=e) for e in els]
fig.legend(handles=h,loc='upper center',ncol=len(els),fontsize=9);plt.tight_layout(rect=(0,0,1,.97));plt.savefig(out,dpi=110);print(out)
