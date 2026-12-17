"""One network: picks the best of the top-10 candidates AND corrects its heights, with physics losses.

  per candidate:  image encoder (swappable) ─┐
                  55 picker features ─► MLP ─┼─► fuse ─► head over the 10 candidates ─► score, height scale s
  head: 'set' = transformer across the candidates (they attend to each other) | 'mlp' = each alone

Image encoders (--enc):
  cnn       plain CNN on [real, simulated, difference] tiles (circular padding)
  dihedral  same CNN averaged over the 8 flips/rotations of the tile (symmetry built in by group averaging;
            stand-in for escnn group CNNs, which are not installed here)
  fourier   Fourier/reciprocal space: log|FFT| of real and simulated tile + cos/sin of their phase difference
  gnn       column graph: peaks of real and simulated tile as nodes (position, values, which image peaks),
            attention message passing with periodic distance bias
  siamese   shared CNN embeds real and simulated tile separately; compares |u-v| and u*v (metric learning)
  none      no image branch (features only)

Loss (everything in Angstrom-level official terms):
  rank   listwise: softmax(score) vs softmax(-official_rms/TAU), rms at s=1 ("no match" = CAP)
  height official rms after scaling heights by the predicted s, differentiable by linear interpolation of
         the official rms measured at 9 scales; weighted by how good the candidate is
  phys   overlap  : atoms closer than 0.75 x sum of covalent radii (after scaling)
         bond     : each atom's nearest neighbour should sit near the sum of covalent radii
  (scaling z about the centre keeps the top view unchanged, so image consistency and mirror symmetry
   of the template are preserved by construction)
Split: train on the 90% 'fit' images, report on the 10% formula holdout (same as LightGBM).
usage: train.py ENC HEAD GPU [--final]   (--final: train on all 3155, write test predictions)"""
import sys,json,pickle,hashlib,time
from pathlib import Path
import numpy as np,pandas as pd,torch,torch.nn as nn,torch.nn.functional as Fn
torch.backends.cudnn.enabled=False
HERE=Path(__file__).resolve().parent;sys.path.insert(0,'/home/chenchuhuihu/hackthon/bench')
import picker_train as pt
SCALES=torch.tensor([.7,.8,.9,.95,1.,1.05,1.1,1.2,1.35]);I1=4;CAP=.5;TAU=.05;K=10;EPOCHS=int(__import__('os').environ.get('EPOCHS',60))
LAM_H,LAM_O,LAM_B=1.,1.,.05
ENC,HEAD,DEV=sys.argv[1],sys.argv[2],f'cuda:{sys.argv[3]}';FINAL='--final' in sys.argv
def h(s,salt=''):return int(hashlib.sha256((salt+s).encode()).hexdigest(),16)
# ---------------- data ----------------
def load():
 data=[];O='/home/chenchuhuihu/hackthon/bench/out/'
 tabs=pd.concat([pt.tr,pt.va,pt.prep(pd.read_parquet(O+'pick_int.parquet')),pt.prep(pd.read_parquet(O+'pick_test.parquet'))]).set_index(['id','candidate_id'])
 form={}
 for f in ['structures.jsonl','structures_internal_SEALED.jsonl']:
  for l in open('/home/chenchuhuihu/hackthon/data/'+f):x=json.loads(l);form[x['hf_id']]=x['formula']
 for s in ['train2209','validation','internal','test']:
  for a in pickle.load(open(HERE/f'data_{s}.pkl','rb')):
   a['part']='test' if s=='test' else ('holdout' if h(form[a['id']])%10==0 else 'fit')
   a['X']=tabs.loc[[(a['id'],c['candidate_id']) for c in a['cands']],pt.F].to_numpy(np.float32);data.append(a)
 return data
def tfm(x):return np.sign(x)*np.log1p(np.abs(x))
class Batch:
 def __init__(s,imgs,mu,sd,aug,rng):
  B=len(imgs);s.mask=torch.zeros(B,K,dtype=torch.bool);s.X=torch.zeros(B,K,len(pt.F));s.T=torch.zeros(B,K,2,48,48)
  s.R=torch.full((B,K,len(SCALES)),CAP);s.N=torch.zeros(B,K,40,6);s.NM=torch.zeros(B,K,40,dtype=torch.bool)
  P=[];sh=(rng.integers(48,size=B),rng.integers(48,size=B),rng.random(B)<.5,rng.random(B)<.5) if aug else None
  for b,a in enumerate(imgs):
   n=len(a['cands']);s.mask[b,:n]=True;s.X[b,:n]=torch.from_numpy(np.nan_to_num((tfm(a['X'])-mu)/sd))
   for k,c in enumerate(a['cands']):
    t=c['tile'].astype(np.float32);nd=c['nodes'].copy()
    if aug:
     t=np.roll(t,(sh[0][b],sh[1][b]),(1,2));nd[:,0]=(nd[:,0]+sh[0][b]/48)%1;nd[:,1]=(nd[:,1]+sh[1][b]/48)%1
     if sh[2][b]:t=t[:,::-1];nd[:,0]=(1-nd[:,0])%1
     if sh[3][b]:t=t[:,:,::-1];nd[:,1]=(1-nd[:,1])%1
    s.T[b,k]=torch.from_numpy(np.ascontiguousarray(t));s.R[b,k]=torch.from_numpy(np.nan_to_num(np.minimum(c['rms'],CAP),nan=CAP))
    m=min(40,len(nd));s.N[b,k,:m]=torch.from_numpy(nd[:m]);s.NM[b,k,:m]=True
    p=c['pairs']
    if len(p):P.append(np.c_[np.full(len(p),b*K+k),p])
  P=np.concatenate(P) if P else np.zeros((0,5));s.P=torch.from_numpy(P.astype(np.float32))
 def to(s,d):
  for k in ['mask','X','T','R','N','NM','P']:setattr(s,k,getattr(s,k).to(d))
  return s
# ---------------- encoders ----------------
def cnn_trunk(cin,w=32):
 def blk(a,b):return nn.Sequential(nn.Conv2d(a,b,3,padding=1,padding_mode='circular'),nn.BatchNorm2d(b),nn.GELU(),nn.Conv2d(b,b,3,padding=1,padding_mode='circular'),nn.BatchNorm2d(b),nn.GELU())
 return nn.Sequential(blk(cin,w),nn.MaxPool2d(2),blk(w,2*w),nn.MaxPool2d(2),blk(2*w,4*w))
def pool(z):return torch.cat([z.mean((2,3)),z.amax((2,3))],1)
class CNN(nn.Module):
 out=256
 def __init__(s):super().__init__();s.f=cnn_trunk(3)
 def forward(s,t,*_):return pool(s.f(torch.cat([t,t[:,:1]-t[:,1:]],1)))
class Dihedral(CNN):
 def forward(s,t,*_):
  outs=[]
  for tr in (False,True):
   x=t.transpose(2,3) if tr else t
   for f in [(),(2,),(3,),(2,3)]:
    y=x.flip(f) if f else x;outs.append(pool(s.f(torch.cat([y,y[:,:1]-y[:,1:]],1))))
  return torch.stack(outs).mean(0)
class Fourier(nn.Module):
 out=256
 def __init__(s,m=12):super().__init__();s.m=m;s.f=nn.Sequential(nn.Linear(4*m*m,512),nn.GELU(),nn.Dropout(.2),nn.Linear(512,256),nn.GELU())
 def forward(s,t,*_):
  F=torch.fft.fft2(t);m=s.m;idx=torch.cat([torch.arange(0,m//2),torch.arange(48-m//2,48)]).to(t.device);F=F[:,:,idx][:,:,:,idx]
  ph=torch.angle(F[:,0])-torch.angle(F[:,1])
  return s.f(torch.cat([torch.log1p(F.abs()).flatten(1),torch.cos(ph).flatten(1),torch.sin(ph).flatten(1)],1))
class BiasAttn(nn.Module):
 """pre-norm attention block with an additive (periodic-distance) bias, then MLP"""
 def __init__(s,d,H=4):super().__init__();s.H=H;s.n1=nn.LayerNorm(d);s.qkv=nn.Linear(d,3*d);s.o=nn.Linear(d,d);s.n2=nn.LayerNorm(d);s.ff=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Dropout(.1),nn.Linear(2*d,d))
 def forward(s,x,bias):
  B,L,d=x.shape;q,k,v=s.qkv(s.n1(x)).view(B,L,3,s.H,d//s.H).permute(2,0,3,1,4)
  a=Fn.scaled_dot_product_attention(q,k,v,attn_mask=bias[:,None].to(q.dtype))
  x=x+s.o(a.transpose(1,2).reshape(B,L,d));return x+s.ff(s.n2(x))
class GNN(nn.Module):
 out=128
 def __init__(s,d=128):
  super().__init__();s.inp=nn.Linear(8,d);s.L=nn.ModuleList([BiasAttn(d) for _ in range(3)]);s.beta=nn.Parameter(torch.tensor(8.))
 def forward(s,t,N,NM):
  pos=N[...,:2];x=torch.cat([torch.sin(2*np.pi*pos),torch.cos(2*np.pi*pos),N[...,2:]],-1);x=s.inp(x)
  dd=pos[:,:,None]-pos[:,None];dd=dd-dd.round();dist=dd.norm(dim=-1)              # periodic distance in the cell
  bias=-s.beta*dist;bias=bias.masked_fill(~NM[:,None,:],-1e4)
  for l in s.L:x=l(x,bias)
  m=NM[...,None].float();return torch.cat([(x*m).sum(1)/m.sum(1).clamp(min=1)],1)
class Siamese(nn.Module):
 out=512
 def __init__(s):super().__init__();s.f=cnn_trunk(1)
 def forward(s,t,*_):
  u=pool(s.f(t[:,:1]));v=pool(s.f(t[:,1:]));return torch.cat([(u-v).abs(),u*v],1)
class NoImg(nn.Module):
 out=0
 def forward(s,t,*_):return t.new_zeros(len(t),0)
ENCS=dict(cnn=CNN,dihedral=Dihedral,fourier=Fourier,gnn=GNN,siamese=Siamese,none=NoImg)
class Net(nn.Module):
 def __init__(s):
  super().__init__();s.enc=ENCS[ENC]();d=128
  s.tab=nn.Sequential(nn.Linear(len(pt.F),256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,d))
  s.fuse=nn.Sequential(nn.Linear(d+s.enc.out,d),nn.GELU(),nn.Dropout(.2),nn.Linear(d,d))
  s.set=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,4,2*d,.1,batch_first=True,norm_first=True),2) if HEAD=='set' else None
  s.out=nn.Linear(d,2)
 def forward(s,b):
  B=b.X.shape[0];m=b.mask.flatten()
  t=b.T.flatten(0,1)[m];N=b.N.flatten(0,1)[m];NM=b.NM.flatten(0,1)[m]
  e=s.enc(t,N,NM);z=s.fuse(torch.cat([s.tab(b.X.flatten(0,1)[m]),e],1))
  Z=z.new_zeros(B*K,z.shape[1]);Z[m]=z;Z=Z.view(B,K,-1)
  if s.set is not None:Z=s.set(Z,src_key_padding_mask=~b.mask)
  o=s.out(Z);score=o[...,0].masked_fill(~b.mask,-1e4);sc=1+.3*torch.tanh(o[...,1])
  return score,sc
# ---------------- losses ----------------
def interp(R,s):
 g=SCALES.to(s.device);s=s.clamp(g[0],g[-1]);j=torch.searchsorted(g,s.detach().contiguous()).clamp(1,len(g)-1)
 x0,x1=g[j-1],g[j];y0=R.gather(-1,(j-1)[...,None])[...,0];y1=R.gather(-1,j[...,None])[...,0]
 return y0+(y1-y0)*(s-x0)/(x1-x0)
def losses(b,score,sc):
 r1=b.R[...,I1];w=Fn.softmax((-r1/TAU).masked_fill(~b.mask,-1e4),1)
 rank=-(w*Fn.log_softmax(score,1)).sum(1).mean()
 height=(w*interp(b.R,sc)).sum(1).mean()
 P=b.P;ov=bd=torch.tensor(0.,device=P.device)
 if len(P):
  s=sc.flatten()[P[:,0].long()];d=torch.sqrt(P[:,2]+(s*P[:,3])**2+1e-6);R=P[:,4];ratio=d/R
  ov=Fn.relu(.75-ratio).pow(2).mean()
  key=(P[:,0].long()*64+P[:,1].long());mn=torch.full((int(key.max())+1,),9.,device=P.device).scatter_reduce(0,key,ratio,'amin')
  mn=mn[mn<9];bd=(mn-1).pow(2).mean()
 return rank+LAM_H*height+LAM_O*ov+LAM_B*bd,dict(rank=rank.item(),height=height.item(),overlap=ov.item(),bond=bd.item())
# ---------------- train / eval ----------------
def run(train,evals):
 X=np.concatenate([tfm(a['X']) for a in train]);mu=np.nanmean(X,0);sd=np.nanstd(X,0);sd=np.where(sd<1e-3,1.,sd)  # constant-in-training features: no blow-up
 torch.manual_seed(0);rng=np.random.default_rng(0);net=Net().to(DEV);bs=32
 opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-3);steps=EPOCHS*((len(train)+bs-1)//bs)
 sch=torch.optim.lr_scheduler.OneCycleLR(opt,1e-3,total_steps=steps)
 for ep in range(EPOCHS):
  net.train();o=rng.permutation(len(train));t0=time.time();agg=[]
  for k in range(0,len(o),bs):
   b=Batch([train[j] for j in o[k:k+bs]],mu,sd,True,rng).to(DEV);score,sc=net(b);l,parts=losses(b,score,sc)
   opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sch.step();agg.append(parts)
  if (ep+1)%10==0 or ep==0:
   msg=' '.join(f'{k}={np.mean([a[k] for a in agg]):.4f}' for k in agg[0])
   ev={n:quick(net,d,mu,sd) for n,d in evals.items()};print(f'ep{ep+1:3d} {time.time()-t0:4.0f}s train[{msg}]',' '.join(f'{n}:{v}' for n,v in ev.items()),flush=True)
 return net,mu,sd
def infer(net,data,mu,sd):
 net.eval();out=[]
 with torch.no_grad():
  for k in range(0,len(data),64):
   ch=data[k:k+64];b=Batch(ch,mu,sd,False,None).to(DEV);score,sc=net(b)
   for i,a in enumerate(ch):
    j=int(score[i].argmax());out.append((a,j,float(sc[i,j])))
 return out
def quick(net,data,mu,sd):
 """official rms of the picked candidate: unrefined (s=1, measured) and refined (interpolated)"""
 r1=[];rs=[]
 for a,j,s in infer(net,data,mu,sd):
  R=a['cands'][j]['rms'];r1.append(R[I1]);rs.append(float(interp(torch.from_numpy(np.nan_to_num(R,nan=9.)),torch.tensor(s))))
 r1=np.array(r1);rs=np.array(rs);ok=~np.isnan(r1);ok2=rs<9
 return f'pick[{ok.sum()} {np.nanmean(r1):.4f}] +height[{ok2.sum()} {rs[ok2].mean():.4f}]'
def save(net,mu,sd,tag):
 """complete checkpoint: weights + feature normalization + feature list + settings"""
 torch.save(dict(state=net.state_dict(),mu=mu,sd=sd,features=list(pt.F),enc=ENC,head=HEAD,epochs=EPOCHS,trained_on=tag),HERE/f'ckpt_{tag}_{ENC}_{HEAD}.pt')
if __name__=='__main__':
 data=load();fit=[a for a in data if a['part']=='fit'];ho=[a for a in data if a['part']=='holdout'];te=[a for a in data if a['part']=='test']
 print(ENC,HEAD,'fit',len(fit),'holdout',len(ho),'final' if FINAL else '',flush=True)
 if not FINAL:
  net,mu,sd=run(fit,{'holdout':ho})
  res=[dict(id=a['id'],cand=j,s=s,struct=a['cands'][j]['struct']) for a,j,s in infer(net,ho,mu,sd)]
  pickle.dump(res,open(HERE/f'pred_holdout_{ENC}_{HEAD}.pkl','wb'));save(net,mu,sd,'holdout')
 else:
  net,mu,sd=run(fit+ho,{})
  res=[dict(id=a['id'],cand=j,s=s,struct=a['cands'][j]['struct']) for a,j,s in infer(net,te,mu,sd)]
  pickle.dump(res,open(HERE/f'pred_test_{ENC}_{HEAD}.pkl','wb'));save(net,mu,sd,'final')
 print('done',flush=True)
