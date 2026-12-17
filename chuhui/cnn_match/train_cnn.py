"""CNN image-match network (learning-based image feature).

Input per candidate: 3 x 48 x 48 periodic tiles in the candidate's own unit cell
  ch0 = real image folded into the cell (normalized), ch1 = candidate rendered with the organizers'
  simulator, folded and aligned the same way, ch2 = ch0 - ch1.
Target = the leaderboard's own metric: official StructureMatcher(stol=.5, angle_tol=10, ltol=.3)
  rms of the candidate vs truth; "no match" is treated as the worst value CAP.
  The official rms is not differentiable, so it is the label, and the network is trained with
  - a listwise loss (ListNet): per image, softmax(score) should match softmax(-rms/TAU), i.e.
    candidates with lower official error should get higher scores, and
  - a regression head predicting the (capped) official rms directly (MSE).
Cross-fitting: the 2840 non-holdout training images are split into 5 formula folds; each fold's
  CNN scores come from a model that never saw that formula. Holdout (10%) and test get the
  average of the 5 models. Holdout = sha256(formula) % 10 == 0, same as the LightGBM picker.
usage: train_cnn.py   (writes cnn_scores.parquet next to this file)"""
import os,sys,json,hashlib,time
from pathlib import Path
import numpy as np,pandas as pd,torch,torch.nn as nn,torch.nn.functional as Fn
import torch.multiprocessing as mp
torch.backends.cudnn.enabled=False  # cuDNN 9.19 clashes with a system cuBLAS here; plain CUDA convs are fast enough
HERE=Path(__file__).resolve().parent;O=Path('/home/chenchuhuihu/hackthon/bench/out');D=Path('/home/chenchuhuihu/hackthon/data')
CAP=.5;TAU=.05;EPOCHS=40;NF=5
SETS={'train2209':('tiles_train','pick_train'),'validation':('tiles_val','pick_val'),'internal':('tiles_int','pick_int'),'test':('tiles_test','pick_test')}
def h(s,salt=''):return int(hashlib.sha256((salt+s).encode()).hexdigest(),16)
def load():
 form={}
 for f in ['structures.jsonl','structures_internal_SEALED.jsonl','test_structures_EVAL_ONLY.jsonl']:
  for l in open(D/f):x=json.loads(l);form[x['hf_id']]=x.get('formula') or ''
 imgs=[]
 for name,(td,pq) in SETS.items():
  lab=pd.read_parquet(O/(pq+'.parquet'))[['id','candidate_id','rms']]
  for i,g in lab.groupby('id'):
   f=O/td/(hashlib.sha256(i.encode()).hexdigest()[:24]+'.npz')
   z=np.load(f);cid=list(z['candidate_id']);t=z['tiles'].astype(np.float32)
   r=g.set_index('candidate_id').rms.reindex(cid).to_numpy(float)
   y=np.where(np.isnan(r),CAP,np.minimum(r,CAP))
   imgs.append(dict(id=i,src=name,formula=form[i],cid=np.array(cid),x=t,y=y))
 return imgs
class Net(nn.Module):
 def __init__(s,w=48):
  super().__init__()
  def blk(a,b):return nn.Sequential(nn.Conv2d(a,b,3,padding=1,padding_mode='circular'),nn.BatchNorm2d(b),nn.GELU(),nn.Conv2d(b,b,3,padding=1,padding_mode='circular'),nn.BatchNorm2d(b),nn.GELU())
  s.f=nn.Sequential(blk(3,w),nn.MaxPool2d(2),blk(w,2*w),nn.MaxPool2d(2),blk(2*w,4*w))
  s.head=nn.Sequential(nn.Linear(8*w,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,2))
 def forward(s,x):
  x=torch.cat([x,x[:,:1]-x[:,1:2]],1);z=s.f(x)
  z=torch.cat([z.mean((2,3)),z.amax((2,3))],1);o=s.head(z)
  return o[:,0],torch.sigmoid(o[:,1])*CAP   # rank score, predicted official rms
def batches(imgs,bs,aug,rng):
 o=rng.permutation(len(imgs)) if aug else np.arange(len(imgs))
 for k in range(0,len(o),bs):
  sel=[imgs[j] for j in o[k:k+bs]];X=[];Y=[];G=[]
  for g,a in enumerate(sel):
   x=a['x']
   if aug:  # periodic shift and axis flips, same for real and simulated
    x=np.roll(x,(rng.integers(48),rng.integers(48)),axis=(2,3))
    if rng.random()<.5:x=x[:,:,::-1]
    if rng.random()<.5:x=x[:,:,:,::-1]
   X.append(x);Y.append(a['y']);G+= [g]*len(x)
  yield np.ascontiguousarray(np.concatenate(X)),np.concatenate(Y),np.array(G)
def loss_fn(s,p,y,g,dev):
 G=int(g.max())+1;l=0.
 # listwise: per image cross-entropy between softmax(-rms/TAU) and softmax(score)
 for k in range(G):
  m=g==k
  if m.sum()<2:continue
  t=Fn.softmax(-y[m]/TAU,0);l=l-(t*Fn.log_softmax(s[m],0)).sum()
 return l/G+10*Fn.mse_loss(p,y)
def predict(net,imgs,dev):
 net.eval();out=[]
 with torch.no_grad():
  for X,Y,G in batches(imgs,64,False,None):
   s,p=net(torch.from_numpy(X).to(dev));out.append(np.c_[s.cpu().numpy(),p.cpu().numpy()])
 return np.concatenate(out)
def train(tr,dev,seed=0):
 torch.manual_seed(seed);rng=np.random.default_rng(seed);net=Net().to(dev)
 opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-4);sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=EPOCHS*((len(tr)+31)//32))
 for ep in range(EPOCHS):
  net.train()
  for X,Y,G in batches(tr,32,True,rng):
   X=torch.from_numpy(X).to(dev);Y=torch.from_numpy(Y).float().to(dev);G=torch.from_numpy(G).to(dev)
   s,p=net(X);l=loss_fn(s,p,Y,G,dev);opt.zero_grad();l.backward();opt.step();sch.step()
 return net
def job(k,imgs,q):
 torch.backends.cudnn.enabled=False
 dev=f'cuda:{k%torch.cuda.device_count()}';fit=[a for a in imgs if a['part']=='fit']
 tr=[a for a in fit if a['fold']!=k];ap=[a for a in imgs if a['part']!='fit' or a['fold']==k]
 t=time.time();net=train(tr,dev,seed=k);pr=predict(net,ap,dev)
 rows=[];j=0
 for a in ap:
  for c in range(len(a['x'])):rows.append(dict(id=a['id'],candidate_id=int(a['cid'][c]),model=k,cnn_score=float(pr[j,0]),cnn_rms=float(pr[j,1])));j+=1
 q.put(rows);print('fold',k,'trained on',len(tr),'images in',round(time.time()-t),'s',flush=True)
if __name__=='__main__':
 imgs=load()
 for a in imgs:
  a['part']='test' if a['src']=='test' else ('holdout' if h(a['formula'])%10==0 else 'fit')
  a['fold']=h(a['formula'],'cnn')%NF
 print({p:sum(a['part']==p for a in imgs) for p in ['fit','holdout','test']},flush=True)
 mp.set_start_method('spawn');q=mp.Queue();ps=[mp.Process(target=job,args=(k,imgs,q)) for k in range(NF)]
 [p.start() for p in ps];rows=[r for _ in ps for r in q.get()];[p.join() for p in ps]
 d=pd.DataFrame(rows);part={a['id']:(a['part'],a['fold']) for a in imgs}
 # out-of-fold for fit images (the one model that did not train on them); mean of 5 models for holdout/test
 d['part']=d.id.map(lambda i:part[i][0]);d['fold']=d.id.map(lambda i:part[i][1])
 d=d[(d.part!='fit')|(d.model==d.fold)].groupby(['id','candidate_id'],as_index=False)[['cnn_score','cnn_rms']].mean()
 d.to_parquet(HERE/'cnn_scores.parquet');print('saved',len(d),'candidate scores')
