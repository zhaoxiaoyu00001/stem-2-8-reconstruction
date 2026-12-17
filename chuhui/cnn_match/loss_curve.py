"""Convergence check: train one CNN (same setup as train_cnn.py, fold 0 left out) and print per epoch:
train loss, holdout loss, and the official error of the CNN's own pick on the 315 holdout images.
Runs on a free GPU (default cuda:5)."""
import sys,time,numpy as np,torch
import train_cnn as T
torch.backends.cudnn.enabled=False
dev=sys.argv[1] if len(sys.argv)>1 else 'cuda:5'
imgs=T.load()
for a in imgs:
 a['part']='test' if a['src']=='test' else ('holdout' if T.h(a['formula'])%10==0 else 'fit');a['fold']=T.h(a['formula'],'cnn')%T.NF
tr=[a for a in imgs if a['part']=='fit' and a['fold']!=0];ho=[a for a in imgs if a['part']=='holdout']
def evaluate(net,data):
 net.eval();L=[];pick=[]
 with torch.no_grad():
  for X,Y,G in T.batches(data,64,False,None):
   X=torch.from_numpy(X).to(dev);Yt=torch.from_numpy(Y).float().to(dev);Gt=torch.from_numpy(G).to(dev)
   s,p=net(X);L.append(T.loss_fn(s,p,Yt,Gt,dev).item())
   s=s.cpu().numpy()
   for g in np.unique(G):m=G==g;pick.append(Y[m][s[m].argmax()])
 pick=np.array(pick);ok=pick<T.CAP
 return np.mean(L),ok.sum(),pick[ok].mean()
torch.manual_seed(0);rng=np.random.default_rng(0);net=T.Net().to(dev)
opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-4);sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=T.EPOCHS*((len(tr)+31)//32))
base=np.array([a['y'][0] for a in ho]);ok=base<T.CAP
print(f'train images {len(tr)}, holdout {len(ho)}; holdout old pick (B3 rank 1): matched {ok.sum()}, error {base[ok].mean():.4f}',flush=True)
print('epoch  train_loss  holdout_loss  holdout_CNN_pick_matched  holdout_CNN_pick_error',flush=True)
for ep in range(T.EPOCHS):
 net.train();tl=[];t=time.time()
 for X,Y,G in T.batches(tr,32,True,rng):
  X=torch.from_numpy(X).to(dev);Y=torch.from_numpy(Y).float().to(dev);G=torch.from_numpy(G).to(dev)
  s,p=net(X);l=T.loss_fn(s,p,Y,G,dev);opt.zero_grad();l.backward();opt.step();sch.step();tl.append(l.item())
 hl,m,e=evaluate(net,ho)
 print(f'{ep+1:5d}  {np.mean(tl):10.4f}  {hl:12.4f}  {m:24d}  {e:22.4f}   ({time.time()-t:.0f}s)',flush=True)
