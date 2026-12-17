from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'runtime/00_baseline'))
from forward_model_independent import render
from PIL import Image
import numpy as np
s=dict(L=[[3,0,0],[0,3,0],[0,0,17]],miller=[0,0,1],xyz=[[0,0,.5],[.5,.5,.44],[.5,.5,.56]],Z=[28,8,8])
v=render(s,sigma=.48,p=1.8,ratio=.5,lor=.5,match=True)
Image.fromarray(np.rint(245*v/v.max()).astype('uint8')).save(Path(__file__).with_name('synthetic.png'))
