import json, sys
from pathlib import Path
import numpy as np
from ladder_quadrature import Coordinates
for side in ('lower','upper'):
 for name in ('train','check'):
  folder=Path(name)/'packed'; p=Path('cone-3-'+side)/'result.json';r=json.loads(p.read_text()); m=json.loads((folder/'manifest.json').read_text());c=Coordinates(3,r['side'],m);cf=np.zeros(len(m['indices']));cf[c.where]=[float(r['coefficients'][i]) for i in c.ids]
  get=lambda n:np.load(folder/(n+'.npy'),mmap_mode='r')
  vs=get('vs');a0=get('a')@cf; B=get('b');b=B@cf;h=get('high');logs=get('logs');a=np.zeros_like(b);a[:,:a0.shape[1]]=a0
  assert np.min(b[h])>0
  z=np.hypot(a,b); P=np.where(b>0,np.divide(a*a,z+b,where=z+b>0,out=np.zeros_like(a)),z-b)
  P[h]=0
  print(side,name,[(2*i,round(float(x),7)) for i,x in enumerate(P.sum(axis=0)) if x>1e-8])
  for n in range(4,16):
   sel=np.argsort(P[:,n])[-4:]
   print(2*n,[(round(vs[k],4),round(P[k,n],4),round(float(np.max(abs(B[k,n,c.where]))),1)) for k in sel if P[k,n]>1e-4])
