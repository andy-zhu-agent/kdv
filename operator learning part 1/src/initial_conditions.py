"""Production initial states; the actual historical tolerance is 2e-11."""
import json
from pathlib import Path
import numpy as np
from models import solitary_wave
from solver import grid,initial_pair
SPECS={
 'kdv':dict(L=60.,speeds=[2.56,.81],centers=[-15.,5.],frame=1.5,dt=.00125),
 'bo':dict(L=40.,speeds=[1.2,.4],centers=[-10.,10/3],frame=.8,dt=.0025),
 'ilw':dict(L=40.,speeds=[1.2,.4],centers=[-10.,10/3],frame=.8,dt=.0025),
 'whitham':dict(L=30.,speeds=[.16,.04],centers=[-7.5,2.5],frame=.1,dt=.005),
}
def generate_initial(root):
 out=Path(root)/'data'/'initial';out.mkdir(parents=True,exist_ok=True)
 for model,s in SPECS.items():
  N=4096;L=s['L'];x,k=grid(N,L);meta=[];ps=[]
  if model=='kdv':
   u=initial_pair(x,L)
   for c in s['speeds']:
    _,p,m=solitary_wave(model,c,N,L,tol=2e-11);ps.append(p);meta.append(m)
  else:
   u=np.zeros(N)
   for c,center in zip(s['speeds'],s['centers']):
    _,p,m=solitary_wave(model,c,N,L,tol=2e-11);ps.append(p);meta.append(m)
    u+=np.fft.irfft(np.fft.rfft(p)*np.exp(-1j*k*center),n=N)
  np.savez_compressed(out/f'{model}.npz',x=x,k=k,u=u,profiles=np.array(ps),config=json.dumps(s),metadata=json.dumps(meta))
