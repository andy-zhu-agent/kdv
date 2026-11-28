"""Independent checks of physical Euler equations on a mapped spectral field."""
import numpy as np
from numpy.polynomial.legendre import Legendre

def gll_matrix(p):
    lp=Legendre.basis(p)
    z=np.r_[-1.,lp.deriv().roots(),1.]
    b=1/np.array([np.prod(z[j]-np.delete(z,j)) for j in range(p+1)])
    d=np.zeros((p+1,p+1))
    for i in range(p+1):
        for j in range(p+1):
            if i!=j:d[i,j]=b[j]/b[i]/(z[i]-z[j])
        d[i,i]=-d[i].sum()
    return z,d


def physical_check(k,eta,U,c):
    nx=len(eta);p=(len(U)-1)//3
    z,d=gll_matrix(p);dy=6*d
    ids=np.arange(p+1)[None,:]+p*np.arange(3)[:,None]
    y=-1+(np.arange(3)[:,None]+(z+1)/2)/3
    freq=np.fft.fftfreq(nx,d=1/nx)*k
    def dx(v):return np.fft.ifft(1j*freq*np.fft.fft(v,axis=-1),axis=-1).real
    def dz(v):return np.einsum('ij,ejx->eix',dy,v)
    ex=dx(eta);a=1+eta;b=(1+y[...,None])*ex
    uu=U[ids];uy=dz(uu);u=dx(uu)-b/a*uy;w=uy/a
    kin=(u[-1,-1]-c)*ex-w[-1,-1]
    bern=-c*u[-1,-1]+.5*(u[-1,-1]**2+w[-1,-1]**2)+eta
    # Div_x u + Div_z w in physical coordinates, not weak residual reuse.
    lap=dx(u)-b/a*dz(u)+dz(w)/a
    loc=np.unravel_index(np.argmax(abs(lap)),lap.shape)
    return dict(kinematic_inf=float(max(abs(kin))),bernoulli_Q0_inf=float(max(abs(bern))),
      bernoulli_osc_inf=float(max(abs(bern-bern.mean()))),bernoulli_constant=float(bern.mean()),
      bottom_inf=float(max(abs(w[0,0]))),physical_laplace_inf=float(np.max(abs(lap))),
      mean=float(np.mean(eta)),height=float(eta.max()-eta.min()),crest_trough_height=float(eta[0]-eta[nx//2]),
      even_error=float(max(abs(eta-eta[(-np.arange(nx))%nx]))),nx=nx,p=p,
      laplace_max_location=dict(element=int(loc[0]),vertical_node=int(loc[1]),horizontal_node=int(loc[2]),
        x=float(2*np.pi*loc[2]/nx/k),flat_y=float(y[loc[:2]]),physical_z=float(y[loc[:2]]*(1+eta[loc[2]])+eta[loc[2]])))


"""Interpolate a saved spectral field, then independently check physical Euler."""
import numpy as np
from scipy.signal import resample
from scipy.interpolate import BarycentricInterpolator

def oversampled_fields(eta,U,nx=2048,p=44):
    oldp=(len(U)-1)//3
    z,_=gll_matrix(oldp);zz,_=gll_matrix(p)
    P=BarycentricInterpolator(z,np.eye(oldp+1),axis=0)(zz)
    uh=resample(U,nx,axis=-1);out=np.zeros((3*p+1,nx))
    for e in range(3):out[e*p+np.arange(p+1)]=P@uh[e*oldp+np.arange(oldp+1)]
    return resample(eta,nx),out

def check(k,eta,U,c,nx=2048,p=44):
    e,u=oversampled_fields(eta,U,nx,p)
    return physical_check(k,e,u,c)
