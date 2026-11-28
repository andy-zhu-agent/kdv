"""Core equations for the JCAM reproduction; reconstructed code, not author code."""
import numpy as np
from numpy.polynomial.legendre import Legendre
from scipy.linalg import lu_factor, lu_solve
from scipy.optimize import root, brentq
from scipy.special import ellipk, ellipe, ellipj

class CosineWave:
    """Midpoint cosine collocation of the zero-integration-constant equations.

    The unknown raw wave is solved BEFORE the Galilean shift. Heights at extrema
    use the cosine polynomial at 0 and pi, rather than nearest midpoint samples.
    """
    def __init__(self,k,model,N=128):
        self.k,self.model,self.N=k,model,N
        self.theta=np.pi*(np.arange(N)+.5)/N
        self.V=np.cos(self.theta[:,None]*np.arange(N))
        self.T=self.V.T*(2/N);self.T[0]*=.5
        q=k*np.arange(N)
        if model=='kdv': mult=1-q*q/6
        else:
            mult=np.ones(N);mult[1:]=np.sqrt(np.tanh(q[1:])/q[1:])
        self.mult=mult
        self.L=(self.V*mult)@self.T
        self.hrow=(1-(-1.)**np.arange(N))@self.T
    def solve(self,H,guess=None):
        if guess is None:
            guess=np.r_[H/2*np.cos(self.theta),self.mult[1]]
        def fun(z):
            u,c=z[:-1],z[-1]
            return np.r_[self.L@u+.75*u*u-c*u,self.hrow@u-H]
        def jac(z):
            u,c=z[:-1],z[-1]
            return np.block([[self.L+np.diag(1.5*u-c),-u[:,None]],[self.hrow[None,:],np.zeros((1,1))]])
        sol=root(fun,guess,jac=jac,tol=2e-11)
        z=sol.x;co=self.T@z[:-1];mu=co[0]
        zero=co.copy();zero[0]=0
        err=np.max(np.abs(fun(z)))
        return dict(z=z,coeff=zero,raw_coeff=co,c=z[-1]-1.5*mu,raw_c=z[-1],raw_mean=mu,
                    residual=err,success=bool(err<2e-10),nfev=sol.nfev,H=H,N=self.N)
    def oversampled_residual(self,r,factor=4):
        t=np.pi*(np.arange(factor*self.N)+.5)/(factor*self.N)
        C=np.cos(t[:,None]*np.arange(self.N))
        v=C@r['raw_coeff'];Lv=C@(self.mult*r['raw_coeff'])
        return float(np.max(np.abs(Lv+.75*v*v-r['raw_c']*v)))


def cnoidal(k,H):
    """Independent cn² closed form for zero-mean KdV, not used to solve collocation."""
    lam=2*np.pi/k
    m=brentq(lambda m:(16/(3*lam**2))*m*ellipk(m)**2-H,1e-12,1-1e-14,xtol=1e-14)
    K,E=ellipk(m),ellipe(m)
    q=2*K/lam
    mean_cn2=(E/K+m-1)/m
    trough=-H*mean_cn2
    c=1+1.5*trough+(2/3)*q*q*(2*m-1)
    return dict(c=float(c),m=float(m),trough=float(trough),q=float(q))


def gll(p):
    P=Legendre.basis(p)
    x=np.r_[-1,P.deriv().roots(),1]
    w=2/(p*(p+1)*P(x)**2)
    bary=np.ones(p+1)
    for j in range(p+1):bary[j]=1/np.prod(x[j]-np.delete(x,j))
    D=np.empty((p+1,p+1))
    for i in range(p+1):
        for j in range(p+1):
            D[i,j]=bary[j]/bary[i]/(x[i]-x[j]) if i!=j else 0
        D[i,i]=-D[i].sum()
    return x,w,D


class TFE:
    """Fourier / GLL spectral-element transformed-field base operators."""
    def __init__(self,k,order=24,nx=128,p=18,elements=3,h=1.0,physical_depth=1.0,gauge='zero_mean'):
        self.k,self.order,self.nx,self.p,self.elements,self.h=k,order,nx,p,elements,h
        self.physical_depth=physical_depth
        self.gauge=gauge
        self.theta=2*np.pi*np.arange(nx)/nx
        self.freq=np.fft.rfftfreq(nx,1/nx)*k
        ref,w,D=gll(p)
        edges=np.linspace(-h,0,elements+1)
        self.ids=np.arange(elements)[:,None]*p+np.arange(p+1)[None,:]
        self.ng=elements*p+1
        self.y=np.empty((elements,p+1));self.W=np.empty_like(self.y);self.D=np.empty((elements,p+1,p+1))
        M=np.zeros(self.ng);K=np.zeros((self.ng,self.ng))
        for e in range(elements):
            le=edges[e+1]-edges[e]
            self.y[e]=(edges[e+1]+edges[e])/2+le/2*ref
            self.W[e]=w*le/2;self.D[e]=D*2/le
            ids=self.ids[e];M[ids]+=self.W[e]
            K[np.ix_(ids,ids)]+=self.D[e].T@(self.W[e,:,None]*self.D[e])
        self.M,self.K=M,K
        self.lu={};self.corner={}
        for m in range(1,min(order,nx//2-1)+1):
            q=m*k;L=K+np.diag(q*q*M)
            gamma=q if np.isinf(physical_depth) else q*np.tanh(q*(physical_depth-h))
            L[0,0]+=gamma
            self.lu[m]=lu_factor(L)
            e=np.zeros(self.ng);e[-1]=1
            self.corner[m]=lu_solve(self.lu[m],e)
        self.c0=np.sqrt((1 if np.isinf(physical_depth) else np.tanh(k*physical_depth))/k)
        self.eta=np.zeros((order+1,nx));self.U=np.zeros((order+1,self.ng,nx));self.c=np.zeros(order+1);self.Q=np.zeros(order+1)
        self.c[0]=self.c0;self.eta[1]=np.cos(self.theta)
        self.U[1]=self.c0*k*self.corner[1][:,None]*np.sin(self.theta)[None,:]

    def dx(self,v):
        return np.fft.irfft(1j*self.freq*np.fft.rfft(v,axis=-1),n=self.nx,axis=-1)

    def coscoeff(self,v):return np.fft.rfft(v,axis=-1).real*2/self.nx

    def sincoeff(self,v):return -np.fft.rfft(v,axis=-1).imag*2/self.nx

    def evaluate(self,eps,order=None):
        n=self.order if order is None else order
        powers=eps**np.arange(n+1)
        eta=np.einsum('i,ix->x',powers,self.eta[:n+1])
        U=np.einsum('i,izx->zx',powers,self.U[:n+1])
        # c[n] requires the solvability equation at order n+1.
        c=float(np.dot(powers[:n],self.c[:n]))
        return dict(eta=eta,U=U,c=c,eps=eps,order=n,H=float(eta[0]-eta[self.nx//2]))

    def residuals(self,r):
        eta,U,c=r['eta'],r['U'],r['c']
        ex=self.dx(eta);A=1+eta/self.h
        Ux=self.dx(U[self.ids]);Uy=np.einsum('eij,ejx->eix',self.D,U[self.ids])
        B=(1+self.y/self.h)[...,None]*ex
        u=Ux-B/A*Uy;w=Uy/A
        kin=-c*ex+u[-1,-1]*ex-w[-1,-1]
        ber=-c*u[-1,-1]+.5*(u[-1,-1]**2+w[-1,-1]**2)+eta
        F1=A*Ux-B*Uy;F2=-B*Ux+(1+B*B)/A*Uy
        weak=np.zeros_like(U)
        for e in range(self.elements):
            weak[self.ids[e]]+=-self.W[e,:,None]*self.dx(F1[e])+self.D[e].T@(self.W[e,:,None]*F2[e])
        weak[-1]+=c*ex
        if np.isfinite(self.physical_depth):
            gamma=self.freq*np.tanh(self.freq*(self.physical_depth-self.h))
        else:gamma=self.freq
        weak[0]+=np.fft.irfft(gamma*np.fft.rfft(U[0]),n=self.nx)
        bottom=Uy[0,0]/A-np.fft.irfft(gamma*np.fft.rfft(U[0]),n=self.nx)
        return dict(kinematic_inf=float(np.max(abs(kin))),bernoulli_osc_inf=float(np.max(abs(ber-ber.mean()))),
                    bottom_inf=float(np.max(abs(bottom))),weak_laplace_mass_scaled_inf=float(np.max(abs(weak/self.M[:,None]))),
                    mean=float(eta.mean()),height=r['H'],bernoulli_constant=float(ber.mean()))

