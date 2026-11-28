"""Accepted direct TFE recurrence, with memory-efficient contractions.
The mapped long-wave amplitude parameter is a disclosed reconstruction choice.
"""
import numpy as np
from scipy.special import binom
from numerics import TFE, lu_solve

class TravelingWaveTFE(TFE):
    def __init__(self,*args,amplitude_scale=1.,amplitude_gauge="half_height",**kwargs):
        super().__init__(*args,**kwargs)
        self.amplitude_scale=amplitude_scale
        self.amplitude_gauge=amplitude_gauge
        self.eta[1]*=amplitude_scale
        self.U[1]*=amplitude_scale
    def linear_solve(self,m,rhs):
        return lu_solve(self.lu[m],rhs)
    def build(self,verbose=False):
        if self.amplitude_gauge not in ['half_height','euler_half_height']:raise ValueError('Unknown amplitude gauge')
        O,nx=self.order,self.nx;eta,U,c=self.eta,self.U,self.c
        A=np.zeros((O+1,nx));A[0]=1
        Ex=np.zeros_like(A);DG=np.zeros_like(A);DG[0]=1;EG=np.zeros_like(A)
        X=np.zeros((O+1,self.elements,self.p+1,nx));Y=np.zeros_like(X)
        u=np.zeros((O+1,nx));w=np.zeros_like(u)
        sx=(1+self.y/self.h)[...,None]
        def update(n):
            A[n]=eta[n]/self.h;Ex[n]=self.dx(eta[n])
            DG[n]=-np.einsum('jx,jx->x',A[1:n+1],DG[n-1::-1])
            EG[n]=np.einsum('jx,jx->x',Ex[1:n],Ex[n-1:0:-1])-np.einsum('jx,jx->x',A[1:n+1],EG[n-1::-1])
            X[n]=self.dx(U[n,self.ids]);Y[n]=np.einsum('eij,ejx->eix',self.D,U[n,self.ids])
            w[n]=Y[n,-1,-1]-np.einsum('jx,jx->x',A[1:n],w[n-1:0:-1])
            u[n]=X[n,-1,-1]-np.einsum('jx,jx->x',Ex[1:n],w[n-1:0:-1])
        start_order=2
        restart=getattr(self,'restart_file',None)
        if restart is not None:
            with np.load(restart) as saved:
                for key,value in [('nx',nx),('p',self.p),('k',self.k),('amplitude_scale',self.amplitude_scale)]:
                    if float(saved[key])!=value:raise ValueError('Restart setting mismatch: '+key)
                n0=int(saved['order'])
                if n0>=O:raise ValueError('Restart order must be smaller than requested maximum.')
                eta[:n0+1]=saved['eta'];U[:n0+1]=saved['U'];c[:n0+1]=saved['c'];self.Q[:n0+1]=saved['Q']
            for j in range(1,n0+1):update(j)
            start_order=n0+1
            if verbose:print('RESTARTED_AT',n0,flush=True)
        else:update(1)
        for n in range(start_order,O+1):
            f1=np.einsum('jx,jeix->eix',A[1:n],X[n-1:0:-1])-sx*np.einsum('jx,jeix->eix',Ex[1:n],Y[n-1:0:-1])
            f2=-sx*np.einsum('jx,jeix->eix',Ex[1:n],X[n-1:0:-1])+np.einsum('jx,jeix->eix',DG[1:n],Y[n-1:0:-1])+sx*sx*np.einsum('jx,jeix->eix',EG[1:n],Y[n-1:0:-1])
            bulk=np.zeros((self.ng,nx));dxf1=self.dx(f1)
            for e in range(self.elements):
                local=self.W[e,:,None]*dxf1[e]-self.D[e].T@(self.W[e,:,None]*f2[e])
                bulk[self.ids[e]]+=local
            bulk[-1]-=np.einsum('j,jx->x',c[1:n-1],Ex[n-1:1:-1])
            uk=-np.einsum('jx,jx->x',Ex[1:n],w[n-1:0:-1])
            rd=-c[0]*uk-np.einsum('j,jx->x',c[1:n-1],u[n-1:1:-1])
            rd+=.5*(np.einsum('jx,jx->x',u[1:n],u[n-1:0:-1])+np.einsum('jx,jx->x',w[1:n],w[n-1:0:-1]))
            R=self.coscoeff(rd);F=self.sincoeff(bulk);self.Q[n]=float(np.mean(rd))
            if self.gauge=='zero_bernoulli':eta[n]=-self.Q[n];self.Q[n]=0.
            ec=np.zeros(nx//2+1);uc=np.zeros((self.ng,nx//2+1))
            for m in range(1,min(n,nx//2-1)+1):
                if (m-n)%2:continue
                q=m*self.k;P=self.linear_solve(m,F[:,m])
                if m==1:
                    c[n-1]=self.c0*.5*(R[1]-self.c0*q*P[-1])/self.amplitude_scale
                    un=P+c[n-1]*self.k*self.amplitude_scale*self.corner[m]
                else:
                    den=1-self.c0**2*q*q*self.corner[m][-1]
                    ec[m]=(-R[m]+self.c0*q*P[-1])/den
                    un=P+self.c0*q*ec[m]*self.corner[m]
                uc[:,m]=un
            # Exact Fourier endpoint formula for the prescribed height at order n.
            alpha=-float(np.sum(ec[1::2]))
            if self.amplitude_gauge=="euler_half_height" and n%2:
                j=(n-1)//2
                alpha+=self.amplitude_scale*binom(2*j,j)/4.**j
            ec[1]+=alpha
            uc[:,1]+=self.c0*self.k*alpha*self.corner[1]
            eta[n]+=np.fft.irfft(ec*(nx/2),n=nx)
            U[n]=np.fft.irfft(uc*(-1j*nx/2),n=nx,axis=-1)
            update(n)
            if verbose and n%16==0:print('LOWMEM_TFE',self.k,n,'eta_norm',np.max(abs(eta[n])),'c',c[n-1],flush=True)
            callback=getattr(self,'checkpoint_callback',None)
            if callback is not None and callback(self,n):
                self.order=n
                break
        return self
