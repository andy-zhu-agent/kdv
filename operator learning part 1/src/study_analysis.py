"""Paper field alignment (one common translation)."""
import numpy as np
def pdist(x,L): return (x+L/2)%L-L/2

def alignment_batch(U,R,L,batch=48):
    """Global 8x FFT search plus continuous Fourier-correlation Newton refinement.

    Return ||u(x+s)-r(x)||/||r|| and wrapped s. This is a common shift of
    the whole field, not an individual soliton scattering phase shift.
    """
    N=U.shape[1];k=2*np.pi*np.fft.rfftfreq(N,L/N)
    weights=np.full(len(k),2.);weights[[0,-1]]=1
    errors=[];shifts=[]
    for i in range(0,len(U),batch):
        u,r=U[i:i+batch],R[i:i+batch]
        uh,rh=np.fft.rfft(u,axis=-1),np.fft.rfft(r,axis=-1)
        products=np.conj(rh)*uh
        s=np.argmax(np.fft.irfft(products,n=8*N,axis=-1),axis=-1)*L/(8*N)
        weighted=products*weights
        for _ in range(5):
            z=weighted*np.exp(1j*s[:,None]*k)
            d1=(z*(1j*k)).real.sum(axis=-1)
            d2=(z*(-k*k)).real.sum(axis=-1)
            step=np.divide(d1,d2,out=np.zeros_like(d1),where=d2 < -1e-24)
            s-=np.clip(step,-L/(8*N),L/(8*N))
        shifted=np.fft.irfft(uh*np.exp(1j*s[:,None]*k),n=N,axis=-1)
        e=np.linalg.norm(shifted-r,axis=-1)/np.linalg.norm(r,axis=-1)
        same=np.all(u==r,axis=-1);s[same]=0.;e[same]=0.
        errors.extend(e);shifts.extend(pdist(s,L))
    return np.array(errors),np.array(shifts)
