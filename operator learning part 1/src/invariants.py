import numpy as np

def own_hamiltonian(U,L,f):
    N=U.shape[-1]
    Fu=np.fft.irfft(np.fft.rfft(U,axis=-1)*f,n=N,axis=-1)
    return L*np.mean(0.5*U*Fu+U**3,axis=-1)
