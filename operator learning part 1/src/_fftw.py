"""Optional ABI-level accelerator. A NumPy fallback is always available."""
from pathlib import Path
import ctypes,ctypes.util,subprocess,os,sys,warnings,sysconfig
import numpy as np

def kernel():
    from native_build import build
    dll=ctypes.CDLL(str(build('_fftw_kernel.c', contract_off=False)));fn=dll.integrate_fftw
    ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    cptr=np.ctypeslib.ndpointer(dtype=np.complex128,flags='C_CONTIGUOUS')
    fn.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_double,ptr,cptr,cptr,cptr,cptr,cptr,cptr,cptr,ptr,ctypes.POINTER(ctypes.c_int)]
    fn.restype=ctypes.c_int
    return fn

def evolve(N,nsteps,stride,h,method,power,cutoff,coeff,k,w,E,E2,Q,b1,b2,b3):
    fn=kernel();ns=nsteps//stride+1+(nsteps%stride!=0);U=np.empty((ns,N));fail=ctypes.c_int(0)
    arrs=[np.ascontiguousarray(a,dtype=np.complex128) for a in [w,E,E2,Q,b1,b2,b3]]
    rc=fn(N,nsteps,stride,h,0 if method=='etdrk4' else 1,power,cutoff,coeff,np.ascontiguousarray(k),*arrs,U,ctypes.byref(fail))
    if rc!=0: raise FloatingPointError(f'FFTW integration rc={rc}, step={fail.value}, t={fail.value*h}')
    t=np.r_[np.arange(0,nsteps+1,stride)*h]
    if nsteps%stride:t=np.r_[t,nsteps*h]
    return t,U
