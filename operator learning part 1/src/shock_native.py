"""ctypes interface; compiler and FFTW provenance are written to logs."""
from pathlib import Path
import ctypes,sys,sysconfig,subprocess,json,os
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def library():
    from native_build import build
    dll=ctypes.CDLL(str(build('shock_kernel.c')));ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    dll.shock_create.argtypes=[ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_int,ptr];dll.shock_create.restype=ctypes.c_void_p
    dll.shock_destroy.argtypes=[ctypes.c_void_p]
    dll.shock_rhs_c.argtypes=[ctypes.c_void_p,ptr,ptr]
    dll.shock_advance.argtypes=[ctypes.c_void_p,ptr,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_double,ptr];dll.shock_advance.restype=ctypes.c_int
    return dll
class Integrator:
    def __init__(self,N,L,f,method,frame=1.5):
        self.dll=library();k=2*np.pi*np.fft.rfftfreq(N,L/N);self.ptr=self.dll.shock_create(N,L,frame,0 if method=='weno5' else 1,np.ascontiguousarray(k*f))
    def rhs(self,u):
        out=np.empty_like(u);self.dll.shock_rhs_c(self.ptr,np.ascontiguousarray(u),out);return out
    def advance(self,u,t,target,cfl=.25,fixed=0.):
        stats=np.empty(6);rc=self.dll.shock_advance(self.ptr,u,t,target,cfl,fixed,stats)
        if rc:raise FloatingPointError(f'Native integration failed rc={rc}, interval=[{t},{target}]; not a successful state.')
        if not np.isfinite(u).all():raise FloatingPointError('Non-finite state')
        return dict(zip(['steps','rejected','min_dt','max_dt','max_stage_number','max_source_number'],map(float,stats)))
    def close(self):
        if getattr(self,'ptr',None):self.dll.shock_destroy(self.ptr);self.ptr=None
    def __del__(self):self.close()
