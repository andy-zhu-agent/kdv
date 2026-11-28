"""ETDRK4 for unchanged WENO5/Godunov transport and exact Fourier dispersion.

u_t = -D_flux(3*u**2-frame*u) - D_Fourier F[u].
Only the second, linear term is exponentiated. No Galerkin mask, viscosity,
filter, clipping, mean reset, or initial-data averaging is introduced here.
ETDRK4 is NOT SSP: a transport CFL check is a guard, not a stability proof.

Use short segments for checkpointing: integrate(previous_final, ..., T=segment)
returns local elapsed times. The caller saves checkpoints and offsets times.
T and save_dt are integer multiples of dt; no output-time interpolation occurs.
"""
from pathlib import Path
import ctypes
import ctypes.util
import hashlib
import json
import os
import subprocess
import sys
import sysconfig
import time
import warnings
import numpy as np

_DLL=None

def _coefficients(lam,h):
    roots=np.exp(2j*np.pi*(np.arange(64)+.5)/64)
    z=h*lam[:,None]+roots
    ez=np.exp(z)
    Q=h*np.mean(np.expm1(z/2)/z,axis=1)
    b1=h*np.mean((-4-z+ez*(4-3*z+z*z))/z**3,axis=1)
    b2=h*np.mean((2+z+ez*(-2+z))/z**3,axis=1)
    b3=h*np.mean((-4-3*z-z*z+ez*(4-z))/z**3,axis=1)
    zero=lam==0
    Q[zero]=h/2
    b1[zero]=b2[zero]=b3[zero]=h/6
    return [np.ascontiguousarray(v) for v in (np.exp(h*lam),np.exp(h*lam/2),Q,b1,b2,b3)]

def library():
    """Build a content-addressed shared library only inside this study's audit."""
    global _DLL
    if _DLL is not None:return _DLL
    from native_build import build
    dll=ctypes.CDLL(str(build('etd_shock_kernel.c')))
    ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    cptr=np.ctypeslib.ndpointer(dtype=np.complex128,flags='C_CONTIGUOUS')
    dll.integrate_etd_shock.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_int,
        ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_int,ctypes.c_double,
        cptr,cptr,cptr,cptr,cptr,cptr,cptr,ptr,ptr,ctypes.POINTER(ctypes.c_int)]
    dll.integrate_etd_shock.restype=ctypes.c_int
    dll.etd_transport_rhs.argtypes=[ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_int,ptr,ptr]
    dll.etd_transport_rhs.restype=ctypes.c_int
    _DLL=dll
    return dll

def transport_rhs(u,L,method='weno5',frame=1.5,backend='numpy'):
    """Unchanged original semidiscrete transport, without the Fourier source."""
    if method not in ('weno5','godunov'):raise ValueError(method)
    u=np.ascontiguousarray(u,dtype=float)
    if backend=='fftw':
        out=np.empty_like(u)
        rc=library().etd_transport_rhs(len(u),L,frame,0 if method=='weno5' else 1,u,out)
        if rc:raise FloatingPointError(f'Transport kernel failed rc={rc}')
        return out
    if backend!='numpy':raise ValueError(backend)
    from zero_solvers import weno_flux,godunov_flux
    face=weno_flux(u,frame) if method=='weno5' else godunov_flux(u,frame)
    return -(face-np.roll(face,1))/(L/len(u))

def integrate(u0,L,f,T,dt,save_dt,method='weno5',frame=1.5,backend='auto',cfl_max=.8):
    """Fixed-step ETDRK4; output is (elapsed_times, saved_states, metadata).

    Physical initial representation is provided by caller: do not silently
    convert original Godunov cell averages to WENO point samples, or conversely.
    cfl_max guards every evaluated RK stage; it is not a certified stability
    constant for ETDRK4 plus nonlocal dispersion. Refine dt independently.
    """
    start=time.perf_counter()
    if method not in ('weno5','godunov'):raise ValueError(method)
    if backend not in ('auto','fftw','numpy'):raise ValueError(backend)
    if np.iscomplexobj(u0) or np.iscomplexobj(f):raise ValueError('Real initial values and real-even multiplier required.')
    u0=np.ascontiguousarray(u0,dtype=float);f=np.ascontiguousarray(f,dtype=float)
    if u0.ndim!=1:raise ValueError('u0 must be one-dimensional')
    N=len(u0)
    if N<32 or N%2 or f.shape!=(N//2+1,):raise ValueError('Even N>=32 and an rfft-grid multiplier required.')
    if not np.isfinite([L,T,dt,save_dt,frame,cfl_max]).all() or min(L,dt,save_dt,cfl_max)<=0 or T<0:
        raise ValueError('Invalid domain, times or CFL guard')
    if not np.isfinite(u0).all() or not np.isfinite(f).all():raise FloatingPointError('Nonfinite input')
    steps=round(T/dt);stride=round(save_dt/dt)
    if steps>2147483647:raise ValueError('Segment exceeds 32-bit step count; use smaller segments.')
    if stride<1 or abs(steps*dt-T)>1e-10*max(1.,T) or abs(stride*dt-save_dt)>1e-10*max(1.,save_dt):
        raise ValueError('T and save_dt must be integer multiples of dt; states are not interpolated.')
    k=2*np.pi*np.fft.rfftfreq(N,L/N)
    lam=-1j*k*f
    # A real grid has one real Nyquist coefficient. The odd Fourier derivative
    # of that mode is zero, exactly as irfft(1j*k*f*rfft(u)) in the old source.
    # This retains its state/transport coefficient; it is not a Nyquist filter.
    lam[-1]=0.
    E,E2,Q,b1,b2,b3=_coefficients(lam,dt)
    w=np.ascontiguousarray(np.fft.rfft(u0))
    t=np.arange(0,steps+1,stride,dtype=float)*dt
    if steps%stride:t=np.r_[t,T]
    U=np.empty((len(t),N),dtype=float)
    used=backend
    if backend=='auto':
        try:library();used='fftw'
        except (RuntimeError,OSError,subprocess.SubprocessError) as exc:
            warnings.warn('FFTW unavailable; using complete NumPy ETD shock implementation: '+str(exc))
            used='numpy'
    if used=='fftw':
        stats=np.empty(3,dtype=float);failed=ctypes.c_int(0)
        rc=library().integrate_etd_shock(N,steps,stride,dt,L,frame,0 if method=='weno5' else 1,
            cfl_max,w,E,E2,Q,b1,b2,b3,U,stats,ctypes.byref(failed))
        if rc:
            reason={-1:'allocation',-2:'nonfinite state',-3:'FFTW plan',-4:'transport stage CFL exceeds guard'}.get(rc,'unknown')
            raise FloatingPointError(f'ETD shock failed: {reason}, rc={rc}, step={failed.value}, elapsed t={failed.value*dt}; no successful trajectory returned.')
        max_speed,max_cfl,nsteps=stats
    else:
        max_speed=0.;max_cfl=0.;nsteps=0
        U[0]=np.fft.irfft(w,n=N);ns=1
        def nonlinear(v):
            nonlocal max_speed,max_cfl
            u=np.fft.irfft(v,n=N)
            if not np.isfinite(u).all():raise FloatingPointError('Nonfinite ETD stage')
            speed=float(np.max(abs(6*u-frame)));nu=dt*speed/(L/N)
            max_speed=max(max_speed,speed);max_cfl=max(max_cfl,nu)
            if nu>cfl_max:raise FloatingPointError(f'Transport stage CFL {nu:g} exceeds guard {cfl_max:g}')
            return np.fft.rfft(transport_rhs(u,L,method,frame))
        with np.errstate(over='raise',invalid='raise'):
            for s in range(1,steps+1):
                n1=nonlinear(w);a=E2*w+Q*n1
                n2=nonlinear(a);b=E2*w+Q*n2
                n3=nonlinear(b);c=E2*a+Q*(2*n3-n1)
                n4=nonlinear(c)
                w=E*w+b1*n1+2*b2*(n2+n3)+b3*n4
                if not np.isfinite(w).all():raise FloatingPointError('Nonfinite ETD Fourier state')
                nsteps=s
                if s%stride==0 or s==steps:U[ns]=np.fft.irfft(w,n=N);ns+=1
    if not np.isfinite(U).all():raise FloatingPointError('Nonfinite saved state')
    meta=dict(status='completed',method=method,time_integrator='ETDRK4',backend=used,
        N=N,L=float(L),frame=float(frame),T=float(T),dt=float(dt),save_dt=float(save_dt),
        steps=int(nsteps),seconds=time.perf_counter()-start,max_stage_speed=float(max_speed),
        max_transport_stage_CFL=float(max_cfl),transport_CFL_guard=float(cfl_max),
        max_linear_frequency=float(np.max(abs(lam))),linear_dt_frequency=float(dt*np.max(abs(lam))),
        mass_drift_max_abs=float(np.max(abs(L*(U.mean(axis=1)-u0.mean())))),
        state_mask=False,added_viscosity=0.,interpolated_output=False,SSP=False,
        nyquist_convention='odd Fourier derivative is zero at real-grid Nyquist; state is retained',
        output_time_convention='local elapsed times; caller offsets checkpoint segments',
        initial_representation='unchanged supplied array; caller declares point samples or cell averages')
    return t,U,meta
