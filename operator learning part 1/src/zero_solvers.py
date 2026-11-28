"""Independent zero-tail checks.

PDE in y=x-frame*t:
    u_t + (3*u**2-frame*u)_y = -d_y F_zero(u).
Only the quadratic flux is replaced by WENO5/Lax--Friedrichs or Godunov.
The nonlocal low-band forcing is EXACTLY the same Fourier multiplier.
These shock-capturing discretizations are dissipative weak-solution probes,
not alternative exactly energy-conserving Galerkin discretizations.
"""
from __future__ import annotations
import numpy as np
from solver import grid


def weno_left(v):
    """Jiang--Shu fifth-order left numerical-flux reconstruction."""
    vm2, vm1 = np.roll(v,2), np.roll(v,1)
    vp1, vp2 = np.roll(v,-1), np.roll(v,-2)
    p0=(2*vm2-7*vm1+11*v)/6
    p1=(-vm1+5*v+2*vp1)/6
    p2=(2*v+5*vp1-vp2)/6
    b0=13/12*(vm2-2*vm1+v)**2 + .25*(vm2-4*vm1+3*v)**2
    b1=13/12*(vm1-2*v+vp1)**2 + .25*(vm1-vp1)**2
    b2=13/12*(v-2*vp1+vp2)**2 + .25*(3*v-4*vp1+vp2)**2
    eps=1e-6
    w0=.1/(eps+b0)**2; w1=.6/(eps+b1)**2; w2=.3/(eps+b2)**2
    return (w0*p0+w1*p1+w2*p2)/(w0+w1+w2)


def weno_flux(u, frame):
    flux=3*u*u-frame*u
    alpha=np.max(abs(6*u-frame))
    plus=.5*(flux+alpha*u); minus=.5*(flux-alpha*u)
    # Reflect the negative flux: right-biased reconstruction at i+1/2.
    return weno_left(plus)+np.roll(weno_left(minus[::-1])[::-1],-1)


def godunov_flux(u, frame):
    """First-order Godunov flux for convex F(u)=3u^2-frame*u."""
    left, right=u, np.roll(u,-1)
    fl=3*left**2-frame*left; fr=3*right**2-frame*right
    rare=np.where(6*left-frame>=0,fl,np.where(6*right-frame<=0,fr,-frame**2/12))
    shock=np.where(3*(left+right)-frame>=0,fl,fr)
    return np.where(left<=right,rare,shock)


def shock_rhs(u,L,f,frame,scheme):
    N=len(u); _,k=grid(N,L)
    face=weno_flux(u,frame) if scheme=='weno5' else godunov_flux(u,frame)
    source=-np.fft.irfft(1j*k*f*np.fft.rfft(u),n=N)
    return -(face-np.roll(face,1))/(L/N)+source


def integrate_shock(u0,L,f,T,dt,save_dt,scheme='weno5',frame=1.5):
    """SSPRK3; no state mask and no hand-added viscosity."""
    if scheme not in ('weno5','godunov'):
        raise ValueError(scheme)
    steps,stride=round(T/dt),round(save_dt/dt)
    if min(steps,stride)<1 or abs(steps*dt-T)>1e-10 or abs(stride*dt-save_dt)>1e-10:
        raise ValueError('T and save_dt must be integer multiples of dt.')
    u=np.array(u0,dtype=float,copy=True); times=[0.]; states=[u.copy()]
    rhs=lambda v:shock_rhs(v,L,f,frame,scheme)
    with np.errstate(over='raise',invalid='raise'):
        for j in range(1,steps+1):
            u1=u+dt*rhs(u)
            u2=.75*u+.25*(u1+dt*rhs(u1))
            u=(u+2*(u2+dt*rhs(u2)))/3
            if j%stride==0 or j==steps:
                times.append(j*dt); states.append(u.copy())
    return np.array(times),np.array(states)


def integrate_classical(u0,L,f,T,dt,save_dt,frame=1.5):
    """Plain classical RK4 applied to the SAME Fourier--Galerkin ODE.

    Used only for bounded zero-tail multipliers and short times, never for
    the stiff high-k KdV generator in production runs.
    """
    N=len(u0); _,k=grid(N,L);mask=np.arange(len(k)) <= (N-1)//3
    w=np.fft.rfft(u0)*mask
    def rhs(v):
        u=np.fft.irfft(v,n=N)
        return -1j*k*((f-frame)*v+3*mask*np.fft.rfft(u*u))
    steps,stride=round(T/dt),round(save_dt/dt)
    times=[0.];states=[np.fft.irfft(w,n=N)]
    with np.errstate(over='raise',invalid='raise'):
        for j in range(1,steps+1):
            k1=rhs(w);k2=rhs(w+dt*k1/2);k3=rhs(w+dt*k2/2);k4=rhs(w+dt*k3)
            w=(w+dt*(k1+2*k2+2*k3+k4)/6)*mask
            if j%stride==0 or j==steps:
                times.append(j*dt);states.append(np.fft.irfft(w,n=N))
    return np.array(times),np.array(states)
