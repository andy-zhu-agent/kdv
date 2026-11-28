"""Fourier--Galerkin solvers for u_t + 6 u u_x + d_x F_f u = 0.

Space: real Fourier modes |m| < N/3, with the quadratic product dealiased.
Time: ETDRK4 (Kassam--Trefethen) or integrating-factor classical RK4.
No viscosity, filtering beyond Galerkin projection, or invariant correction.
The optional FFTW kernel accelerates exactly the two NumPy algorithms below.
"""
from __future__ import annotations
from pathlib import Path
import json
import time
import warnings
import subprocess
import numpy as np


def grid(N: int, L: float):
    if N < 32 or N % 2 or L <= 0:
        raise ValueError('Use an even N >= 32 and L > 0.')
    return np.arange(N) * L / N - L / 2, 2 * np.pi * np.fft.rfftfreq(N, L / N)


def two_soliton(x, t=0.0):
    """Line two-soliton formula; used ONLY to construct the periodic initial state."""
    kappa = np.array([0.8, 0.45])
    centers = np.array([-15.0, 5.0])
    bits = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    phase = 2*kappa[:, None]*(np.asarray(x)[None, :] - 4*kappa[:, None]**2*t - centers[:, None])
    logw = bits @ phase
    logw += (bits[:, 0]*bits[:, 1])[:, None]*np.log(((kappa[0]-kappa[1])/(kappa[0]+kappa[1]))**2)
    logw -= logw.max(axis=0)
    weights = np.exp(logw)
    weights /= weights.sum(axis=0)
    slopes = bits @ (2*kappa)
    mean_slope = slopes @ weights
    return 2*np.sum(weights*(slopes[:, None]-mean_slope)**2, axis=0)


def initial_pair(x, L):
    return sum(two_soliton(x + j*L) for j in range(-2, 3))


def etd_coefficients(lam, h):
    """64-point full-circle contour: retain complex coefficients for dispersion."""
    roots = np.exp(2j*np.pi*(np.arange(64)+0.5)/64)
    z = h*lam[:, None] + roots
    ez = np.exp(z)
    Q = h*np.mean(np.expm1(z/2)/z, axis=1)
    b1 = h*np.mean((-4-z+ez*(4-3*z+z*z))/z**3, axis=1)
    b2 = h*np.mean((2+z+ez*(-2+z))/z**3, axis=1)
    b3 = h*np.mean((-4-3*z-z*z+ez*(4-z))/z**3, axis=1)
    zero = lam == 0
    Q[zero] = h/2
    b1[zero] = b2[zero] = b3[zero] = h/6
    return np.exp(h*lam), np.exp(h*lam/2), Q, b1, b2, b3


def integrate_numpy(u0, L, f, T, dt, save_dt, method='etdrk4', frame=1.5, viscosity=0.0):
    N = len(u0)
    _, k = grid(N, L)
    mask = np.arange(len(k)) <= (N-1)//3
    w = np.fft.rfft(u0)*mask
    steps, stride = round(T/dt), round(save_dt/dt)
    if stride < 1 or abs(steps*dt-T) > 1e-9 or abs(stride*dt-save_dt) > 1e-9:
        raise ValueError('T and save_dt must be multiples of dt.')
    E, E2, Q, b1, b2, b3 = etd_coefficients(-1j*k*(f-frame)-viscosity*k*k, dt)
    def nonlinear(v):
        u = np.fft.irfft(v, n=N)
        return -3j*k*mask*np.fft.rfft(u*u)
    times, states = [0.0], [np.fft.irfft(w, n=N)]
    with np.errstate(over='raise', invalid='raise'):
        for step in range(1, steps+1):
            n1 = nonlinear(w)
            if method == 'etdrk4':
                a = E2*w + Q*n1
                n2 = nonlinear(a)
                b = E2*w + Q*n2
                n3 = nonlinear(b)
                c = E2*a + Q*(2*n3-n1)
                n4 = nonlinear(c)
                w = E*w + b1*n1 + 2*b2*(n2+n3) + b3*n4
            elif method == 'ifrk4':
                a = E2*(w+dt*n1/2)
                n2 = nonlinear(a)
                b = E2*w+dt*n2/2
                n3 = nonlinear(b)
                c = E*w+dt*E2*n3
                n4 = nonlinear(c)
                w = E*w+dt/6*(E*n1+2*E2*(n2+n3)+n4)
            else:
                raise ValueError(method)
            w *= mask
            if step % stride == 0 or step == steps:
                times.append(step*dt)
                states.append(np.fft.irfft(w, n=N))
    return np.asarray(times), np.asarray(states)


def integrate(u0, L, f, T, dt, save_dt, method='etdrk4', frame=1.5, backend='auto', viscosity=0.0):
    if backend == 'numpy':
        return (*integrate_numpy(u0, L, f, T, dt, save_dt, method, frame, viscosity), 'numpy')
    try:
        from _fftw import evolve, kernel
        kernel()
    except (ImportError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        if backend == 'fftw':
            raise
        warnings.warn(f'FFTW unavailable ({error}); using NumPy.')
        return (*integrate_numpy(u0, L, f, T, dt, save_dt, method, frame, viscosity), 'numpy')
    N = len(u0)
    _, k = grid(N, L)
    cutoff = (N-1)//3
    w = np.fft.rfft(u0)*(np.arange(len(k)) <= cutoff)
    coeffs = etd_coefficients(-1j*k*(f-frame)-viscosity*k*k, dt)
    steps, stride = round(T/dt), round(save_dt/dt)
    if stride < 1 or abs(steps*dt-T)>1e-9 or abs(stride*dt-save_dt)>1e-9:
        raise ValueError('T and save_dt must be multiples of dt.')
    t, U = evolve(N, steps, stride, dt, method, 2, cutoff, 3.0, k, w, *coeffs)
    return t, U, 'fftw'
