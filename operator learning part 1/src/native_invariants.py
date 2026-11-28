"""Native periodic invariants for u_t + (3 u**2 + f(D)u)_x = 0.

BO/ILW hierarchy: Chapouto--Li--Oh, arXiv:2409.06905v2,
equations (3.3), (3.4), (3.18). The paper's field is
v = -3 * (u - mean(u)). Removing the mean allows direct use of the
paper's mean-zero theorem; the remaining constant advection preserves
these translation-invariant functionals. No learned operator is used
inside a truth-hierarchy diagnostic.

Higher invariants require smooth resolved fields. Their drift for a
modified tail equation is not an integration error certificate.
Whitham has only the three native invariants implemented here; four
additional entries are explicitly NONCONSERVED waveform diagnostics.
"""
from __future__ import annotations

import numpy as np

SOURCE = "https://arxiv.org/html/2409.06905v2#S3.SS1"
NATIVE_IMPLEMENTATION_VERSION = "2026-10-24.v2-stable-kdv"


def truth_symbol(k, model, delta=1.0, h=1.0):
    k = np.asarray(k, dtype=float)
    z = np.abs(k)
    model = model.lower()
    if model == "kdv":
        return -z*z
    if model == "bo":
        return -z
    if model == "ilw":
        if delta <= 0:
            raise ValueError("delta must be positive")
        a = delta*z
        out = np.zeros_like(z)
        small = (a > 0) & (a < 1e-3)
        out[small] = -(a[small]**2/3-a[small]**4/45+2*a[small]**6/945)/delta
        large = a >= 1e-3
        out[large] = -(z[large]/np.tanh(a[large])-1/delta)
        return out
    if model == "whitham":
        if h <= 0:
            raise ValueError("h must be positive")
        out = np.zeros_like(z)
        nz = z > 0
        out[nz] = np.sqrt(np.tanh(h*z[nz])/(h*z[nz]))-1
        return out
    raise ValueError(f"Unknown model {model!r}")


def interpolate_real(u, pad=8):
    """Exact Fourier interpolation, with real Nyquist split equally.

    This changes quadrature density only; it applies no field filter.
    Input has even length. pad >= 8 resolves degree-eight tangent tests.
    """
    u = np.asarray(u, dtype=float)
    n = u.shape[-1]
    if n % 2 or pad < 1 or int(pad) != pad:
        raise ValueError("Need even input length and positive integer padding")
    if pad == 1:
        return u.copy()
    m = n*pad
    coeff = np.fft.rfft(u, axis=-1)/n
    coeff[..., -1] *= 0.5
    padded = np.zeros(u.shape[:-1]+(m//2+1,), dtype=complex)
    padded[..., :coeff.shape[-1]] = coeff
    return np.fft.irfft(padded, n=m, axis=-1)*m


def _mult(u, symbol):
    return np.fft.ifft(np.fft.fft(u, axis=-1)*symbol, axis=-1)


def periodic_rhs(u, L, model, delta=1.0, h=1.0, moving_speed=0.0):
    """Unfiltered collocation RHS; supply an adequately padded smooth state."""
    u = np.asarray(u, dtype=float)
    k = 2*np.pi*np.fft.fftfreq(u.shape[-1], L/u.shape[-1])
    fu = _mult(u, truth_symbol(k, model, delta, h)).real
    return -_mult(3*u*u + fu-moving_speed*u, 1j*k).real


def basic_values(u, L, model, delta=1.0, h=1.0, pad=8, tangent=None):
    """Return [M, P, H_truth], and optional analytic directional derivative."""
    z = interpolate_real(u, pad)
    k = 2*np.pi*np.fft.fftfreq(z.shape[-1], L/z.shape[-1])
    fu = _mult(z, truth_symbol(k, model, delta, h)).real
    vals = L*np.stack([z.mean(-1), (z*z/2).mean(-1),
                       (z**3+z*fu/2).mean(-1)], axis=-1)
    if tangent is None:
        return vals
    dz = interpolate_real(tangent, pad)
    dvals = L*np.stack([dz.mean(-1), (z*dz).mean(-1),
                        ((3*z*z+fu)*dz).mean(-1)], axis=-1)
    return vals, dvals


def backlund_values(u, L, model, delta=1.0, order=7, pad=8,
                    tangent=None, center=True, return_imag=False):
    """C_n = Re int chi_n[-3*(u-mean u)] dx, n=1,...,order.

    Returned columns 4--7 are independent higher native invariants.
    The recurrence is polynomial; complex intermediate densities are
    required. No conjugation is inserted in their products.
    Supplying tangent computes the exact differentiated recurrence,
    not a subtraction-based finite difference.
    """
    model = model.lower()
    if model not in ("bo", "ilw"):
        raise ValueError("Baecklund hierarchy is only used for BO or ILW")
    if not 1 <= order <= 7:
        raise ValueError("Implemented and verified orders are 1 through 7")
    z = interpolate_real(u, pad)
    dz = None if tangent is None else interpolate_real(tangent, pad)
    if center:
        z = z-z.mean(axis=-1, keepdims=True)
        if dz is not None:
            dz = dz-dz.mean(axis=-1, keepdims=True)
    v = -3*z
    dv = None if dz is None else -3*dz
    k = 2*np.pi*np.fft.fftfreq(z.shape[-1], L/z.shape[-1])
    invdelta = 0.0 if model == "bo" else 1/delta
    # (G_delta-i) d_x + 1/delta; zero mode is exactly 1/delta.
    a = -truth_symbol(k, model, delta)+k+invdelta
    chi = [np.zeros_like(v, dtype=complex), 2*v.astype(complex)]
    expc = [np.ones_like(v, dtype=complex), chi[1]]
    if dv is not None:
        dchi = [np.zeros_like(v, dtype=complex), 2*dv.astype(complex)]
        dexpc = [np.zeros_like(v, dtype=complex), dchi[1]]
    for n in range(2, order+1):
        remainder = sum(j*chi[j]*expc[n-j] for j in range(1,n))/n
        cn = -remainder-_mult(chi[n-1], a)
        chi.append(cn)
        expc.append(cn+remainder)
        if dv is not None:
            dr = sum(j*(dchi[j]*expc[n-j]+chi[j]*dexpc[n-j])
                     for j in range(1,n))/n
            dcn = -dr-_mult(dchi[n-1], a)
            dchi.append(dcn)
            dexpc.append(dcn+dr)
    raw = L*np.stack([c.mean(axis=-1) for c in chi[1:]], axis=-1)
    vals = raw if return_imag else raw.real
    if dv is None:
        return vals
    draw = L*np.stack([c.mean(axis=-1) for c in dchi[1:]], axis=-1)
    return vals, draw if return_imag else draw.real


# A monomial is (coefficient, powers of u,u_x,...,u_xxxxx).
# These match the archived KdV normalization, independently checked by
# exact differentiated polynomials on random band-limited states.
KDV_TERMS = [
    [(1,(1,0,0,0,0,0))],
    [(0.5,(2,0,0,0,0,0))],
    [(1,(3,0,0,0,0,0)),(-0.5,(0,2,0,0,0,0))],
    [(2.5,(4,0,0,0,0,0)),(-5,(1,2,0,0,0,0)),(0.5,(0,0,2,0,0,0))],
    [(7,(5,0,0,0,0,0)),(-35,(2,2,0,0,0,0)),(7,(1,0,2,0,0,0)),
     (-0.5,(0,0,0,2,0,0))],
    [(21,(6,0,0,0,0,0)),(-210,(3,2,0,0,0,0)),(63,(2,0,2,0,0,0)),
     (-9,(1,0,0,2,0,0)),(-17.5,(0,4,0,0,0,0)),(10,(0,0,3,0,0,0)),
     (0.5,(0,0,0,0,2,0))],
    [(66,(7,0,0,0,0,0)),(-1155,(4,2,0,0,0,0)),(462,(3,0,2,0,0,0)),
     (-99,(2,0,0,2,0,0)),(-385,(1,4,0,0,0,0)),(220,(1,0,3,0,0,0)),
     (11,(1,0,0,0,2,0)),(231,(0,2,2,0,0,0)),(-55,(0,0,1,2,0,0)),
     (-0.5,(0,0,0,0,0,2))],
]


def kdv_values(u, L, pad=8, tangent=None):
    # Differentiate ORIGINAL Fourier coefficients before padding. Re-FFTing
    # an interpolated state creates roundoff modes up to pad times Nyquist;
    # raising those spurious frequencies to the fifth power pollutes K6.
    def stable_derivatives(state):
        state=np.asarray(state,dtype=float)
        n=state.shape[-1]
        if n%2 or pad<1 or int(pad)!=pad:
            raise ValueError('Need even input length and positive integer padding')
        m=n*pad
        coeff=np.fft.rfft(state,axis=-1)/n
        if pad>1:coeff[...,-1]*=.5
        k=2*np.pi*np.fft.rfftfreq(n,L/n)
        result=[]
        for r in range(6):
            padded=np.zeros(state.shape[:-1]+(m//2+1,),dtype=complex)
            padded[...,:len(k)]=coeff*(1j*k)**r
            result.append(np.fft.irfft(padded,n=m,axis=-1)*m)
        return result
    d=stable_derivatives(u)
    z=d[0]
    if tangent is not None:
        dd=stable_derivatives(tangent)
    vals, rates = [], []
    for terms in KDV_TERMS:
        rho = np.zeros_like(z)
        drho = np.zeros_like(z)
        for coefficient, powers in terms:
            product = np.ones_like(z)*coefficient
            for j,p in enumerate(powers):
                product *= d[j]**p
            rho += product
            if tangent is not None:
                for r,p in enumerate(powers):
                    if p:
                        derivative = coefficient*p*dd[r]
                        for j,q in enumerate(powers):
                            derivative = derivative*d[j]**(q-(j==r))
                        drho += derivative
        vals.append(L*rho.mean(-1))
        rates.append(L*drho.mean(-1))
    values = np.stack(vals, axis=-1)
    return values if tangent is None else (values, np.stack(rates, axis=-1))


def native_values(u, L, model, delta=1.0, h=1.0, pad=8, tangent=None):
    """Seven entries for KdV/BO/ILW; three genuine entries for Whitham."""
    if model.lower() == "kdv":
        return kdv_values(u, L, pad, tangent)
    basic = basic_values(u,L,model,delta,h,pad,tangent)
    if model.lower() == "whitham":
        return basic
    higher = backlund_values(u,L,model,delta,7,pad,tangent)
    if tangent is None:
        return np.concatenate([basic, higher[..., 3:7]], axis=-1)
    return tuple(np.concatenate([b,c[...,3:7]],axis=-1)
                 for b,c in zip(basic,higher))


def labels(model):
    if model.lower() == "kdv":
        return [f"K{i}" for i in range(7)]
    if model.lower() == "whitham":
        return ["M", "P", "H_truth"]
    return ["M", "P", "H_truth", "C4_centered", "C5_centered",
            "C6_centered", "C7_centered"]


def whitham_waveform_metrics(u, L):
    """Four NONCONSERVED additions: maximum, minimum, TV, and int ux**2.

    Collision/shift/peak diagnostics remain separate in the main study.
    The four quantities here are not called H3--H6 or conservation laws.
    """
    u = np.asarray(u, dtype=float)
    k = 2*np.pi*np.fft.fftfreq(u.shape[-1],L/u.shape[-1])
    ux = _mult(u,1j*k).real
    return np.stack([u.max(-1),u.min(-1),
                     np.abs(np.roll(u,-1,axis=-1)-u).sum(-1),
                     L*(ux*ux).mean(-1)],axis=-1)
