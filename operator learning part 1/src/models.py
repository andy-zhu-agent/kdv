"""The four real-even symbols in the supplied main.tex; alpha is fixed at 6."""
import numpy as np

def symbol(k, model, beta=1., delta=1., h=1.):
    k=np.abs(np.asarray(k,dtype=float))
    if model=='kdv':return -beta*k*k
    if model=='bo':return -beta*k
    if model=='ilw':
        z=delta*k;out=np.empty_like(k);small=z<1e-4
        out[small]=-beta/delta*(z[small]**2/3-z[small]**4/45+2*z[small]**6/945)
        out[~small]=-beta*(k[~small]/np.tanh(z[~small])-1/delta)
        return out
    if model=='whitham':
        z=h*k;out=np.empty_like(k);small=z<1e-4
        out[small]=-z[small]**2/6+19*z[small]**4/360
        out[~small]=np.sqrt(np.tanh(z[~small])/z[~small])-1
        return out
    raise ValueError(model)

def even_project(u):
    return .5*(u+np.roll(u[::-1],1))

def solitary_wave(model,c,N=4096,L=60.,tol=2e-12,maxiter=20000):
    """Periodic zero-integration-constant travelling wave via Petviashvili.

    Solve (c-f(D))phi=3phi^2 with the same 2/3 Galerkin product. No KdV
    pulse is silently used as the BO/ILW/Whitham travelling-wave solution.
    """
    x=np.arange(N)*L/N-L/2;k=2*np.pi*np.fft.rfftfreq(N,L/N)
    f=symbol(k,model);mask=np.arange(len(k))<N/3
    if model=='bo':u=(2*c/3)/(1+(c*x)**2)
    else:
        b=1/6 if model=='whitham' else (1/3 if model=='ilw' else 1.)
        u=c/2/np.cosh(np.sqrt(c/(4*b))*x)**2
    u=np.fft.irfft(np.fft.rfft(u)*mask,n=N)
    linear=c-f
    for it in range(maxiter):
        Lu=np.fft.irfft(linear*np.fft.rfft(u),n=N)
        non=3*np.fft.irfft(np.fft.rfft(u*u)*mask,n=N)
        S=np.dot(u,Lu)/np.dot(u,non)
        v=S*S*np.fft.irfft(np.fft.rfft(non)/linear,n=N)
        residual=np.linalg.norm(Lu-non)/np.linalg.norm(non)
        change=np.linalg.norm(v-u)/np.linalg.norm(u)
        if not np.isfinite(v).all() or np.max(abs(v))>10:raise FloatingPointError('Solitary iteration diverged')
        u=v
        if residual<tol and change<tol:break
    else:raise RuntimeError(f'Solitary wave did not converge: {model},c={c},residual={residual}')
    final_res=np.linalg.norm(np.fft.irfft(linear*np.fft.rfft(u),n=N)-3*np.fft.irfft(np.fft.rfft(u*u)*mask,n=N))/np.linalg.norm(3*u*u)
    return x,u,dict(model=model,c=c,N=N,L=L,iterations=it+1,residual=float(final_res),
                    amplitude=float(u.max()),minimum=float(u.min()),mean=float(u.mean()),
                    type='periodic travelling-wave approximation; pair is a superposition, not an exact two-soliton formula')
