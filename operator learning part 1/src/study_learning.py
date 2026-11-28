from pathlib import Path
import json
import numpy as np
from scipy.signal import savgol_filter
from scipy.optimize import minimize_scalar
from scipy.interpolate import PchipInterpolator
from solver import grid,integrate
from learning import fit_tail,extrapolate
from models import symbol

FAMILIES={'kdv':['linear_anchor','power_anchor'], 'bo':['linear_anchor','power_anchor'],
          'ilw':['linear_anchor','ilw_coth_anchor'],
          'whitham':['linear_anchor','sqrt_saturation_anchor']}

def evaluate(k,fit):
    k=np.asarray(k,dtype=float);kind=fit['kind']
    if kind in ('linear_anchor','power_anchor'):return extrapolate(k,fit)
    if kind=='ilw_coth_anchor':
        return fit['ac']*symbol(k,'ilw',delta=fit['delta'])/float(symbol(np.array([fit['kc']]),'ilw',delta=fit['delta'])[0])
    if kind=='sqrt_saturation_anchor':
        return fit['ac']+fit['b']*((k/fit['kc'])**(-.5)-1)
    raise ValueError(kind)

def fit(k,a,kind,width):
    if kind in ('linear_anchor','power_anchor'):return fit_tail(k,a,kind,width)
    x,y=np.asarray(k[-width:]),np.asarray(a[-width:])
    result=dict(kind=kind,width=int(width),kc=float(k[-1]),ac=float(a[-1]))
    if kind=='sqrt_saturation_anchor':
        X=(x/k[-1])**(-.5)-1
        unconstrained=float(np.dot(X,y-a[-1])/np.dot(X,X))
        result.update(b=max(0.,unconstrained),unconstrained_b=unconstrained,
                      constraint='b >= 0; fixed exponent -1/2',
                      asymptotic_limit=float(a[-1]-max(0.,unconstrained)))
    elif kind=='ilw_coth_anchor':
        def objective(logdelta):
            tmp=dict(result,delta=float(np.exp(logdelta)))
            return float(np.mean((evaluate(x,tmp)-y)**2))
        rr=minimize_scalar(objective,bounds=(np.log(.05),np.log(20.)),method='bounded',options={'xatol':1e-11})
        choices=[(objective(np.log(.05)),.05),(objective(np.log(20.)),20.),(float(rr.fun),float(np.exp(rr.x)))]
        error,delta=min(choices)
        result.update(delta=delta,fit_mse=error,at_parameter_bound=bool(delta<.05001 or delta>19.999))
    else:raise ValueError(kind)
    return result

def select(k,a,model):
    selected={};rows=[]
    for kind in FAMILIES[model]:
        candidates=[]
        for width in (4,6,8):
            folds=[];errors=[]
            try:
                for n in (8,10):
                    m=fit(k[:n],a[:n],kind,width);pred=evaluate(k[n:n+2],m)
                    err=(pred-a[n:n+2])/np.maximum(abs(a[n:n+2]),1e-12)
                    errors.extend(err.tolist())
                    folds.append(dict(prefix=n,fit_modes=list(range(n-width+1,n+1)),validation_modes=[n+1,n+2],
                                      predicted=pred.tolist(),observed=a[n:n+2].tolist(),temporary_fit=m))
                score=float(np.sqrt(np.mean(np.array(errors)**2)))
                if not np.isfinite(score):raise FloatingPointError('Non-finite validation score')
                candidate=dict(kind=kind,width=width,score=score,folds=folds,status='valid')
                candidates.append(candidate)
            except (ValueError,FloatingPointError,ZeroDivisionError) as error:
                candidate=dict(kind=kind,width=width,score=None,folds=folds,status='failed',error=str(error))
            rows.append(candidate)
        if not candidates:
            selected[kind]=dict(status='failed',error='No valid modal cross-validation window')
        else:
            best=min(candidates,key=lambda r:(r['score'],r['width']))
            try:selected[kind]=dict(fit(k,a,kind,best['width']),validation_score=best['score'],status='valid')
            except (ValueError,FloatingPointError) as error:selected[kind]=dict(status='failed',error=str(error))
    return dict(fits=selected,candidates=rows)

def estimate(clean,noise,save_dt=.01):
    N=clean.shape[-1];L=40.;modes=np.rint(np.fft.fftfreq(N)*N).astype(int)
    k=2*np.pi*np.fft.fftfreq(N,L/N)
    sigma=noise/100*np.std(clean)
    observed=clean+sigma*np.random.default_rng(10000+100*noise).standard_normal(clean.shape)
    v=np.fft.fft(observed,axis=-1);v[...,abs(modes)>42]=0
    filtered=np.fft.ifft(v,axis=-1).real
    smooth=savgol_filter(filtered,21,3,axis=1,mode='interp')[:,10:-10]
    derivative=savgol_filter(filtered,21,3,deriv=1,delta=save_dt,axis=1,mode='interp')[:,10:-10]
    uh=np.fft.fft(smooth,axis=-1)
    rh=-np.fft.fft(derivative,axis=-1)-3j*k*np.fft.fft(smooth*smooth,axis=-1)
    coeff=[];weights=[];bx=[];by=[]
    for mode in range(1,13):
        inds=np.flatnonzero(abs(modes)==mode)
        X=np.concatenate([(1j*k[i]*uh[...,i]).ravel() for i in inds])
        Y=np.concatenate([rh[...,i].ravel() for i in inds]);w=np.vdot(X,X).real
        coeff.append(np.vdot(X,Y).real/w);weights.append(w)
        for i in inds:bx.append((-1j*k[i]**3*uh[...,i]).ravel());by.append(rh[...,i].ravel())
    X,Y=np.concatenate(bx),np.concatenate(by)
    return dict(k=2*np.pi*np.arange(1,13)/L,a=np.array(coeff),weights=np.array(weights),
                beta=float(np.vdot(X,Y).real/np.vdot(X,X).real),noise_sigma=float(sigma)),observed

def train(root,model,config,backend='fftw'):
    out=Path(root)/'data'/model/'training';out.mkdir(parents=True,exist_ok=True)
    cfg=config['training'];N=cfg['truth_N'][model];L=cfg['L'];x,k=grid(N,L)
    rng=np.random.default_rng(cfg['seed']);clean=[];fine=[]
    for j in range(cfg['trajectories']):
        u0=np.zeros(N)
        for m in range(1,13):
            a,b=rng.normal(scale=cfg['coefficient_scale'][model]/m,size=2)
            u0+=a*np.cos(2*np.pi*m*x/L)+b*np.sin(2*np.pi*m*x/L)
        t,U,used=integrate(u0,L,symbol(k,model),cfg['T'],cfg['dt'][model],cfg['save_dt'],'ifrk4',0.,backend)
        assert np.isfinite(U).all()
        fine.append(U);clean.append(U[:,::N//cfg['observation_N']])
    clean=np.array(clean);fine=np.array(fine)
    np.savez_compressed(out/'clean_training.npz',t=t,u=clean,u_fine=fine,L=L,truth_N=N,
                        seed=cfg['seed'],coefficient_scale=cfg['coefficient_scale'][model])
    result={};npz={}
    for noise in cfg['noise_percent']:
        est,observed=estimate(clean,noise,cfg['save_dt'])
        np.savez_compressed(out/f'observed_noise{noise}.npz',t=t,u=observed,sigma=est['noise_sigma'])
        key=str(noise);result[key]=dict(beta=est['beta'],noise_sigma=est['noise_sigma'],
                                     a=est['a'].tolist(),weights=est['weights'].tolist(),
                                     **select(est['k'],est['a'],model))
        npz['a_'+key]=est['a'];npz['beta_'+key]=est['beta'];npz['weights_'+key]=est['weights']
        print('Learned',model,'noise',noise,'fits',result[key]['fits'],flush=True)
    npz['k']=est['k'];npz['true_a']=symbol(est['k'],model)
    np.savez(out/'learned_coefficients.npz',**npz)
    result['oracle']=select(est['k'],symbol(est['k'],model),model)
    (out/'fits.json').write_text(json.dumps(result,indent=2))
    return result

def multiplier(k,model,noise,kind,variant,root):
    k=abs(np.asarray(k,dtype=float));truth=symbol(k,model)
    if kind=='reference' or variant=='reference':return truth,dict(boundary_jump=0.)
    path=Path(root)/'data'/model/'training'
    with np.load(path/'learned_coefficients.npz') as z:
        km=z['k'];a=z['a_'+str(noise)];beta=float(z['beta_'+str(noise)])
    allfits=json.loads((path/'fits.json').read_text());fitted=allfits[str(noise)]['fits']
    inside=k<=km[-1]+1e-12
    if variant=='exact_nodes':a=symbol(km,model)
    if variant=='oracle_refit':
        a=symbol(km,model);fitted=allfits['oracle']['fits']
        # Whole exact band makes the oracle-tail experiment unambiguous.
    # Freeze the representation before downstream tests. BO is linear in |k|;
    # ILW/Whitham are regular functions of k² at the origin. Preserve the
    # original KdV quadratic residual representation and frozen beta in oracles.
    if model=='kdv':
        delta=a+beta*km*km
        f=-beta*k*k+np.interp(k,np.r_[0,km],np.r_[0,delta])
        representation='quadratic baseline plus linear residual; beta frozen'
    elif model=='bo':
        f=np.interp(k,np.r_[0,km],np.r_[0,a])
        representation='piecewise linear in |k|'
    else:
        f=PchipInterpolator(np.r_[0,km*km],np.r_[0,a],extrapolate=False)(np.minimum(k,km[-1])**2)
        representation='PCHIP in k^2'
    if variant=='direct_interpolation':
        f=np.interp(k,np.r_[0,km],np.r_[0,a])
        representation='piecewise linear in |k| sensitivity'
    if variant in ('exact_in','oracle_refit'):f[inside]=truth[inside]
    if kind=='zero':f[~inside]=0.;tail_at_boundary=0.
    else:
        fitresult=fitted[kind]
        if fitresult.get('status')!='valid':raise ValueError('Unavailable fitted tail: '+str(fitresult))
        f[~inside]=evaluate(k[~inside],fitresult)
        tail_at_boundary=float(evaluate(np.array([km[-1]]),fitresult)[0])
    if variant=='exact_out':
        f[~inside]=truth[~inside];tail_at_boundary=float(symbol(np.array([km[-1]]),model)[0])
    inner_boundary=float(symbol(np.array([km[-1]]),model)[0]) if variant in ('exact_in','oracle_refit') else float(a[-1])
    f[k==0]=0
    if not np.isfinite(f).all():raise FloatingPointError('Non-finite multiplier')
    return f,dict(kc=float(km[-1]),physical_band_max_index=int(np.flatnonzero(inside)[-1]) if np.any(inside) else -1,
                  inside_boundary_value=inner_boundary,outside_boundary_limit=tail_at_boundary,
                  boundary_jump=tail_at_boundary-inner_boundary,
                  frozen_beta=beta,variant=variant,tail_reanchored=False,
                  band_representation=representation)
