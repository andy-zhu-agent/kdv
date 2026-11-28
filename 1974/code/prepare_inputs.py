"""Regenerate all six UQ inputs from frozen upstream digitizations only.

No downstream reference is used. 95% labels are conditional pointwise reading
percentiles, not experimental confidence intervals or propagated solution bounds.
"""
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.interpolate import PchipInterpolator
ROOT=Path(__file__).resolve().parents[1]

def signed_curve(grid,q,u):
    assert q[-1]<52
    x=np.r_[q[0]-3,q[0]-2,q,52.,53.]
    y=np.r_[0.,0.,u,u[-1],u[-1]]
    curve=np.nan_to_num(PchipInterpolator(x,y,extrapolate=False)(grid))
    outside=grid>52;t=np.clip((grid[outside]-52)/20,0,1)
    curve[outside]=u[-1]*(1-3*t*t+2*t*t*t)
    return curve

def main(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    axes=json.loads((ROOT/'data/calibration/axes.json').read_text())
    for side,key in [('left','experimental_0_signed_window'),('right','author_input_0')]:
        a=np.genfromtxt(ROOT/f'data/trace/{key}.csv',delimiter=',',names=True,dtype=None,encoding=None)
        p=axes[key]
        if side=='left':
            a=a[~((a['q']>45)&(a['halfwidth_ref_px']>8))]
        else:
            u=a['eta_over_d'];amb=a['axis_ambiguous'].astype(str)=='True';peak=int(np.argmax(u))
            after=np.flatnonzero((np.arange(len(u))>peak)&((u<=0)|amb))
            before=np.flatnonzero((np.arange(len(u))<peak)&amb)
            a=a[(int(before[-1]) if len(before) else 0):(int(after[0])+1 if len(after) else len(u))]
            a=a[np.argsort(a['q'])]
        q=a['q'];u=a['eta_over_d'].copy();x=a['pixel_x'];y=a['pixel_y'];w=a['halfwidth_ref_px']
        if side=='left':
            grid=np.unique(np.r_[np.linspace(-20,100,12001),q]);central=signed_curve(grid,q,u)
        else:
            u=np.maximum(u,0);u[0]=u[-1]=0;grid=np.linspace(-20,50,7001)
            central=np.nan_to_num(PchipInterpolator(q,u,extrapolate=False)(grid))
        rng=np.random.default_rng(19801126+(side=='right'))
        draws=np.empty((6000,len(grid)),np.float32)
        for k in range(6000):
            dx0,dsx=rng.multivariate_normal([0,0],np.array(p['horizontal_fit_covariance']))
            db=rng.normal(0,p['baseline_fit_RMS_px']);dK=rng.normal(0,p['sigma_vertical_scale'])
            yy=y+rng.uniform(-1,1)*w
            D=p['baseline_slope_dy_dx']*x+p['baseline_intercept']+db-yy
            uu=D/(p['vertical_residual_scale_K']+dK)
            qq=(x-p['x0']-dx0+p['shear_dx_dy']*D/(1-p['baseline_slope_dy_dx']*p['shear_dx_dy']))/(p['px_per_q']+dsx)
            assert np.all(np.diff(qq)>0)
            if side=='left':draws[k]=signed_curve(grid,qq,uu).astype(np.float32)
            else:
                uu=np.maximum(uu,0);uu[0]=uu[-1]=0
                draws[k]=np.nan_to_num(PchipInterpolator(qq,uu,extrapolate=False)(grid)).astype(np.float32)
        low,high=np.quantile(draws,[.025,.975],axis=0)
        low=np.minimum(low,central);high=np.maximum(high,central)
        for scenario,values in [('central',central),('upper',high),('lower',low)]:
            target=output/f'{side}_{scenario}.csv'
            np.savetxt(target,np.c_[grid,values],delimiter=',',header='q,eta_over_d',comments='')
            supplied=ROOT/f'data/initial/{side}_{scenario}.csv'
            same=hashlib.sha256(target.read_bytes()).digest()==hashlib.sha256(supplied.read_bytes()).digest()
            if not same:
                original=np.genfromtxt(supplied,delimiter=',',names=True)
                if not np.allclose(original['eta_over_d'],values,rtol=1e-12,atol=1e-14):
                    raise RuntimeError('Regenerated inputs differ beyond floating-point tolerance: '+target.name)
            print('Rebuilt',target.name,'byte-identical:',same,flush=True)
