"""Rebuild profile/branch comparisons from newly computed arrays and PDF vectors."""
from pathlib import Path
import os,tempfile,csv,json
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'wave_reproduction_mpl'))
import numpy as np
from scipy.signal import resample
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1]
CASES=[(1,2.,[.131,.266,.4]),(2,1.,[.204,.412,.62]),(3,.5,[.192,.3852,.5799])]
COLORS={'euler':'black','whitham':'#0072B2','kdv':'#B23091'}

def curves(output,k,H,n=8192):
    x=2*np.pi*np.arange(n)/n/k;waves={}
    for model in ['euler','whitham','kdv']:
        p=Path(output)/f'profiles/{model}_k{k:g}_H{H:g}.npz'
        z=np.load(p)
        if not bool(z['accepted']):raise RuntimeError('Unaccepted result: '+str(p))
        if model=='euler':v=resample(z['eta'],n)
        else:
            co=z['coeff'];sp=np.zeros(n//2+1,dtype=complex);sp[:len(co)]=co*n/2;sp[0]*=2
            v=np.fft.irfft(sp,n)
        # Fixed coordinate convention: paper profiles place crest at lambda/2.
        # This is the same known half-period shift for every model, not a fit.
        v=np.roll(v,n//2)
        waves[model]=np.r_[v,v[0]]
    return np.r_[x,2*np.pi/k],waves

def error(x,u,y,v):
    lo=max(min(x),min(y));hi=min(max(x),max(y))
    q=np.unique(np.r_[lo,hi,x[(x>lo)&(x<hi)],y[(y>lo)&(y<hi)]])
    a=np.interp(q,x,u);b=np.interp(q,y,v)
    def square_integral(z):return np.sum(np.diff(q)*(z[:-1]**2+z[:-1]*z[1:]+z[1:]**2)/3)
    return float(100*np.sqrt(square_integral(a-b)/square_integral(b))),float(lo),float(hi)

def analyze(output):
    output=Path(output);rows=[]
    for fig,k,heights in CASES:
        for panel,H in zip('bcd',heights):
            x,w=curves(output,k,H)
            published={m:np.genfromtxt(ROOT/f'data/published/fig{fig}{panel}_{m}.csv',delimiter=',',names=True) for m in COLORS}
            for model in COLORS:
                p=published[model];val,lo,hi=error(x,w[model],p['x'],p['y'])
                rows.append(dict(case=f'Fig{fig}{panel}',model=model,comparison='ours versus published model curve',relative_L2_percent=val,window_lo=lo,window_hi=hi))
                if model!='euler':
                    val,lo,hi=error(x,w[model],x,w['euler'])
                    rows.append(dict(case=f'Fig{fig}{panel}',model=model,comparison='ours versus independently computed Euler',relative_L2_percent=val,window_lo=lo,window_hi=hi))
                    e=published['euler'];val,lo,hi=error(p['x'],p['y'],e['x'],e['y'])
                    rows.append(dict(case=f'Fig{fig}{panel}',model=model,comparison='published model versus published Euler; computed from PDF vectors',relative_L2_percent=val,window_lo=lo,window_hi=hi))
    with (output/'comparison_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def plot(output):
    output=Path(output);(output/'figures').mkdir(exist_ok=True)
    fig,axs=plt.subplots(3,3,figsize=(13,10))
    for col,(number,k,heights) in enumerate(CASES):
        for row,(panel,H) in enumerate(zip('bcd',heights)):
            ax=axs[row,col];x,waves=curves(output,k,H)
            for model,color in COLORS.items():
                source=np.genfromtxt(ROOT/f'data/published/fig{number}{panel}_{model}.csv',delimiter=',',names=True)
                ax.plot(source['x'],source['y'],color=color,ls=':',lw=1,alpha=.55)
                ax.plot(x,waves[model],color=color,lw=1.25)
            ax.set(title=f'Fig. {number}{panel}: k={k:g}, H={H:g}',xlabel='x',ylabel='eta',xlim=(0,2*np.pi/k))
    handles=[Line2D([0],[0],color=c,label=m.capitalize()) for m,c in COLORS.items()]
    handles += [Line2D([0],[0],color='.4',ls=':',label='Published PDF curve'),Line2D([0],[0],color='.4',label='Our computed solution')]
    fig.legend(handles=handles,loc='lower center',ncol=5,frameon=False)
    fig.suptitle('JCAM steady traveling waves: independent Euler, Whitham and KdV')
    fig.tight_layout(rect=(0,.055,1,.96));fig.savefig(output/'figures/profiles.png',dpi=180);fig.savefig(output/'figures/profiles.pdf');plt.close(fig)
    if all((output/f'branches/euler_k{k:g}.csv').exists() for _,k,_ in CASES):
        fig,axs=plt.subplots(1,3,figsize=(13,4))
        for ax,(number,k,_) in zip(axs,CASES):
            for model,color in COLORS.items():
                a=np.genfromtxt(output/f'branches/{model}_k{k:g}.csv',delimiter=',',names=True,dtype=None,encoding=None)
                assert np.all(a['accepted'].astype(str)=='True')
                source=np.genfromtxt(ROOT/f'data/published/fig{number}a_{model}.csv',delimiter=',',names=True)
                ax.plot(source['x'],source['y'],color=color,ls=':',alpha=.55)
                ax.plot(a['c'],a['H'],color=color,label=model.capitalize())
            ax.set(title=f'k={k:g}',xlabel='Phase speed c',ylabel='Wave height H')
        axs[0].legend(frameon=False);fig.tight_layout();fig.savefig(output/'figures/branches.pdf');fig.savefig(output/'figures/branches.png',dpi=180);plt.close(fig)
