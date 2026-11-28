"""Publication panels from frozen, actually saved PDE states only.

No PDE is rerun. No time or spatial interpolation is performed. Heatmaps
use nearest-snapshot display cells, retaining every saved time and up to
1024 actual spatial grid points. Curves use the full native spatial grids.
"""
from pathlib import Path
import os
from runtime import output_root, source_root, PACKAGE
ROOT=output_root();STUDY=source_root()
for item in ('runtime/mpl','runtime/tmp','figures','logs','data'):
    (ROOT/item).mkdir(parents=True,exist_ok=True)
os.environ['MPLCONFIGDIR']=str(ROOT/'runtime/mpl')
import sys,json,hashlib,gc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,ScalarFormatter
INDEX=PACKAGE/'config/paper_map.json'
MODELS=['kdv','bo','ilw','whitham']
NAME={'kdv':'KdV','bo':'BO','ilw':'ILW','whitham':'Whitham'}
SPECIAL={'kdv':'power_anchor','bo':'power_anchor','ilw':'ilw_coth_anchor','whitham':'sqrt_saturation_anchor'}
MAIN={'kdv':'power_anchor','bo':'power_anchor','ilw':'ilw_coth_anchor','whitham':'linear_anchor'}
LABEL={'linear_anchor':'Linear','power_anchor':'Power','ilw_coth_anchor':'Coth','sqrt_saturation_anchor':'Saturation','reference':'Reference','zero':'Zero'}
NOISE=[0,10,20,40]
SNAPSHOTS=(0.,500.,1000.)
INDEX_DF=pd.DataFrame(json.loads(INDEX.read_text())['displayed']);INDEX_DF['noise']=INDEX_DF['noise'].astype(int)
CONFIG=json.loads((PACKAGE/'config/models.json').read_text())
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],
 'mathtext.fontset':'dejavuserif','font.size':8.5,'axes.labelsize':8.5,
 'axes.titlesize':9,'xtick.labelsize':7.7,'ytick.labelsize':7.7,'legend.fontsize':8,
 'axes.linewidth':.55,'xtick.major.width':.55,'ytick.major.width':.55,
 'xtick.major.size':2.5,'ytick.major.size':2.5,'pdf.fonttype':42,'ps.fonttype':42,
 'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False})
PROVENANCE={'input_index':str(INDEX),'data_directory':str(STUDY/'results/trajectories'),
 'scientific_scope':'Plots of existing completed trajectories; no new PDE computation.',
 'coordinate':'Saved moving coordinate y = x_lab - v*t; no shift alignment is applied.',
 'heatmap_display':'All actual saved times, nearest-snapshot display cells; at most 1024 selected native spatial points; no state interpolation or filtering.',
 'line_display':'Full native grid, exact saved physical times 0, 500, 1000. No time interpolation.',
 'main_tail_selection':'Post hoc selection for illustration across the four observed noise levels; not a new training or validation rule.',
 'noisy_zero_scope':'No noisy-zero cases exist in the 48-video source. No clean zero state is reused as a noisy result.',
 'cases':{},'figures':{},'versions':{'numpy':np.__version__,'pandas':pd.__version__,'matplotlib':matplotlib.__version__}}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def fetch(model,tail,noise=0,method='etdrk4'):
    sel=INDEX_DF[(INDEX_DF.model==model)&(INDEX_DF['tail']==tail)&(INDEX_DF.noise==noise)&(INDEX_DF.method==method)]
    assert len(sel)==1,(model,tail,noise,method)
    return sel.iloc[0]

def load(row):
    case=row['case'];folder=STUDY/'results/trajectories'/case
    assert (folder/'completed.json').exists(),case
    cfg=json.loads((folder/'config.json').read_text())
    with np.load(folder/'operator.npz',allow_pickle=False) as z:x=z['x'].copy()
    ts=[];us=[];sources=[];boundaries=[];previous_t=None;previous_u=None
    for file in sorted(folder.glob('segment_*.npz')):
        with np.load(file,allow_pickle=False) as z:t=z['t'].copy();u=z['u'].copy()
        assert u.shape==(len(t),len(x)),(case,file,u.shape)
        assert np.isfinite(t).all() and np.isfinite(u).all(),(case,file)
        assert np.all(np.diff(t)>0),case
        start=0
        if previous_t is not None:
            assert t[0]==previous_t,(case,file,t[0],previous_t)
            difference=u[0]-previous_u
            boundaries.append({'time':float(t[0]),'max_abs':float(np.max(np.abs(difference))),
                               'relative_l2':float(np.linalg.norm(difference)/max(np.linalg.norm(previous_u),1e-30))})
            assert np.allclose(u[0],previous_u,rtol=2e-12,atol=2e-12),(case,file,'boundary mismatch beyond roundoff tolerance')
            start=1
        ts.append(t[start:]);us.append(u[start:]);previous_t=float(t[-1]);previous_u=u[-1].copy()
        sources.append({'file':str(file.relative_to(STUDY)),'sha256':sha(file),'first_time':float(t[0]),'last_time':float(t[-1]),'saved_frames_in_segment':len(t)})
    t=np.concatenate(ts);U=np.concatenate(us)
    assert t[0]==0 and t[-1]==1000 and cfg['T']==1000,(case,t[0],t[-1])
    assert len(t)==len(np.unique(t)) and np.all(np.diff(t)>0)
    snapshots={}
    for target in SNAPSHOTS:
        where=np.where(t==target)[0]
        assert len(where)==1,(case,target,'exact saved time absent')
        snapshots[target]=U[where[0]].copy()
    stride=max(1,len(x)//1024);heat=U[:,::stride].copy();xh=x[::stride].copy()
    record={'case':case,'model':row.model,'tail':row['tail'],'noise_percent':int(row.noise),
            'method':row.method,'N':len(x),'saved_frames':len(t),'t0':float(t[0]),'t_final':float(t[-1]),
            'snapshot_times':list(SNAPSHOTS),'heatmap_spatial_stride':stride,'heatmap_points':len(xh),
            'full_state_min':float(U.min()),'full_state_max':float(U.max()),'frame_speed':CONFIG[row.model]['frame'],
            'config':cfg,'config_sha256':sha(folder/'config.json'),'operator_sha256':sha(folder/'operator.npz'),
            'segments':sources,'duplicate_boundary_check':boundaries,
            'duplicate_boundary_policy':'Assert agreement within rtol=atol=2e-12; retain earlier saved state exactly, discard later duplicate.'}
    PROVENANCE['cases'][case]=record
    result=dict(case=case,x=x,t=t,heat=heat,xh=xh,snapshots=snapshots,row=row,
                minimum=record['full_state_min'],maximum=record['full_state_max'])
    del ts,us,U
    return result

def table(cases,tail,noise=0,method='etdrk4'):
    return cases[(tail,noise,method)]

def ranges(values):
    lo=min(v.minimum if hasattr(v,'minimum') else v['minimum'] for v in values)
    hi=max(v.maximum if hasattr(v,'maximum') else v['maximum'] for v in values)
    return lo,hi

def edges(t):
    mid=(t[:-1]+t[1:])/2
    return np.r_[t[0],mid,t[-1]]

def heat(ax,c,lim,show_y=True,show_x=True):
    t=c['t'];x=c['xh'];dx=x[1]-x[0]
    # Display the state sampled at each actual time over its nearest-time cell.
    # This is a piecewise constant plot, not numerical evolution at new times.
    xe=np.r_[x-dx/2,x[-1]+dx/2]
    artist=ax.pcolormesh(xe,edges(t),c['heat'],cmap='viridis',vmin=lim[0],vmax=lim[1],rasterized=True,shading='flat')
    L=CONFIG[c['row'].model]['L'];ax.set_xlim(-L/2,L/2);ax.set_ylim(0,1000)
    ax.set_xticks([-L/2,0,L/2]);ax.set_yticks([0,500,1000])
    ax.get_xticklabels()[0].set_horizontalalignment('left')
    ax.get_xticklabels()[-1].set_horizontalalignment('right')
    if show_y:ax.set_ylabel('$t$')
    else:ax.tick_params(labelleft=False)
    if show_x:ax.set_xlabel('$y=x-vt$',labelpad=2)
    else:ax.tick_params(labelbottom=False)
    return artist

def colorbar(fig,artist,ax):
    cb=fig.colorbar(artist,cax=ax)
    cb.ax.yaxis.set_major_locator(MaxNLocator(3))
    cb.set_label('$u$',rotation=0,labelpad=4)
    cb.outline.set_linewidth(.45)
    return cb

def save(fig,name,cases,kind,extra=None):
    record=dict(kind=kind,cases=[c['case'] for c in cases],size_inches=list(fig.get_size_inches()),files=[])
    if extra:record.update(extra)
    for ext in ('pdf','png'):
        path=ROOT/'figures'/f'{name}.{ext}'
        fig.savefig(path,dpi=300,facecolor='white')
        record['files'].append({'path':str(path.relative_to(ROOT)),'sha256':sha(path),'bytes':path.stat().st_size})
    PROVENANCE['figures'][name]=record;plt.close(fig)

def main_heats(model,cases):
    tail=MAIN[model];cs=[table(cases,tail,n) for n in NOISE];lim=ranges(cs)
    fig=plt.figure(figsize=(7.1,2.25));gs=fig.add_gridspec(1,5,width_ratios=[1,1,1,1,.055],left=.075,right=.935,bottom=.24,top=.80,wspace=.14)
    for i,(noise,c) in enumerate(zip(NOISE,cs)):
        ax=fig.add_subplot(gs[0,i]);artist=heat(ax,c,lim,show_y=i==0)
        ax.set_title(f'{noise}% noise',pad=4)
    colorbar(fig,artist,fig.add_subplot(gs[0,4]))
    fig.suptitle(f'{NAME[model]}: anchored {LABEL[tail].lower()} tail, $N=1024$',y=.98,fontsize=10)
    save(fig,f'{model}_main_heatmaps',cs,'heatmap',dict(color_limits=list(lim)))

def ylim_snap(cs):
    vals=[c['snapshots'][t] for c in cs for t in SNAPSHOTS]
    lo=min(float(v.min()) for v in vals);hi=max(float(v.max()) for v in vals);pad=.07*(hi-lo)
    return lo-pad,hi+pad

def style_axis(ax,model,ylim):
    L=CONFIG[model]['L'];ax.set_xlim(-L/2,L/2);ax.set_ylim(*ylim)
    ax.set_xticks([-L/2,0,L/2]);ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.set_xlabel('$y=x-vt$',labelpad=2)
    ax.grid(axis='y',alpha=.12,lw=.4)

def curve(ax,c,t,label,color,ls='-',lw=1.05,zorder=2):
    ax.plot(c['x'],c['snapshots'][t],label=label,color=color,ls=ls,lw=lw,zorder=zorder)

def main_lines(model,cases):
    cs=[table(cases,'reference'),table(cases,'zero',0,'etdrk4'),table(cases,'linear_anchor'),table(cases,SPECIAL[model])]
    ylim=ylim_snap(cs)
    fig,axes=plt.subplots(1,3,figsize=(7.1,1.85),sharey=True)
    fig.subplots_adjust(left=.075,right=.985,bottom=.24,top=.78,wspace=.17)
    for i,(ax,t) in enumerate(zip(axes,SNAPSHOTS)):
        curve(ax,cs[0],t,'Reference','black',lw=1.35,zorder=1)
        curve(ax,cs[1],t,'Zero / Galerkin','black',ls=(0,(1,1.4)),lw=1.05,zorder=2)
        curve(ax,cs[2],t,'Linear','#0055A4',lw=1.1,zorder=3)
        curve(ax,cs[3],t,LABEL[SPECIAL[model]],'#C71F2D',lw=1.05,zorder=4)
        style_axis(ax,model,ylim);ax.set_title(f'$t={t:g}$',pad=3)
        if i==0:ax.set_ylabel('$u$')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,frameon=False,loc='upper center',bbox_to_anchor=(.53,1.035),columnspacing=1.5,handlelength=2.1)
    save(fig,f'{model}_main_profiles',cs,'snapshots',dict(times=list(SNAPSHOTS),noise_percent=0,y_limits=list(ylim),method='Fourier–Galerkin / ETDRK4',N=1024))

def zero_lines(model,cases):
    cs=[table(cases,'reference')]+[table(cases,'zero',0,m) for m in ('etdrk4','ssp_weno5','ssp_godunov')]
    ylim=ylim_snap(cs)
    fig,axes=plt.subplots(1,3,figsize=(7.1,1.95),sharey=True)
    fig.subplots_adjust(left=.075,right=.985,bottom=.25,top=.72,wspace=.17)
    labels=['Reference ($N=1024$)','Galerkin ($N=1024$)','WENO5 ($N=4096$)','Godunov ($N=4096$)']
    colors=['black','black','#0055A4','#C71F2D']
    styles=['-',(0,(1,1.4)),'-','-']
    for i,(ax,t) in enumerate(zip(axes,SNAPSHOTS)):
        for c,label,color,ls in zip(cs,labels,colors,styles):
            curve(ax,c,t,label,color,ls=ls,lw=1.05)
        style_axis(ax,model,ylim);ax.set_title(f'$t={t:g}$',pad=3)
        if i==0:ax.set_ylabel('$u$')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(.54,1.035),columnspacing=2,handlelength=2.2,fontsize=8)
    save(fig,f'{model}_zero_profiles',cs,'zero-tail method snapshots',dict(times=list(SNAPSHOTS),noise_percent=0,y_limits=list(ylim)))

def appendix_heats(model,cases):
    other=SPECIAL[model] if MAIN[model]=='linear_anchor' else 'linear_anchor'
    upper=[table(cases,other,n) for n in NOISE]
    lower=[table(cases,'reference')]+[table(cases,'zero',0,m) for m in ('etdrk4','ssp_weno5','ssp_godunov')]
    fig=plt.figure(figsize=(7.1,3.4));gs=fig.add_gridspec(2,5,width_ratios=[1,1,1,1,.055],left=.075,right=.935,bottom=.145,top=.91,wspace=.14,hspace=.55)
    lims=[]
    for r,cs in enumerate((upper,lower)):
        lim=ranges(cs);lims.append(list(lim))
        for i,c in enumerate(cs):
            ax=fig.add_subplot(gs[r,i]);artist=heat(ax,c,lim,show_y=i==0,show_x=r==1)
            if r==0:title=f'{LABEL[other]}, {NOISE[i]}%'
            else:title=['Reference','Zero / Galerkin','Zero / WENO5','Zero / Godunov'][i]
            title+=f'\n$N={len(c["x"])}$'
            if model=='whitham' and r==0 and i==3:title+=' *'
            ax.set_title(title,pad=3,fontsize=8.4)
        colorbar(fig,artist,fig.add_subplot(gs[r,4]))
    if model=='whitham':fig.text(.54,.012,'* 40% saturation: unresolved finite-grid trajectory.',ha='center',fontsize=6.8,color='#C71F2D')
    save(fig,f'{model}_appendix_heatmaps',upper+lower,'heatmap',dict(color_limits_by_row=lims,
         note='Top: alternative nonzero tail at all four training-noise levels. Bottom: full-symbol reference and three zero-tail discretizations, clean training only. Whitham saturation 40% is unresolved.'))

def appendix_lines(model,cases):
    ref=table(cases,'reference');cs=[ref]+[table(cases,tail,n) for n in (10,20,40) for tail in ('linear_anchor',SPECIAL[model])]
    ylim=ylim_snap(cs)
    fig,axes=plt.subplots(3,3,figsize=(7.1,3.7),sharex=True,sharey=True)
    fig.subplots_adjust(left=.085,right=.985,bottom=.13,top=.89,wspace=.17,hspace=.40)
    for r,n in enumerate((10,20,40)):
        lin=table(cases,'linear_anchor',n);special=table(cases,SPECIAL[model],n)
        for j,t in enumerate(SNAPSHOTS):
            ax=axes[r,j]
            curve(ax,ref,t,'Reference','black',lw=1.3,zorder=1)
            curve(ax,lin,t,'Linear','#0055A4',zorder=2)
            curve(ax,special,t,LABEL[SPECIAL[model]],'#C71F2D',zorder=3)
            style_axis(ax,model,ylim)
            if r<2:ax.set_xlabel('')
            if j==0:ax.set_ylabel(f'{n}% noise'+('*' if model=='whitham' and n==40 else '')+'\n$u$',labelpad=5)
            if r==0:ax.set_title(f'$t={t:g}$',pad=3)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.54,1.01),columnspacing=2,handlelength=2.4)
    if model=='whitham':fig.text(.54,.012,'* 40% saturation: unresolved finite-grid trajectory.',ha='center',fontsize=6.8,color='#C71F2D')
    save(fig,f'{model}_appendix_profiles',cs,'snapshots',dict(times=list(SNAPSHOTS),noise_percent=[10,20,40],y_limits=list(ylim),
          note='No noisy zero-tail data are plotted. The 40% Whitham saturation curve is an unresolved finite-grid trajectory.'))

def main(selected=None):
    selected=selected or MODELS
    for model in selected:
        assert model in MODELS
        subset=INDEX_DF[INDEX_DF.model==model];assert len(subset)==12
        cases={}
        for _,row in subset.iterrows():
            cases[(row['tail'],int(row.noise),row.method)]=load(row)
            print('Loaded',row['case'],flush=True)
        main_heats(model,cases);main_lines(model,cases);appendix_heats(model,cases);appendix_lines(model,cases);zero_lines(model,cases)
        del cases;gc.collect()
        print('Finished five figure groups:',model,flush=True)
        (ROOT/'data/figure_sources.json').write_text(json.dumps(PROVENANCE,ensure_ascii=False,indent=2))
    PROVENANCE['script_sha256']=sha(Path(__file__))
    PROVENANCE['completed_models']=selected
    (ROOT/'data/figure_sources.json').write_text(json.dumps(PROVENANCE,ensure_ascii=False,indent=2))
    print('DONE',len(PROVENANCE['figures']),'figure groups; sources',len(PROVENANCE['cases']),flush=True)
if __name__=='__main__':main()
