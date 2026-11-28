"""Optional original-scan overlays; no image or PDF is bundled with the code."""
from pathlib import Path
import json,csv,os,tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'wave_reproduction_mpl'))
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon,Rectangle
from scipy.interpolate import PchipInterpolator
ROOT=Path(__file__).resolve().parents[1]
OUT=None
IM=None
AXES=json.loads((ROOT/'data/calibration/axes.json').read_text())
FRAMES=list(csv.DictReader((ROOT/'data/calibration/frame_measurements.csv').open()))
BLUE='#0072B2';PURPLE='#B23091';GREEN='#009E73';RED='#D55E00'
SCENARIOS={'central':'Central extracted input','upper':'Upper initial bound (97.5% conditional percentile)','lower':'Lower initial bound (2.5% conditional percentile)'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.unicode_minus':False})
def read(p):return np.genfromtxt(ROOT/p,delimiter=',',names=True,dtype=None,encoding=None)


def pos(key,q,u):
    p=AXES[key];return np.c_[q,u]@np.array(p['forward_matrix_q_eta_to_pixel']).T+p['origin_pixel']


def backdrop(ax):ax.imshow(IM,cmap='gray',vmin=0,vmax=255,extent=(-.5,1395.5,1799.5,-.5),interpolation='nearest',zorder=0)


def key_for(side,s):return f'experimental_{s}' if side=='left' else 'author_input_0' if s==0 else f'author_viscous_{s}'


def clip_panel(ax,key):
    pp=AXES[key];base=pp['origin_pixel'][1];ymin=base-(260 if pp['station']==0 else 335);ymax=base+35
    fs=[z for z in FRAMES if z['panel']==key];fs.sort(key=lambda z:float(z['q']))
    def edge(f,y):return float(f['intercept'])+float(f['shear'])*y
    xy=[(edge(fs[0],ymin)+.6,ymin),(edge(fs[1],ymin)-.6,ymin),(edge(fs[1],ymax)-.6,ymax),(edge(fs[0],ymax)+.6,ymax)]
    patch=Polygon(xy,closed=True,transform=ax.transData,facecolor='none',edgecolor='none');ax.add_patch(patch);return patch


def layer(ax,side,s,scenario,N):
    key=key_for(side,s);clip=clip_panel(ax,key)
    if side=='right':
        reference_key='experimental_0_signed_window' if s==0 else f'experimental_{s}'
        a=read(f'data/trace/{reference_key}.csv');q=a['q'];u=a['eta_over_d'];points=pos(key,q,u)
        line,=ax.plot(*points.T,c=GREEN,lw=.8,alpha=.92,zorder=3);line.set_clip_path(clip)
    for model,color,style in [('viscous',BLUE,'-')]+([('inviscid',PURPLE,'--')] if side=='right' and s>0 else []):
        z=load_result(side,scenario,model,N);row=[0,180,400].index(s)
        q=np.linspace(-21,51,5001)
        if s==0:
            source=read(f'data/initial/{side}_{scenario}.csv');u=PchipInterpolator(source['q'],source['eta_over_d'],extrapolate=False)(q)
        else:u=PchipInterpolator(z['q'],z['u'][row],extrapolate=False)(q)
        xy=pos(key,q,u);line,=ax.plot(*xy.T,c=color,ls=style,lw=1.05,zorder=5);line.set_clip_path(clip)
        if s==0 or N==240:
            keep=(z['q']>-20)&(z['q']<50);xy=pos(key,z['q'][keep],z['u'][row,keep])
            dots=ax.scatter(*xy.T,s=3 if N==3840 else 9,c=color,marker='o',linewidths=0,zorder=6);dots.set_clip_path(clip)


def overview(scenario,N):
    fig=plt.figure(figsize=(10.6,13.8));ax=fig.add_axes([.035,.105,.93,.80]);backdrop(ax)
    for side in ['left','right']:
        for s in [0,180,400]:layer(ax,side,s,scenario,N)
    ax.set_xlim(265,1215);ax.set_ylim(1395,183);ax.set_aspect('equal');ax.axis('off')
    fig.text(.5,.973,'Lee (1980), Figure 6: '+SCENARIOS[scenario],ha='center',fontsize=15 if scenario=='central' else 12.5,weight='bold')
    fig.text(.5,.948,f'Original scan retained | LEFT: complete signed input | RIGHT: previous results unchanged | N = {N}',ha='center',fontsize=10)
    fig.text(.5,.927,'Left includes the measured negative tail. Right retains its previous truncated input and viscous / inviscid solutions.',ha='center',fontsize=9)
    handles=[Line2D([0],[0],color='black',lw=1,label='Black: unchanged published curves'),Line2D([0],[0],color=BLUE,lw=1.5,label='Blue: our viscous solution'),Line2D([0],[0],color=PURPLE,ls='--',lw=1.5,label='Magenta dashed: our inviscid solution'),Line2D([0],[0],color=GREEN,lw=1.5,label='Green on right: digitized 1974 experiment')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.055),ncol=2,frameon=False,fontsize=10)
    fig.text(.5,.093,'Original black: left = measured; right = solid viscous / dashed inviscid.',ha='center',fontsize=9)
    fig.text(.5,.043,'Top row: prescribed initial curves; dots show actual computational samples. Lower rows: computed propagation.',ha='center',fontsize=9)
    fig.text(.5,.026,('Same printed stencil, refined grid; not the paper 240-point grid.' if N==3840 else 'Paper nominal grid: 240 points, delta-xi = 0.1, delta-tau = 0.00025. Startup/boundary are disclosed assumptions.'),ha='center',fontsize=9)
    fig.text(.5,.010,'Upper/lower labels refer to INITIAL curves only. Their evolved solutions are not a downstream 95% band.',ha='center',fontsize=9,color='#8B3200')
    return fig


def left_grid():
    fig,axs=plt.subplots(3,3,figsize=(15,12.5))
    titles=['Central signed input','Upper signed input (97.5%)','Lower signed input (2.5%)']
    for col,scenario in enumerate(['central','upper','lower']):
        for row,s in enumerate([0,180,400]):
            ax=axs[row,col];backdrop(ax);layer(ax,'left',s,scenario,3840)
            ax.set_xlim(276,756);ax.set_ylim({0:(574,267),180:(911,565),400:(1275,904)}[s]);ax.set_aspect('equal');ax.axis('off')
            if row==2:
                # The source shares this boundary with the right column's -20
                # label. In an isolated LEFT panel that label is misleading.
                # Cover only the adjacent-panel text, leaving all curve ink intact.
                ax.add_patch(Rectangle((728,1256),32,24,facecolor='white',edgecolor='none',zorder=9))
                xp=pos('experimental_400',[50],[0])[0,0]
                ax.text(xp,1269,'50',fontsize=10,ha='center',va='center',zorder=10,clip_on=False)
            if row==0:ax.set_title(titles[col],fontsize=13,pad=9,weight='bold')
    fig.suptitle('Figure 6 LEFT: full signed experimental input, including the negative tail',fontsize=17,weight='bold',y=.98)
    fig.text(.5,.946,'Rows: initial station, 180d, 400d | Columns: central / upper / lower initial conditions | N = 3840',ha='center',fontsize=11)
    fig.legend(handles=[Line2D([0],[0],color='black',label='Original black: 1974 measured profile'),Line2D([0],[0],color=BLUE,label='Blue: our signed-input viscous solution')],loc='lower center',bbox_to_anchor=(.5,.035),ncol=2,frameon=False,fontsize=11)
    fig.text(.5,.021,'Original scan background; isolated left panels label the shared right edge as q = 50. No phase shifts or amplitude fitting.',ha='center',fontsize=10)
    fig.text(.5,.005,'Upper/lower refer to pointwise conditional INITIAL percentiles; evolved curves are not downstream confidence bounds.',ha='center',fontsize=10,color='#8B3200')
    fig.subplots_adjust(left=.02,right=.99,bottom=.09,top=.905,hspace=.12,wspace=.08)
    fig.savefig(OUT/'figures/left_signed_3x3.pdf');fig.savefig(OUT/'figures/left_signed_3x3.png',dpi=160);plt.close(fig)


def load_result(side,scenario,model,N):
    return np.load(OUT/f'results/{side}_{scenario}_{model}_N{N}.npz')

def clean_figures(N):
    for side in ['left','right']:
        fig,axs=plt.subplots(3,3,figsize=(13,10),sharex=True)
        for col,scenario in enumerate(['central','upper','lower']):
            for row,s in enumerate([0,180,400]):
                ax=axs[row,col]
                key='experimental_0_signed_window' if s==0 else f'experimental_{s}'
                a=read(f'data/trace/{key}.csv')
                ax.plot(a['q'],a['eta_over_d'],'k-',lw=1,label='1974 experiment')
                for model,color,ls in [('viscous',BLUE,'-')]+([('inviscid',PURPLE,'--')] if side=='right' and s else []):
                    z=load_result(side,scenario,model,N)
                    ax.plot(z['q'],z['u'][row],color=color,ls=ls,lw=1,label='Our '+model)
                if side=='right':
                    names=['author_input_0'] if s==0 else [f'author_viscous_{s}',f'author_inviscid_{s}']
                    for key in names:
                        a=read(f'data/trace/{key}.csv');ax.plot(a['q'],a['eta_over_d'],color='.5',ls=':',lw=.8)
                ax.set(xlim=(-20,50),ylim=(-.01,.08),title=f'{scenario}, {s}d')
                if col==0:ax.set_ylabel('eta / d')
                if row==2:ax.set_xlabel('q')
        handles,labels=axs[1,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False)
        fig.suptitle(side.upper()+': '+('signed measured input' if side=='left' else 'author-figure positive input'))
        fig.tight_layout(rect=(0,.04,1,.96))
        fig.savefig(OUT/f'figures/{side}_3x3_clean.png',dpi=180)
        fig.savefig(OUT/f'figures/{side}_3x3_clean.pdf');plt.close(fig)

def main(output,N=3840,paper=None,background=None):
    global OUT,IM
    OUT=Path(output);(OUT/'figures').mkdir(parents=True,exist_ok=True)
    if paper:
        import pypdfium2 as pdfium
        doc=pdfium.PdfDocument(paper)
        IM=np.array(doc[55].render(scale=4).to_pil().convert('L'))
    elif background:
        IM=np.array(Image.open(background).convert('L'))
    else:
        clean_figures(N)
        print('Clean plots written. Supply --paper PB81211047.pdf to overlay the original scan.')
        return
    if N==3840:left_grid()
    with PdfPages(OUT/'figures/figure6_three_scenarios.pdf') as pdf:
        for scenario in ['central','upper','lower']:
            fig=overview(scenario,N);pdf.savefig(fig)
            fig.savefig(OUT/f'figures/figure6_{scenario}.png',dpi=180);plt.close(fig)
    print('Original-image overlays written under',OUT/'figures')
