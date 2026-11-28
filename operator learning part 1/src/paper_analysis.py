"""Recompute paper tables from saved states, never from archived result tables."""
import json
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.signal import resample
from runtime import config, output_root, source_root
from study_analysis import alignment_batch
from native_invariants import native_values, labels, whitham_waveform_metrics
from invariants import own_hamiltonian

EXTRAS=['NONCONSERVED_max','NONCONSERVED_min','NONCONSERVED_TV','NONCONSERVED_grad_L2_squared']
KEY_TIMES=np.array([0,.1,.2,.5,1,2,5,10,20,50,100,200,500,1000.])

def key_indices(t):
    return np.flatnonzero(np.any(np.isclose(t[:,None],KEY_TIMES,atol=1e-10),axis=1)|np.isclose(t%10,0,atol=1e-10))

def align_times(a,b):
    idx=np.minimum(np.searchsorted(b,a),len(b)-1)
    for j in range(len(idx)):
        choices=[q for q in (idx[j]-1,idx[j],idx[j]+1) if 0<=q<len(b)]
        idx[j]=min(choices,key=lambda q:abs(b[q]-a[j]))
    if not np.allclose(b[idx],a,rtol=0,atol=2e-8):raise ValueError('No saved same-time states; interpolation is forbidden.')
    return idx

def reference_name(model):return f'{model}__reference__n0__reference__etdrk4__N1024__space'

@lru_cache(maxsize=2)
def load_case(name):
    folder=source_root()/'results/trajectories'/name
    if not (folder/'completed.json').exists():raise FileNotFoundError('Incomplete trajectory: '+name)
    c=json.loads((folder/'config.json').read_text());tt=[];uu=[]
    for file in sorted(folder.glob('segment_*.npz')):
        with np.load(file,allow_pickle=False) as z:t=z['t'].copy();u=z['u'].copy()
        if tt:
            if t[0]!=tt[-1][-1] or not np.allclose(u[0],uu[-1][-1],rtol=2e-12,atol=2e-12):
                raise ValueError('Inconsistent segment boundary: '+str(file))
            t,u=t[1:],u[1:]
        tt.append(t);uu.append(u)
    t=np.concatenate(tt);u=np.concatenate(uu)
    if t[0]!=0 or abs(t[-1]-c['T'])>1e-9 or not np.all(np.diff(t)>0) or not np.isfinite(u).all():
        raise ValueError('Invalid/incomplete saved states: '+name)
    with np.load(folder/'operator.npz',allow_pickle=False) as z:base={q:z[q].copy() for q in z.files}
    return dict(**base,t=t,u=u,config=c)

@lru_cache(maxsize=8)
def native_case(name):
    z=load_case(name);c=z['config'];model=c['model'];L=config('models.json')[model]['L']
    ii=key_indices(z['t']);U=z['u'][ii]
    values=np.concatenate([native_values(U[j:j+4],L,model,pad=8) for j in range(0,len(U),4)])
    result={'time':z['t'][ii]}
    result.update({key:values[:,j] for j,key in enumerate(labels(model))})
    if model=='whitham':
        extra=whitham_waveform_metrics(U,L)
        result.update({key:extra[:,j] for j,key in enumerate(EXTRAS)})
    return result

def diagnostics(name):
    z=load_case(name);c=z['config'];model=c['model'];L=config('models.json')[model]['L']
    ref=load_case(reference_name(model));t,U=z['t'],z['u'];N=U.shape[1]
    R=resample(ref['u'][align_times(t,ref['t'])],N,axis=-1)
    if c.get('representation')=='cell_average':
        R=np.fft.irfft(np.fft.rfft(R,axis=-1)*np.sinc(z['k']*L/N/(2*np.pi)),n=N,axis=-1)
    raw=np.linalg.norm(U-R,axis=-1)/np.linalg.norm(R,axis=-1)
    aligned,shift=alignment_batch(U,R,L)
    M=L*U.mean(-1);P=L*(U*U/2).mean(-1);H=own_hamiltonian(U,L,z['f'])
    folder=output_root()/'results/diagnostics'/name;folder.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(dict(time=t,M=M,P=P,H_operator=H,relative_L2=raw,aligned_relative_L2=aligned,common_alignment_shift=shift)).to_csv(folder/'dense.csv',index=False)
    native=native_case(name);pd.DataFrame(native).to_csv(folder/'native_invariants.csv',index=False)
    context={k:c[k] for k in ('model','tail','noise','variant','method','N','level')}
    invariants=[]
    for quantity,v in native.items():
        if quantity=='time':continue
        drift=np.abs(v-v[0]);j=int(np.argmax(drift));scale=max(abs(v[0]),1e-14)
        invariants.append(dict(**context,case=name,quantity=quantity,T=float(t[-1]),I0=float(v[0]),I_T=float(v[-1]),
            max_sampled_relative_drift_pct=float(100*drift[j]/scale),time_of_max_sampled_drift=float(native['time'][j]),
            n_native_samples=len(v),is_native_conserved_quantity=quantity not in EXTRAS,
            formal_high_order_on_rough_zero=(c['tail']=='zero' and quantity not in ('K0','K1','M','P'))))
    dense=[]
    for quantity,v in (('M',M),('P',P),('H_operator',H)):
        dense.append(dict(**context,case=name,quantity=quantity,I0=float(v[0]),I_T=float(v[-1]),
            final_signed_change_pct=float(100*(v[-1]-v[0])/max(abs(v[0]),1e-14)),
            max_dense_relative_drift_pct=float(100*np.max(abs(v-v[0]))/max(abs(v[0]),1e-14)),n_dense_states=len(v)))
    summary=dict(**context,case=name,T=float(t[-1]),raw_L2_pct=float(100*raw[-1]),aligned_L2_pct=float(100*aligned[-1]),
        common_wrapped_shift=float(shift[-1]),P_change_pct=float(100*(P[-1]/P[0]-1)),n_saved_frames=len(t))
    (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('ANALYZED',name,flush=True)
    return summary,invariants,dense

def comparison(pair):
    a,b=load_case(pair['case']),load_case(pair['comparison_case'])
    common=a['t'][a['t']<=min(a['t'][-1],b['t'][-1])+1e-10]
    U0=a['u'][align_times(common,a['t'])];V0=b['u'][align_times(common,b['t'])]
    N,Nf=U0.shape[1],V0.shape[1];target=max(N,Nf)
    L=float(b['x'][-1]-b['x'][0]+b['x'][1]-b['x'][0]);k=2*np.pi*np.fft.rfftfreq(target,L/target)
    U=resample(U0,target,axis=-1);V=resample(V0,target,axis=-1)
    if a['config'].get('representation')==b['config'].get('representation')=='cell_average':
        def transfer(W,n):
            if n==target:return W
            supported=np.arange(len(k))<=n//2;ratio=np.zeros_like(k)
            ratio[supported]=np.sinc(k[supported]*L/target/(2*np.pi))/np.sinc(k[supported]*L/n/(2*np.pi))
            return np.fft.irfft(np.fft.rfft(W,axis=-1)*ratio,n=target,axis=-1)
        U=transfer(U,N);V=transfer(V,Nf)
    error=np.linalg.norm(U-V,axis=-1)/np.linalg.norm(V,axis=-1)
    row=dict(pair,max_relative_L2=float(error.max()),error_pct=float(100*error.max()),
        final_relative_L2=float(error[-1]),T=float(common[-1]),coarse_N=N,fine_N=Nf,field_pass_0p1pct=bool(error.max()<.001))
    # Integral comparison uses each run's own Fourier interpolant, not the common field grid.
    ia,ib=native_case(pair['case']),native_case(pair['comparison_case'])
    ts=np.intersect1d(ia['time'],ib['time']);ja=np.searchsorted(ia['time'],ts);jb=np.searchsorted(ib['time'],ts)
    native=[]
    for q in ia:
        if q=='time':continue
        scale=abs(float(ib[q][0]));d=abs(ia[q][ja]-ib[q][jb]);value=float(d.max()/scale) if scale else None
        native.append(dict(pair,quantity=q,common_checkpoint_count=len(ts),common_initial_abs_scale=scale,
            max_checkpoint_common_initial_normalized_difference=value,
            difference_pct=None if value is None else 100*value,
            is_conserved_quantity=q not in EXTRAS,checkpoint_numeric_agreement_0p1pct=None if value is None else value<.001))
    return row,native

def write_rows(name,rows):
    path=output_root()/'results/tables'/name
    path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(path,index=False)

def main(names,smoke=False):
    mapping=config('paper_map.json');selected=set(names)
    summaries=[];integrals=[];dense=[];pending=[]
    for name in names:
        try:
            s,i,d=diagnostics(name);summaries.append(s);integrals.extend(i);dense.extend(d)
        except FileNotFoundError as e:pending.append(dict(case=name,status='missing',reason=str(e)))
    by_name={r['case']:r for r in summaries}
    baseline=[r for r in integrals if r['case'] in mapping['displayed_cases']]
    write_rows('all_case_summary.csv',summaries)
    write_rows('baseline_invariants_long.csv',baseline)
    write_rows('baseline_actual_operator_quantities.csv',[r for r in dense if r['case'] in mapping['displayed_cases']])
    for model,table in zip(('kdv','bo','ilw','whitham'),(2,3,4,5)):
        part=pd.DataFrame([r for r in baseline if r['model']==model])
        if len(part):
            part.pivot(index=['case','tail','noise','method','N'],columns='quantity',values='max_sampled_relative_drift_pct').to_csv(output_root()/f'results/tables/table{table}_{model}_invariants_pct.csv')
    write_rows('table6_field_errors_pct.csv',[r for r in summaries if r['case'] in mapping['displayed_cases'] and r['tail'] not in ('zero','reference')])
    field=[];native=[]
    if not smoke:
        for pair in mapping['comparisons']:
            if not {pair['case'],pair['comparison_case']}<=selected:continue
            try:
                f,n=comparison(pair);field.append(f);native.extend(n)
            except FileNotFoundError as e:pending.append(dict(**pair,status='missing',reason=str(e)))
    write_rows('convergence_summary.csv',field)
    write_rows('native_invariant_convergence_summary.csv',native)
    lookup={(p['case'],p['comparison_case']):p for p in field}
    write_rows('table7_refinement.csv',[lookup.get((p['case'],p['comparison_case']),dict(p,status='not_computed_in_this_selection')) for p in mapping['table7']])
    for key,filename in (('ablations','table8_ablations.csv'),('additional_ablations','additional_ablations.csv')):
        rows=[]
        for request in mapping[key]:
            source=request['source_case'];result=by_name.get(source)
            row=dict(request,status='unavailable_by_design' if not source else 'not_computed_in_this_selection')
            if result:
                row.update(status='computed',T=result['T'],raw_L2_pct=result['raw_L2_pct'],aligned_L2_pct=result['aligned_L2_pct'])
            rows.append(row)
        write_rows(filename,rows)
    write_rows('pending.csv',pending)
    meta=dict(smoke=smoke,selected_cases=len(names),computed_cases=len(summaries),computed_comparisons=len(field),
        missing_cases_or_pairs=len(pending),source=str(source_root()),paper_horizon=1000,
        note='Smoke outputs are T=0.5 checks, never paper results. Missing/unselected rows are explicit.')
    (output_root()/'results/tables/analysis_scope.json').write_text(json.dumps(meta,indent=2)+'\n')
