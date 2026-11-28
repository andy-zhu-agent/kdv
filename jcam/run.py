"""Steady periodic Euler / Whitham / KdV reproduction, without saved solutions."""
from pathlib import Path
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ.setdefault(key,'1')
import argparse,sys,json,hashlib,gc,time,csv
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'code'))
import numpy as np
from numerics import CosineWave,cnoidal
from tfe import TravelingWaveTFE
from checks import physical_check,check as oversampled_check
CONFIG=json.loads((HERE/'data/cases.json').read_text())
CASES={2.:[.131,.266,.4],1.:[.204,.412,.62],.5:[.192,.3852,.5799]}

def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)

def checked_output(output):
    output.mkdir(parents=True,exist_ok=True)
    identity=hashlib.sha256()
    for p in [HERE/'run.py',*sorted((HERE/'code').glob('*.py')),HERE/'data/cases.json']:
        identity.update(p.name.encode());identity.update(p.read_bytes())
    tag=output/'implementation.sha256'
    value=identity.hexdigest()
    if tag.exists() and tag.read_text()!=value:
        raise RuntimeError('Code/configuration changed: use a new --output directory.')
    tag.write_text(value)
    for sub in ['profiles','branches']:(output/sub).mkdir(exist_ok=True)

def reduced(output,branches=False):
    rows=[]
    for fig,k in [(1,2.),(2,1.),(3,.5)]:
        for model in ['kdv','whitham']:
            top=max(CASES[k])
            if branches:
                paper=np.genfromtxt(HERE/f'data/published/fig{fig}a_{model}.csv',delimiter=',',names=True)
                top=max(top,float(max(paper['y'])))
            heights=np.unique(np.r_[np.linspace(.005,top,101),CASES[k]])
            N=CONFIG['reduced_N'];solver=CosineWave(k,model,N);guess=None;branch=[]
            for H in heights:
                r=solver.solve(float(H),guess);res=solver.oversampled_residual(r)
                # Refinement for the steep Whitham branch endpoints uses the
                # same cosine/Newton equations, never a replacement model.
                while (not r['success'] or res>1e-7) and N<2048:
                    N=1024 if N<1024 else 1536 if N<1536 else 2048
                    solver=CosineWave(k,model,N)
                    guess=np.r_[np.cos(solver.theta[:,None]*np.arange(len(r['raw_coeff'])))@r['raw_coeff'],r['raw_c']]
                    r=solver.solve(float(H),guess);res=solver.oversampled_residual(r)
                ok=bool(r['success'] and res<1e-7)
                row=dict(k=k,H=float(H),model=model,c=float(r['c']),raw_c=float(r['raw_c']),raw_mean=float(r['raw_mean']),N=N,oversampled_residual=res,accepted=ok)
                if model=='kdv':
                    row['cnoidal_speed_difference']=abs(float(r['c'])-cnoidal(k,float(H))['c'])
                    if row['cnoidal_speed_difference']>1e-8:raise RuntimeError('Independent KdV speed check failed')
                branch.append(row)
                if not ok:
                    write_csv(output/f'branches/{model}_k{k:g}.csv',branch)
                    raise RuntimeError(f'Reduced branch failed at k={k}, H={H}; failure recorded.')
                guess=r['z']
                if H in CASES[k]:
                    np.savez_compressed(output/f'profiles/{model}_k{k:g}_H{H:g}.npz',
                        coeff=r['coeff'],raw_coeff=r['raw_coeff'],c=r['c'],raw_c=r['raw_c'],raw_mean=r['raw_mean'],k=k,H=H,accepted=ok)
                    rows.append(row);print('REDUCED',model,k,float(H),float(r['c']),flush=True)
            write_csv(output/f'branches/{model}_k{k:g}.csv',branch)
    write_csv(output/'reduced_checks.csv',rows)

def epsilon(family,H):
    scale=family['amplitude_scale']
    if family['amplitude_gauge']=='half_height':return H/(2*scale)
    return (H/2)/np.sqrt(scale*scale+(H/2)**2)

def accept(t,r,k,H,oversample=False):
    weak=t.residuals(r);strong=physical_check(k,r['eta'],r['U'],r['c'])
    thresholds=CONFIG['thresholds']
    ok=all(strong[key]<thresholds[key] for key in ['kinematic_inf','bernoulli_Q0_inf','bottom_inf','physical_laplace_inf'])
    ok=bool(ok and weak['weak_laplace_mass_scaled_inf']<thresholds['weak_laplace_mass_scaled_inf'] and abs(strong['height']-H)<thresholds['height_abs'])
    record=dict(k=k,H=H,c=float(r['c']),accepted=ok,weak=weak,physical=strong)
    if oversample:
        over=oversampled_check(k,r['eta'],r['U'],r['c'],nx=2*t.nx,p=max(44,t.p+8))
        record['oversampled']=over
        ok=bool(ok and all(over[key]<thresholds[key] for key in ['kinematic_inf','bernoulli_Q0_inf','bottom_inf','physical_laplace_inf']))
        record['accepted']=ok
    return record

def euler(output,family_id='all',branches=False):
    families=CONFIG['families'] if family_id=='all' else [f for f in CONFIG['families'] if f['id']==family_id]
    for f in families:
        start=time.monotonic()
        print('TFE START',f['id'],'order',f['order'],'nx',f['nx'],'p',f['p'],flush=True)
        t=TravelingWaveTFE(f['k'],order=f['order'],nx=f['nx'],p=f['p'],elements=3,
                          gauge='zero_bernoulli',amplitude_scale=f['amplitude_scale'],amplitude_gauge=f['amplitude_gauge']).build(verbose=True)
        audit=[]
        for H in f['heights']:
            r=t.evaluate(epsilon(f,H));check=accept(t,r,f['k'],H,oversample=True)
            check['settings']=f;check['elapsed_seconds']=time.monotonic()-start
            # Explicit truncation comparison for the repaired high-amplitude case.
            if f['id']=='k1_large':
                previous=t.evaluate(epsilon(f,H),f['order']-128)
                check['previous_order_eta_inf']=float(max(abs(r['eta']-previous['eta'])))
                check['previous_order_speed_abs']=float(abs(r['c']-previous['c']))
                check['accepted']=bool(check['accepted'] and check['previous_order_eta_inf']<1e-9 and check['previous_order_speed_abs']<1e-10)
            path=output/f'profiles/euler_k{f["k"]:g}_H{H:g}'
            np.savez_compressed(Path(str(path)+'.npz'),**r,k=f['k'],accepted=check['accepted'])
            Path(str(path)+'.json').write_text(json.dumps(check,indent=2))
            audit.append(check)
            if not check['accepted']:raise RuntimeError(f'Euler residual checks failed for {f["id"]}, H={H}')
            print('TFE ACCEPTED',f['id'],H,r['c'],flush=True)
        if branches and f['branch']:
            branch=[]
            for H in np.linspace(.001,max(f['heights']),151):
                r=t.evaluate(epsilon(f,float(H)));v=accept(t,r,f['k'],float(H))
                branch.append(dict(H=float(H),c=float(r['c']),accepted=v['accepted'],physical_laplace_inf=v['physical']['physical_laplace_inf']))
            write_csv(output/f'branches/euler_k{f["k"]:g}.csv',branch)
            if not all(v['accepted'] for v in branch):raise RuntimeError('Euler branch contains failed checks; see CSV.')
        (output/f'euler_{f["id"]}_checks.json').write_text(json.dumps(audit,indent=2))
        del t;gc.collect()

def smoke(output):
    records=[]
    for model in ['kdv','whitham']:
        solver=CosineWave(1.,model,64);r=solver.solve(.1)
        assert r['success'] and solver.oversampled_residual(r)<1e-8
        if model=='kdv':assert abs(r['c']-cnoidal(1.,.1)['c'])<1e-10
        records.append(dict(model=model,c=float(r['c']),residual=solver.oversampled_residual(r)))
    for gauge in ['half_height','euler_half_height']:
        t=TravelingWaveTFE(1.,order=24,nx=128,p=16,elements=3,gauge='zero_bernoulli',amplitude_scale=.1,amplitude_gauge=gauge).build()
        f={'amplitude_scale':.1,'amplitude_gauge':gauge};r=t.evaluate(epsilon(f,.1))
        check=accept(t,r,1.,.1)
        assert check['accepted'],check
        records.append(dict(gauge=gauge,**check))
    (output/'smoke_checks.json').write_text(json.dumps(records,indent=2));print('Smoke checks passed; this is not the nine-case full run.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['smoke','reduced','euler','all','plot','analyze','check-data'])
    p.add_argument('--family',choices=['all']+[f['id'] for f in CONFIG['families']],default='all')
    p.add_argument('--branches',action='store_true',help='Also compute the full published branch domains')
    p.add_argument('--output',type=Path,default=HERE/'outputs')
    a=p.parse_args()
    for name,h in json.loads((HERE/'data_manifest.json').read_text()).items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=h:raise RuntimeError('Core data changed: '+name)
    if a.mode=='check-data':print('Core data hashes match.');return
    checked_output(a.output)
    if a.mode=='smoke':smoke(a.output)
    if a.mode in ['all','reduced']:reduced(a.output,a.branches)
    if a.mode in ['all','euler']:euler(a.output,a.family,a.branches)
    if a.mode in ['all','analyze','plot']:
        from figures import analyze,plot
        analyze(a.output)
        if a.mode in ['all','plot']:plot(a.output)
if __name__=='__main__':main()
