"""Independent, resumable four-model runs. All writes are relative to this root."""
from pathlib import Path
import json,time,sys,traceback,os
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.signal import resample
from solver import grid,integrate
from models import symbol
from study_learning import multiplier,FAMILIES
from checkpoint_provenance import guard_case,case_execution_lock,immutable_json,immutable_npz,atomic_save_npz
ROOT=Path(os.environ['OPERATOR_LEARNING_OUTPUT']).resolve()

def initial(model,N,representation='point',single=None):
 with np.load(ROOT/'data'/'initial'/f'{model}.npz') as z:
  cfg=json.loads(str(z['config']));u=resample(z['u'] if single is None else z['profiles'][single],N)
 if representation=='cell_average':
  _,k=grid(N,cfg['L']);u=np.fft.irfft(np.fft.rfft(u)*np.sinc(k*cfg['L']/N/(2*np.pi)),n=N)
 return u,cfg

def run_case(c):
 name=c['name'];out=ROOT/'results'/'trajectories'/name
 guard_case(ROOT,c,out)
 # guard_case is an ordinary function; its internal lock does not cover PDE work.
 # This separate nonblocking execution lock is held through the entire solve.
 with case_execution_lock(ROOT,c,out):
  guard_case(ROOT,c,out)  # Recheck after obtaining exclusive execution ownership.
  return _run_case_locked(c,out)

def _run_case_locked(c,out):
 name=c['name']
 immutable_json(ROOT,out/'config.json',c)
 done=out/'completed.json'
 if done.exists():return json.loads(done.read_text())
 start=time.perf_counter();u,s=initial(c['model'],c['N'],c.get('representation','point'),c.get('single'))
 N=c['N'];L=s['L'];x,k=grid(N,L);f,meta=multiplier(k,c['model'],c['noise'],c['tail'],c['variant'],ROOT)
 immutable_json(ROOT,out/'multiplier.json',meta)
 immutable_npz(out/'operator.npz',x=x,k=k,f=f)
 old=sorted(out.glob('segment_*.npz'));t0=0.;totalsteps=0
 if old:
  with np.load(old[-1]) as z:t0=float(z['t'][-1]);u=z['u'][-1].copy()
 committed_t=t0
 ends=[.5,2.,10.,20.,50.,100.]+list(np.arange(150.,c['T']+1,50.))
 ends=sorted(set([v for v in ends if t0<v<=c['T']]+[c['T']]))
 shock=None
 if c['method'].startswith('ssp_'):
  from shock_native import Integrator
  shock=Integrator(N,L,f,c['method'][4:],s['frame'])
 try:
  for end in ends:
   if end<=t0+1e-10:continue
   save=.1 if end<=.5 else .5;span=end-t0
   if shock:
    ts=t0+np.arange(round(span/save)+1)*save;states=[u.copy()];stats=[]
    for target in ts[1:]:
     stats.append(shock.advance(u,t0,float(target),cfl=c.get('cfl',.25)));states.append(u.copy());t0=float(target)
    U=np.array(states);steps=sum(r['steps'] for r in stats);totalsteps+=steps
    checks={'max_stage_number':max(r['max_stage_number'] for r in stats),'max_source_number':max(r['max_source_number'] for r in stats),'steps':steps}
   elif c['method'].startswith('etd_'):
    from etd_shock import integrate as etd_integrate
    ts,U,checks=etd_integrate(u,L,f,span,c['dt'],save,method=c['method'][4:],frame=s['frame']);ts=ts+t0
   else:
    ts,U,backend=integrate(u,L,f,span,c['dt'],save,method=c['method'],frame=s['frame'],backend='fftw');ts=ts+t0;checks={'backend':backend}
   if not np.isfinite(U).all():raise FloatingPointError('NaN/Inf in saved states')
   if np.max(abs(U))>50:raise FloatingPointError('Amplitude bound 50 triggered; not a valid result')
   u=U[-1].copy();t0=float(end)
   atomic_save_npz(out/f'segment_{end:010.3f}.npz',t=ts,u=U)
   committed_t=float(ts[-1])
   record=dict(name=name,status='running',reached=t0,seconds_this_session=time.perf_counter()-start,max=float(U.max()),minimum=float(U.min()),checks=checks)
   (out/'progress.json').write_text(json.dumps(record,indent=2))
   with (ROOT/'logs'/f'{name}.jsonl').open('a') as h:h.write(json.dumps(record)+'\n')
  result=dict(c,status='completed',reached=t0,seconds_this_session=time.perf_counter()-start,segments=len(list(out.glob('segment_*.npz'))))
  immutable_json(ROOT,done,result);print('DONE',name,round(result['seconds_this_session'],2),flush=True);return result
 except Exception as e:
  result=dict(c,status='failed',reached=committed_t,attempted_reached=t0,error=repr(e),traceback=traceback.format_exc())
  (out/'failure.json').write_text(json.dumps(result,indent=2));print('FAILED',name,repr(e),flush=True);return result
 finally:
  if shock:shock.close()

def load_case(name):
 out=ROOT/'results'/'trajectories'/name;cfg=json.loads((out/'config.json').read_text());ts=[];us=[]
 for p in sorted(out.glob('segment_*.npz')):
  with np.load(p) as z:
   start=1 if ts else 0;ts.extend(z['t'][start:]);us.extend(z['u'][start:])
 with np.load(out/'operator.npz') as z:base={q:z[q] for q in z.files}
 return dict(**base,t=np.array(ts),u=np.array(us),config=cfg,completed=(out/'completed.json').exists())
