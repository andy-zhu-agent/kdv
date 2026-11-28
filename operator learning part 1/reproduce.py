#!/usr/bin/env python3
"""Reproduce the numerical experiments in main-5_integrated_SISC_v2.pdf."""
from pathlib import Path
import argparse, fcntl, json, os, sys

PACKAGE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(PACKAGE/'src'))

def prepare(models):
    from runtime import output_root,config
    from initial_conditions import generate_initial
    from study_learning import train
    root=output_root();initial=root/'data/initial'
    present=[(initial/(m+'.npz')).exists() for m in ('kdv','bo','ilw','whitham')]
    if not any(present):generate_initial(root)
    elif not all(present):raise RuntimeError('Incomplete initial generation: preserve it and use a fresh --output directory.')
    for model in models:
        path=root/'data'/model/'training'
        if (path/'fits.json').exists() and (path/'learned_coefficients.npz').exists():
            print('Using completed training:',model,flush=True);continue
        if path.exists() and any(path.iterdir()):
            raise RuntimeError('Interrupted training directory: '+str(path)+'. Use a fresh --output; no files are removed.')
        train(root,model,{'training':config('training.json')},backend='fftw')

def choose(args):
    from runtime import config
    mapping=config('paper_map.json');cases=config('cases.json')
    if args.suite=='paper':names=set(mapping['displayed_cases'])
    elif args.suite=='ablations':names=set(mapping['ablation_cases'])
    elif args.suite=='convergence':names={p[k] for p in mapping['comparisons'] for k in ('case','comparison_case')}
    elif args.suite=='additional':names=set(mapping['additional_cases'])
    else:names={c['name'] for c in cases}
    # All comparisons and ablations share a model's full-symbol reference.
    names.update(f'{m}__reference__n0__reference__etdrk4__N1024__space' for m in args.models)
    selected=[c for c in cases if c['name'] in names and c['model'] in args.models]
    if args.case:
        allnames={c['name'] for c in cases}
        unknown=set(args.case)-allnames
        if unknown:raise ValueError('Unknown case(s): '+str(unknown))
        selected=[c for c in cases if c['name'] in args.case]
    return sorted(selected,key=lambda c:(c['tail']!='reference',c['name']))

def run_cases(cases,smoke=False):
    from run_experiments import run_case
    failed=[]
    for c in cases:
        job=dict(c)
        if smoke:job['T']=.5
        result=run_case(job)
        if result['status']!='completed':failed.append(result['name'])
    if failed:raise RuntimeError('Failed cases (preserved checkpoints): '+', '.join(failed))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['plan','prepare','run','analyze','figures','all','smoke'])
    p.add_argument('--output',type=Path,default=None,help='Generated data/build/results only (default: outputs, or smoke_outputs).')
    p.add_argument('--source',type=Path,help='Read existing trajectories/training here for analyze/figures; writes still go to --output.')
    p.add_argument('--suite',choices=['paper','ablations','convergence','additional','all'],default='paper')
    p.add_argument('--models',nargs='+',choices=['kdv','bo','ilw','whitham'],default=['kdv','bo','ilw','whitham'])
    p.add_argument('--case',action='append',help='Exact case name; repeatable. Overrides suite selection.')
    args=p.parse_args()
    out=(args.output or PACKAGE/('smoke_outputs' if args.command=='smoke' else 'outputs')).expanduser().resolve()
    if args.source and args.command not in ('analyze','figures'):p.error('--source is only for analyze/figures')
    if args.source and args.source.resolve()==out:p.error('--source and --output must differ')
    os.environ['OPERATOR_LEARNING_OUTPUT']=str(out)
    if args.source:os.environ['OPERATOR_LEARNING_SOURCE']=str(args.source.expanduser().resolve())
    os.environ['MPLCONFIGDIR']=str(out/'runtime/mpl')
    from runtime import initialize
    cases=choose(args)
    if args.command=='plan':
        print(json.dumps(dict(count=len(cases),cases=cases),indent=2));return
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        initialize()
        if args.command in ('prepare','run','all','smoke'):prepare(sorted({c['model'] for c in cases}))
        if args.command in ('run','all','smoke'):run_cases(cases,smoke=args.command=='smoke')
        if args.command in ('analyze','all','smoke'):
            from paper_analysis import main as analyze
            analyze([c['name'] for c in cases],smoke=args.command=='smoke')
        if args.command in ('figures','all'):
            from paper_figures import main as figures
            figures(args.models)
    print('Finished. Generated files:',out,flush=True)

if __name__=='__main__':main()
