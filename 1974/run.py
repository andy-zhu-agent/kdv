"""Recompute Figure 6 left signed-input and right original-input experiments."""
from pathlib import Path
import argparse, hashlib, json, sys
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'code'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['all','solve','plot','check-data','prepare-inputs'])
    p.add_argument('--output',type=Path,default=HERE/'outputs')
    p.add_argument('--grid',type=int,default=3840)
    p.add_argument('--half-dt',action='store_true')
    p.add_argument('--paper',type=Path,help='Local PB81211047.pdf, for original-image overlays')
    p.add_argument('--background',type=Path,help='Previously rendered PDF page 56, for overlays')
    a=p.parse_args()
    for name,expected in json.loads((HERE/'data_manifest.json').read_text()).items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=expected:
            raise RuntimeError('Core data changed: '+name)
    if a.mode=='check-data':
        print('All frozen core data hashes match.');return
    a.output.mkdir(parents=True,exist_ok=True)
    if a.mode=='prepare-inputs':
        from prepare_inputs import main as prepare
        prepare(a.output/'prepared_inputs');return
    if a.mode in ['all','solve']:
        from solver import run
        run(a.output,a.grid,a.half_dt)
    if a.mode in ['all','plot']:
        if a.half_dt:raise ValueError('Use solve --half-dt for checks; plot uses nominal timestep.')
        from figures import main as plot
        plot(a.output,a.grid,a.paper,a.background)
if __name__=='__main__':main()
