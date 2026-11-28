"""Small immutable-input/checkpoint guard replacing historical audit machinery."""
from contextlib import contextmanager
from pathlib import Path
import fcntl, hashlib, json, os
import numpy as np
from runtime import fingerprint, sha

@contextmanager
def case_execution_lock(root,config,out):
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.execution.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)

def immutable_json(root,path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if json.loads(path.read_text())!=value:raise RuntimeError('Refusing incompatible overwrite: '+str(path))
    else:path.write_text(json.dumps(value,indent=2)+'\n')

def immutable_npz(path,**arrays):
    path=Path(path)
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!=set(arrays) or any(not np.array_equal(z[k],v) for k,v in arrays.items()):
                raise RuntimeError('Existing operator differs: '+str(path))
    else:atomic_save_npz(path,**arrays)

def atomic_save_npz(path,**arrays):
    path=Path(path)
    if path.exists():raise RuntimeError('Checkpoint already exists: '+str(path))
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('xb') as f:np.savez_compressed(f,**arrays)
    os.replace(temp,path)

def guard_case(root,c,out):
    out.mkdir(parents=True,exist_ok=True)
    paths=[root/'data/initial'/f'{c["model"]}.npz']
    if c['tail']!='reference' and c['variant']!='reference':
        paths += [root/'data'/c['model']/'training'/n for n in ('learned_coefficients.npz','fits.json')]
    record=dict(config=c,code_config_sha256=fingerprint(),inputs={str(p.relative_to(root)):sha(p) for p in paths})
    immutable_json(root,out/'input_provenance.json',record)
