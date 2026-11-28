"""Portable paths and run provenance; no dependency on the original workspace."""
from pathlib import Path
import hashlib, json, os, sys
PACKAGE = Path(__file__).resolve().parents[1]

def output_root(): return Path(os.environ['OPERATOR_LEARNING_OUTPUT']).resolve()
def source_root(): return Path(os.environ.get('OPERATOR_LEARNING_SOURCE', str(output_root()))).resolve()
def config(name): return json.loads((PACKAGE/'config'/name).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def fingerprint():
    paths=sorted((PACKAGE/'src').glob('*.py'))+sorted((PACKAGE/'src').glob('*.c'))+sorted((PACKAGE/'config').glob('*.json'))+[PACKAGE/'reproduce.py']
    return hashlib.sha256(json.dumps({str(p.relative_to(PACKAGE)):sha(p) for p in paths},sort_keys=True).encode()).hexdigest()

def initialize():
    root=output_root()
    if not (root/'run_manifest.json').exists():
        for name in ('data','results'):
            folder=root/name
            if folder.exists() and any(folder.rglob('*')):
                raise RuntimeError('Refusing to adopt an existing data/results directory without this package manifest. Use a new --output (and --source for read-only analysis).')
    for p in ('data/initial','results/trajectories','results/diagnostics','results/tables','logs','build','runtime/mpl'):
        (root/p).mkdir(parents=True,exist_ok=True)
    import numpy, scipy
    current=dict(package_sha256=fingerprint(),python=sys.version,numpy=numpy.__version__,scipy=scipy.__version__)
    path=root/'run_manifest.json'
    if path.exists():
        old=json.loads(path.read_text())
        if old!=current:
            raise RuntimeError('Code/config/Python/NumPy/SciPy differ from this output directory. Use a new --output; existing files have been preserved.')
    else:
        path.write_text(json.dumps(current,indent=2)+'\n')
    return root
