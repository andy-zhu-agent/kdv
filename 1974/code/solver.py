"""Lee's printed three-level stencil and the declared reconstruction choices."""
from pathlib import Path
import ctypes, hashlib, json, os, platform, shutil, subprocess, time
import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def kernel(output):
    build = Path(output)/'build'
    build.mkdir(parents=True, exist_ok=True)
    source = ROOT/'code/lee_stencil.c'
    suffix = '.dylib' if platform.system() == 'Darwin' else '.so'
    library = build/('lee_'+sha(source)[:16]+suffix)
    if not library.exists():
        compiler = shutil.which(os.environ.get('CC', 'clang')) or shutil.which('gcc')
        if not compiler:
            raise RuntimeError('A C compiler is required: install clang or gcc, or set CC.')
        subprocess.run([compiler, '-O3', '-ffp-contract=off', '-shared', '-fPIC',
                        str(source), '-o', str(library)], check=True)
    fn = ctypes.CDLL(str(library)).lee_evolve
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    fn.argtypes = [ctypes.c_int, array, ctypes.c_double, ctypes.c_double,
                   ctypes.c_double, ctypes.c_double, array, ctypes.c_int, array]
    fn.restype = ctypes.c_int
    return fn

def solve(fn, side, scenario, model, output, N=3840, half_dt=False):
    parameters = json.loads((ROOT/'data/parameters.json').read_text())
    source = ROOT/f'data/initial/{side}_{scenario}.csv'
    label = f'{side}_{scenario}_{model}_N{N}'+('_halfdt' if half_dt else '')
    target = Path(output)/'results'/f'{label}.npz'
    target.parent.mkdir(parents=True, exist_ok=True)
    dx = 24/N
    dt = .00025 if N == 240 else min(.00025, .15*dx/(3+4*parameters['kappa']/(6*dx*dx)))
    if half_dt:
        dt /= 2
    identity = dict(input_sha256=sha(source), kernel_sha256=sha(ROOT/'code/lee_stencil.c'),
                    parameters=parameters, N=N, dx=dx, dt=dt, side=side,
                    scenario=scenario, model=model, startup='RK4', boundary='periodic domain width 24')
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if target.exists():
        record = json.loads(target.with_suffix('.json').read_text())
        if record['fingerprint'] != fingerprint or record['output_sha256'] != sha(target):
            raise RuntimeError(f'Existing result differs: use a new --output directory ({label}).')
        print('Reused', label, flush=True)
        return target
    xi = (np.arange(N)-N//2)*dx
    q = -xi/parameters['delta']
    data = np.genfromtxt(source, delimiter=',', names=True)
    initial = np.nan_to_num(PchipInterpolator(data['q'], data['eta_over_d'], extrapolate=False)(q))
    h = np.ascontiguousarray(initial/parameters['epsilon'])
    targets = np.array([180.,400.])*parameters['epsilon']*parameters['delta']
    alpha = parameters['alpha'] if model == 'viscous' else 0.
    solution = np.empty((2,N))
    start = time.monotonic()
    status = fn(N,h,dx,dt,parameters['kappa'],alpha,targets,2,solution)
    if status != 0 or not np.all(np.isfinite(solution)):
        raise RuntimeError(f'Numerical integration failed: {label}, status={status}')
    order = np.argsort(q)
    values = np.vstack([initial, solution*parameters['epsilon']])[:,order]
    mass = values.sum(axis=1)*dx
    expected = mass[0]*np.exp(-alpha*np.r_[0,targets])
    mass_error = float(np.max(abs(mass-expected))/abs(mass[0]))
    if mass_error > 1e-7:
        raise RuntimeError(f'Mass-balance check failed: {label}, error={mass_error}')
    np.savez_compressed(target, q=q[order], u=values, stations=np.array([0,180,400]),
                        N=N, dxi=dx, dtau=dt)
    record = dict(identity, fingerprint=fingerprint, mass_relative_error=mass_error,
                  elapsed_seconds=time.monotonic()-start, output_sha256=sha(target))
    target.with_suffix('.json').write_text(json.dumps(record, indent=2))
    print('Solved', label, f'in {record["elapsed_seconds"]:.2f}s', flush=True)
    return target

def run(output, N=3840, half_dt=False):
    fn = kernel(output)
    for scenario in ['central','upper','lower']:
        for side, models in [('left',['viscous']), ('right',['viscous','inviscid'])]:
            for model in models:
                solve(fn, side, scenario, model, output, N, half_dt)
