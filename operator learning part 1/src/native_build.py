"""Compile the original kernels in the output directory (macOS/Linux)."""
from pathlib import Path
import ctypes.util, hashlib, json, os, platform, shlex, subprocess, sys, sysconfig
from runtime import output_root

def fftw_library():
    explicit=os.environ.get('FFTW3_LIBRARY')
    if explicit:
        if not Path(explicit).is_file(): raise FileNotFoundError(explicit)
        return str(Path(explicit).resolve())
    if sys.platform=='darwin':
        candidates=sorted(Path(sysconfig.get_paths()['purelib']).glob('pyfftw/.dylibs/libfftw3.*.dylib'))
        if candidates:return str(candidates[0])
    lib=ctypes.util.find_library('fftw3')
    if lib:return lib
    for prefix in ('/opt/homebrew/lib','/usr/local/lib','/usr/lib'):
        p=Path(prefix)/('libfftw3.dylib' if sys.platform=='darwin' else 'libfftw3.so')
        if p.is_file():return str(p)
    raise RuntimeError('FFTW3 was not found. Install pyfftw on macOS or libfftw3-dev on Linux, or set FFTW3_LIBRARY to an absolute shared-library path.')

def build(filename,contract_off=True):
    src=Path(__file__).with_name(filename)
    lib=fftw_library();cc=shlex.split(os.environ.get('CC','cc'))
    flags=['-O3','-std=c99']+(['-ffp-contract=off'] if contract_off else [])
    arch='x86_64' if 'x86_64' in sysconfig.get_platform() else platform.machine()
    stamp=json.dumps([src.read_text(),lib,cc,flags,sys.platform,arch])
    digest=hashlib.sha256(stamp.encode()).hexdigest()[:20]
    folder=output_root()/'build';folder.mkdir(parents=True,exist_ok=True)
    out=folder/(src.stem+'_'+digest+'.so')
    if not out.exists():
        temp=folder/(out.name+f'.{os.getpid()}.tmp')
        if sys.platform=='darwin':
            link=lib if Path(lib).is_absolute() else '-lfftw3'
            cmd=cc+flags+['-arch',arch,'-dynamiclib',str(src),link,'-o',str(temp)]
        else:
            link=lib if Path(lib).is_absolute() else '-Wl,-l:'+lib
            cmd=cc+flags+['-fPIC','-shared',str(src),link,'-lm','-o',str(temp)]
        result=subprocess.run(cmd,text=True,capture_output=True)
        log=dict(command=cmd,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
        (folder/(src.stem+'_'+digest+'.json')).write_text(json.dumps(log,indent=2))
        if result.returncode:raise RuntimeError('Native compilation failed: '+result.stderr)
        if sys.platform=='darwin' and Path(lib).is_absolute():
            old=subprocess.check_output(['otool','-D',lib],text=True).splitlines()[1].strip()
            subprocess.run(['install_name_tool','-change',old,lib,str(temp)],check=True,capture_output=True)
        os.replace(temp,out)
    return out
