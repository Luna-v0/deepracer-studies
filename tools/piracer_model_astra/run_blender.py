"""Isolated writable Blender environment and CPU-only, nice-10 invocation.
Usage: uv run --offline python run_blender.py build_model.py -- --mode build
"""
import os,sys,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
runtime=root/'out/runtime'
paths={n:runtime/p for n,p in [('HOME','home'),('XDG_CONFIG_HOME','config'),('XDG_CACHE_HOME','cache'),('BLENDER_USER_CONFIG','blender'),('TMPDIR','tmp')]}
for p in paths.values():p.mkdir(parents=True,exist_ok=True)
env=os.environ.copy();env.update({k:str(v) for k,v in paths.items()});env.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ONEAPI_DEVICE_SELECTOR='*:cpu',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='2')
cmd=['nice','-n','10','/usr/bin/blender','-b','-t','8','-P',str(root/sys.argv[1])]+sys.argv[2:]
print('CPU-only Blender:',cmd,flush=True)
raise SystemExit(subprocess.call(cmd,cwd=root,env=env))
