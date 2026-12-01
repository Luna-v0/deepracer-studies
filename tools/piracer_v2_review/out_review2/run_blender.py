"""Offline nice-10 Blender launcher; writes only below out_review2/runtime."""
import os, sys, subprocess
from pathlib import Path
root = Path(__file__).resolve().parents[1]
env = os.environ.copy()
for key, leaf in [('HOME','home'),('XDG_CONFIG_HOME','config'),('XDG_CACHE_HOME','cache'),('BLENDER_USER_CONFIG','blender'),('TMPDIR','tmp')]:
    path = root / 'out_review2/runtime' / leaf
    path.mkdir(parents=True, exist_ok=True)
    env[key] = str(path)
env.update(OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
raise SystemExit(subprocess.call(['nice','-n','10','/usr/bin/blender','-b','-t','8','-P',str(root / sys.argv[1])] + sys.argv[2:], cwd=root, env=env))
