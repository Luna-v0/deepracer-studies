import sys,json,os
from pathlib import Path
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O));import verify_bodywork as v
for variant in ['astra','fable','roll4']:
 geom={k:g for k,g in v.GEOM.items() if g['kind']!='mount'};geom.update(v.MOUNTS[variant]);sv,sf=v.join(geom.values());C,R,D=v.camera_pose(variant)
 print(variant,v.fov_check(sv,sf,C,R),flush=True)
 for z in v.get('LENS_HEIGHT_RANGE'):
  cc=C.copy();cc[2]=z;print(variant,z,v.fov_check(sv,sf,cc,R),flush=True)
sys.stdout.flush();os._exit(0)
