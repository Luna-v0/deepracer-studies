import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
s=load_prefix('supplement_functions',R/'supplement.py',"for design in ['astra','fable']:")
result={}
for design in ['astra','fable']:
 for variant in ['astra','fable','roll4']:
  sv,sf=H.join(geometry(design,variant).values());C,rot,D=H.camera_pose(variant);br,origin=frame(variant);source=json.loads((fdir(variant)/'checks.json').read_text())['derived'];apex=np.array(source['lens_apex_B'])@br.T+origin;entries,data=evidence(variant);glass=next(e for e in entries if e['name']=='Camera_lens_glass');cg=data[glass['key']+'_v'].mean(0)
  result[design+'/'+variant]={'nominal_origin_mm':C,'barrel_front_origin_mm':apex,'glass_origin_mm':cg,'nominal_to_barrel_front_mm':np.linalg.norm(apex-C),'barrel_front':s.exact_fov(sv,sf,apex,rot),'glass_centre':s.exact_fov(sv,sf,cg,rot)}
  print(design,variant,result[design+'/'+variant],flush=True)
save(R/'camera_audit.json',result);sys.stdout.flush();sys.stderr.flush();os._exit(0)
