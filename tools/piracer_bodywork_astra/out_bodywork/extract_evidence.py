"""Extract evaluated model meshes for reproducible, offline bodywork checks. No source writes."""
import bpy,json,sys
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT))
import build_bodywork as b

def category(name,cols):
 if name.startswith('Camera_'):return 'camera'
 if name.startswith('CSI_'):return 'ribbon'
 if name.startswith('Pi_cooler'):return 'cooler'
 if name.startswith(('Pi_USB','Pi_micro','Pi_Ethernet','Pi_audio','Pi_CSI','Pi_port')):return 'Pi_connectors'
 if name.startswith(('HAT_','Waveshare_')):return 'HAT'
 if name.startswith(('Pi_','Raspberry_','GPIO_pin')):return 'Pi'
 if name.startswith(('LiPo_','Battery_')):return 'battery'
 if name.startswith('ESC_case') or name.startswith('ESC_power_switch'):return 'ESC'
 if name.startswith('Steering_'):return 'servo'
 if 'Wiring_documented_nets' in cols or 'Tail_LED_estimated' in cols:return 'wiring'
 return None
for variant,folder in [('astra','out'),('fable','out_fable'),('roll4','out_roll4')]:
 bpy.ops.wm.open_mainfile(filepath=str(OUT.parent/'model'/folder/'piracer_merged.blend'))
 entries=[];arrays={};idx=0
 for o in bpy.context.scene.objects:
  if o.type not in {'MESH','CURVE'}:continue
  cols=[c.name for c in o.users_collection];cat=category(o.name,cols)
  motion=any(c in cols for c in ['Wheels_metric','Suspension']) or o.name.startswith('Steering_')
  if not (cat or motion or o.name.startswith(('PiMount_','Chassis_','Tub_'))):continue
  v,f=b.mm_vertices(o);key=f'o{idx}';idx+=1;arrays[key+'_v']=v;arrays[key+'_f']=f
  entries.append({'name':o.name,'key':key,'category':cat,'motion':motion,'stage_group':o.get('stage_group'),'tag':'CAD' if o.name.startswith('PiMount_') else 'photo_fit','lo':v.min(axis=0).tolist(),'hi':v.max(axis=0).tolist()})
 np.savez_compressed(OUT/'analysis'/f'evidence_{variant}.npz',**arrays)
 (OUT/'analysis'/f'evidence_{variant}.json').write_text(json.dumps(entries,indent=2))
 print('EXTRACTED',variant,len(entries),flush=True)

# All requested outputs have been saved; avoid sandbox audio teardown hang.
import os,sys
sys.stdout.flush();sys.stderr.flush();os._exit(0)
