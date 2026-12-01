import bpy,sys,os,json
from pathlib import Path
R=Path(__file__).resolve().parent;root=R.parent;out={}
for variant,folder in [('astra','out'),('fable','out_fable'),('roll4','out_roll4')]:
 bpy.ops.wm.open_mainfile(filepath=str(root/'model'/folder/'piracer_merged.blend'))
 out[variant]=[o.name for o in bpy.context.scene.objects if o.type=='CURVE' and any(c.name=='Wiring_documented_nets' for c in o.users_collection)]
 print(variant,len(out[variant]),out[variant],flush=True)
(R/'soft_objects.json').write_text(json.dumps(out,indent=2));sys.stdout.flush();sys.stderr.flush();os._exit(0)
