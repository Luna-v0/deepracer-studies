import bpy,json
from pathlib import Path
from mathutils import Vector
out=Path(__file__).resolve().parent
root=out.parent
for v,d in [('astra','out'),('fable','out_fable'),('roll4','out_roll4')]:
 bpy.ops.wm.open_mainfile(filepath=str(root/'model'/d/'piracer_merged.blend'))
 rows=[]
 dg=bpy.context.evaluated_depsgraph_get()
 for o in bpy.context.scene.objects:
  if o.type in {'MESH','CURVE'} and not o.name.startswith('COLLISION'):
   e=o.evaluated_get(dg);me=e.to_mesh();pts=[o.matrix_world@p.co for p in me.vertices];e.to_mesh_clear()
   if not pts: continue
   lo=[min(p[i] for p in pts)*1000 for i in range(3)];hi=[max(p[i] for p in pts)*1000 for i in range(3)]
   rows.append(dict(name=o.name,lo=lo,hi=hi,collections=[c.name for c in o.users_collection],props=dict(o.items())))
 (out/f'objects_{v}.json').write_text(json.dumps(rows,indent=2,default=str))
 print(v,len(rows))
