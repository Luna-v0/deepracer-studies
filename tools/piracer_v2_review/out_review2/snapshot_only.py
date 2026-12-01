import bpy, json, hashlib, sys
import numpy as np
from pathlib import Path
from mathutils import Matrix, Vector
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'out_review2'

def snapshot(path):
    bpy.ops.wm.open_mainfile(filepath=str(path))
    bpy.context.view_layer.update()
    result={}
    for o in bpy.data.objects:
        if o.type not in {'MESH','CURVE','FONT','EMPTY','LIGHT','CAMERA'}: continue
        item={'type':o.type,'group':o.get('stage_group',''),'collections':[c.name for c in o.users_collection],
              'centre_mm':list(o.matrix_world.translation*1000),'size_mm':list(o.dimensions*1000),
              'matrix':np.asarray(o.matrix_world).tolist(),'lift_mm':o.get('assembly_lift_mm',0)}
        if o.type in {'MESH','CURVE','FONT'}:
            ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get()); me=ev.to_mesh()
            verts=np.array([o.matrix_world@v.co for v in me.vertices],dtype=float)*1000
            if len(verts):
                item.update(min_mm=verts.min(0).tolist(),max_mm=verts.max(0).tolist(),vertices=len(verts),
                            world_vertex_hash=hashlib.sha256(np.round(verts,5).tobytes()).hexdigest())
            ev.to_mesh_clear()
        result[o.name]=item
    return result

original=snapshot(ROOT/'out/piracer.blend')
merged=snapshot(ROOT/'v2/out/piracer_merged.blend')
(OUT/'analysis/original_objects.json').write_text(json.dumps(original,indent=2))
(OUT/'analysis/merged_objects.json').write_text(json.dumps(merged,indent=2))
changed=[]
for name in sorted(original.keys() & merged.keys()):
    a,b=original[name],merged[name]
    if a.get('world_vertex_hash')!=b.get('world_vertex_hash') or not np.allclose(a['matrix'],b['matrix'],atol=1e-8):
        changed.append({'name':name,'group':b['group'],'centre_delta_mm':(np.array(b['centre_mm'])-a['centre_mm']).tolist(),
                        'size_delta_mm':(np.array(b['size_mm'])-a['size_mm']).tolist(),
                        'vertex_geometry_changed':a.get('world_vertex_hash')!=b.get('world_vertex_hash')})
report={'common':len(original.keys() & merged.keys()),'unchanged_count':len(original.keys() & merged.keys())-len(changed),
        'changed':changed,'removed':sorted(original.keys()-merged.keys()),'added':sorted(merged.keys()-original.keys())}
(OUT/'analysis/object_diff.json').write_text(json.dumps(report,indent=2))
print('GEOMETRY_DIFF',len(original),len(merged),len(changed),flush=True)


import os;os._exit(0)
