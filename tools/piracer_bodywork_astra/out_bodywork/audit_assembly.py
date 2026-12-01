import json,sys
from pathlib import Path
import numpy as np
import bpy
from mathutils.bvhtree import BVHTree
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O));import build_bodywork as b
G=json.load(open(O/'analysis/bodywork_geometry.json'));M=json.load(open(O/'analysis/mounts_variants.json'));res={}
for variant,folder in [('astra','out'),('fable','out_fable'),('roll4','out_roll4')]:
 gg={k:g for k,g in G.items() if g['kind']!='mount'};gg.update(M[variant]);vs=[];fs=[];offset=0
 for g in gg.values():
  v=np.array(g['vertices']);f=np.array(g['triangles']);vs.extend(v);fs.extend(f+offset);offset+=len(v)
 sv=np.array(vs);tree=BVHTree.FromPolygons(sv.tolist(),np.array(fs).tolist(),all_triangles=True);lo=sv.min(axis=0);hi=sv.max(axis=0)
 bpy.ops.wm.open_mainfile(filepath=str(O.parent/'model'/folder/'piracer_merged.blend'))
 hits=[];tested=0
 for o in bpy.context.scene.objects:
  if o.type not in {'MESH','CURVE'} or o.name.startswith(('COLLISION','Studio')) or any(c.name in ['99_STUDIO','Exploded_guides'] for c in o.users_collection):continue
  v,f=b.mm_vertices(o)
  if not len(v) or np.any(v.max(axis=0)<lo) or np.any(v.min(axis=0)>hi):continue
  tested+=1;t=BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True);over=tree.overlap(t)
  if over:hits.append({'object':o.name,'intersecting_triangle_pairs':len(over)})
 res[variant]={'tag':'CAD','tested_source_objects':tested,'source_bodywork_surface_intersections':hits,'pass':not hits,'note':'All source meshes, including existing plate/bracket, fasteners and motor. Nominal clamp slip modeled; hardware preload, friction and screw heads unverified.'}
 print(variant,res[variant],flush=True)
(O/'assembly_audit.json').write_text(json.dumps(res,indent=2))

# All requested outputs have been saved; avoid sandbox audio teardown hang.
import os,sys
sys.stdout.flush();sys.stderr.flush();os._exit(0)
