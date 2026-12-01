import json,sys
from pathlib import Path
import numpy as np
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O));import build_bodywork as b
G=json.load(open(O/'analysis/bodywork_geometry.json'));Ms=json.load(open(O/'analysis/mounts_variants.json'))
for var in ['astra','fable','roll4']:
 entries=json.load(open(O/'analysis'/f'evidence_{var}.json'));data=np.load(O/'analysis'/f'evidence_{var}.npz');gg={k:g for k,g in G.items() if g['kind']!='mount'};gg.update(Ms[var])
 for name in ['CSI_white_16mm_ribbon','Steering_drag_link']:
  e=next(e for e in entries if e['name']==name);v=data[e['key']+'_v'];f=data[e['key']+'_f'];tree=BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)
  for n,g in gg.items():
   t=BVHTree.FromPolygons(g['vertices'],g['triangles'],all_triangles=True)
   if tree.overlap(t):
    hits=tree.overlap(t);print('INTERSECT',var,name,n, v[f[hits[0][0]]].tolist(),flush=True)
