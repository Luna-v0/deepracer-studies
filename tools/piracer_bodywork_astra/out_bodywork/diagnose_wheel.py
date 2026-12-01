import json,sys
from pathlib import Path
import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils import Vector
O=Path(__file__).resolve().parent;G=json.load(open(O/'analysis/bodywork_geometry.json'))
e=json.load(open(O/'analysis/evidence_astra.json'));D=np.load(O/'analysis/evidence_astra.npz');wh=[a for a in e if a['name'].startswith('Tyre_RL')];v=np.concatenate([D[a['key']+'_v'] for a in wh]);v[:,1]=75.028+(v[:,1]-75.028)*27/20.5517
for dz in [-8,0,12]:
 for n,g in G.items():
  t=BVHTree.FromPolygons(g['vertices'],g['triangles'],all_triangles=True);ds=[t.find_nearest(Vector(p+[0,0,dz]))[3] for p in v];i=int(np.argmin(ds))
  if ds[i]<10:print(dz,n,ds[i],v[i]+[0,0,dz],flush=True)
