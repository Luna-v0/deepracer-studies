import sys,os,bmesh
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
rows={}
for variant in ['astra','fable','roll4']:
 for name,g in geometry('fable',variant).items():
  if name!='NOSE':continue
  v=np.array(g['vertices']);f=np.array(g['triangles']);tri=v[f];mesh=bpy.data.meshes.new('audit');mesh.from_pydata(v.tolist(),[],f.tolist());bm=bmesh.new();bm.from_mesh(mesh)
  before={'nonmanifold_edges':sum(not e.is_manifold for e in bm.edges),'boundary_edges':sum(e.is_boundary for e in bm.edges),'volume':bm.calc_volume(signed=True)}
  bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=1e-5);bmesh.ops.dissolve_degenerate(bm,edges=list(bm.edges),dist=1e-5);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
  after={'nonmanifold_edges':sum(not e.is_manifold for e in bm.edges),'boundary_edges':sum(e.is_boundary for e in bm.edges),'volume':bm.calc_volume(signed=True),'bad_edges':[[list(v.co) for v in e.verts] for e in bm.edges if not e.is_manifold]}
  rows[variant]={'before':before,'after':after};print(variant,rows[variant],flush=True)
save(R/'recovery_topology.json',rows);sys.stdout.flush();sys.stderr.flush();os._exit(0)
