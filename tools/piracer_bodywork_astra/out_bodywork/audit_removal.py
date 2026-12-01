"""CAD straight-lift removal screen, source meshes read-only. No timing/hand-access claim."""
import json,sys
from pathlib import Path
import bpy,numpy as np
from mathutils.bvhtree import BVHTree
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O));import build_bodywork as b
G=json.load(open(O/'analysis/bodywork_geometry.json'));M=json.load(open(O/'analysis/mounts_variants.json'))
A={'tag':'estimate','lift_step_mm':2.,'lift_end_mm':160.,'surface_contact_tolerance_mm':0.}

def join(items):
 vs=[];fs=[];names=[];off=0
 for n,v,f in items:vs.extend(v);fs.extend(f+off);off+=len(v);names.extend([n]*len(f))
 return np.array(vs),np.array(fs),names
sv,sf,_=join([(n,np.array(g['vertices']),np.array(g['triangles'])) for n,g in G.items() if g['kind']!='mount']);result={}
for variant,folder in [('astra','out'),('fable','out_fable'),('roll4','out_roll4')]:
 bpy.ops.wm.open_mainfile(filepath=str(O.parent/'model'/folder/'piracer_merged.blend'));items=[]
 for o in bpy.context.scene.objects:
  if o.type not in {'MESH','CURVE'} or o.name.startswith(('COLLISION','Studio')) or any(c.name in ['99_STUDIO','Exploded_guides'] for c in o.users_collection):continue
  v,f=b.mm_vertices(o)
  if len(v):items.append((o.name,v,f))
 for n,g in M[variant].items():items.append((n,np.array(g['vertices']),np.array(g['triangles'])))
 cv,cf,names=join(items);tree=BVHTree.FromPolygons(cv.tolist(),cf.tolist(),all_triangles=True);rows=[]
 for dz in np.arange(0,A['lift_end_mm']+.01,A['lift_step_mm']):
  tv=sv+[0,0,dz];tt=BVHTree.FromPolygons(tv.tolist(),sf.tolist(),all_triangles=True);hits=tt.overlap(tree)
  rows.append({'lift_mm':float(dz),'intersecting_triangle_pairs':len(hits),'source_objects':sorted({names[j] for i,j in hits})})
 result[variant]={'tag':'CAD','sampled_lift_pass':all(not r['intersecting_triangle_pairs'] for r in rows),'poses_tested':len(rows),'rows':rows,'fully_above_source_at_end':bool(sv[:,2].min()+A['lift_end_mm']>cv[:,2].max()),'time_under_60s':None,'limitation':'Discrete translation surface-intersection screen, not continuous swept-volume proof; excludes added screw heads and hands. Four thumb screws must be fully withdrawn first. Time and captive-nut handling need physical trial.'}
 print('REMOVAL',variant,result[variant]['sampled_lift_pass'],flush=True)
(O/'removal_audit.json').write_text(json.dumps({'settings':A,'variants':result},indent=2));print('REMOVAL_AUDIT_WRITTEN',flush=True)

# All requested outputs have been saved; avoid sandbox audio teardown hang.
import os,sys
sys.stdout.flush();sys.stderr.flush();os._exit(0)
