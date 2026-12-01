import bpy,json, numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
ROOT=Path(__file__).resolve().parents[1];O=ROOT/'out_review/analysis';bpy.ops.wm.open_mainfile(filepath=str(ROOT/'out_review/piracer_review.blend'));bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
p=json.load(open(ROOT/'merged/piracer_params.yaml'));d={k:v['value'] for k,v in p['dimensions'].items()};pitch=np.deg2rad(d['deck_pitch_deg']);fwd=np.array([np.cos(pitch),0,np.sin(pitch)]);up=np.array([-np.sin(pitch),0,np.cos(pitch)])
report={'header_conductors':[]}
for stem,ch,rows in [('PWM0_ESC_lead',0,['GND','PWM']),('PWM1_steering_lead',1,['GND','V+','PWM'])]:
 for i,row in enumerate(rows):
  wire=bpy.data.objects[f'{stem}_{i}'];e=np.array(wire['ends'][-1]);pin=bpy.data.objects[f'HAT_PWM_{ch}_pin_{row}'];pin_c=np.array(pin.matrix_world.translation)*1000
  delta=e-pin_c;lateral=delta-up*np.dot(delta,up)
  report['header_conductors'].append({'wire':wire.name,'intended_contact':pin.name,'lateral_error_mm':float(np.linalg.norm(lateral)),'delta_along_front_mm':float(delta@fwd),'delta_car_left_mm':float(delta[1])})
# Direct full-width ribbon sampling; original checker only tests centreline + 0.1 mm.
rib=bpy.data.objects['CSI_white_16mm_ribbon'];v=np.array([rib.matrix_world@v.co for v in rib.data.vertices])*1000;v=v.reshape(-1,2,3)
ctr=v.mean(1);cum=np.r_[0,np.cumsum(np.linalg.norm(np.diff(ctr,axis=0),axis=1))];solids=[]
for o in bpy.data.objects:
 if o.type!='MESH' or o.get('stage_group') in ['wiring','collision','studio'] or o.name.startswith(('CSI_blue','Plug_','Jumper_')):continue
 me=o.evaluated_get(dg).to_mesh();verts=[o.matrix_world@z.co for z in me.vertices];polys=[tuple(z.vertices) for z in me.polygons]
 if not verts or not polys:continue
 vv=np.array(verts);tree=BVHTree.FromPolygons(verts,polys);solids.append((o.name,tree,vv.min(0)-.0006,vv.max(0)+.0006));o.evaluated_get(dg).to_mesh_clear()
def inside(tree,q):
 direction=Vector((.973,.151,.173)).normalized();hits=0;orig=q.copy()
 for _ in range(60):
  hit=tree.ray_cast(orig,direction,2)
  if hit[0] is None:break
  hits+=1;orig=hit[0]+direction*1e-7
 return hits%2==1
viol={}
for i,edges in enumerate(v):
 if cum[i]<6 or cum[-1]-cum[i]<6:continue
 for fraction in np.linspace(0,1,9):
  xyz=(edges[0]*(1-fraction)+edges[1]*fraction)*.001;q=Vector(xyz)
  for name,tree,lo,hi in solids:
   if np.any(xyz<lo) or np.any(xyz>hi):continue
   near=tree.find_nearest(q)
   if near[0] is None:continue
   ins=inside(tree,q)
   if ins or near[3]<.000575:
    rec=viol.setdefault(name,{'n_samples':0,'n_inside':0,'min_surface_distance_mm':1e9,'first_xyz_mm':list(xyz*1000)})
    rec['n_samples']+=1;rec['n_inside']+=int(ins);rec['min_surface_distance_mm']=min(rec['min_surface_distance_mm'],near[3]*1000)
report['full_width_ribbon_probe']=viol
(O/'electronics_geometry_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
# Avoid headless audio shutdown hang after all outputs are flushed.
import os;os._exit(0)
