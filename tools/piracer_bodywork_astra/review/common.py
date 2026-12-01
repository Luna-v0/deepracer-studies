"""Read-only adapters for Astra algorithms. All review outputs use R; source modules only read."""
import sys,json,math,struct,hashlib,types
from pathlib import Path
import numpy as np
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
R=Path(__file__).resolve().parent; ROOT=R.parent; A=ROOT/'out_bodywork'; F=ROOT/'review_fable'
def load_prefix(name,path,marker=None):
 m=types.ModuleType(name);m.__file__=str(path);s=path.read_text();s=s.split(marker)[0] if marker else s;exec(compile(s,str(path),'exec'),m.__dict__);return m
H=load_prefix('astra_harness',A/'verify_bodywork.py')
M=load_prefix('astra_mass',A/'estimate_print_mass.py','rows={};paths=')
W=load_prefix('astra_wall',A/'audit_printing.py','rows=[]')
def save(path,data):
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()))
def fdir(variant):return F if variant=='astra' else F/('variant_'+variant)
def frame(variant):
 _,_,D=H.camera_pose(variant);a=math.radians(D['deck_pitch_deg']);r=math.radians(D.get('deck_roll_deg',0));Ry=np.array([[math.cos(a),0,-math.sin(a)],[0,1,0],[math.sin(a),0,math.cos(a)]]);Rx=np.array([[1,0,0],[0,math.cos(r),-math.sin(r)],[0,math.sin(r),math.cos(r)]]);rot=Ry@Rx;origin=rot@np.array([0,0,8])+[D['rear_pin_x']+62.9+D['deck_offset_x'],0,D['deck_bottom_z']];return rot,origin

def geometry(design,variant):
 if design=='astra':
  g={k:v for k,v in H.GEOM.items() if v['kind']!='mount'};g.update(H.MOUNTS[variant]);return g
 if design=='merged':return json.loads((R/'merged'/variant/'geometry.json').read_text())
 dest=R/'geometry'/('fable_'+variant+'.json')
 if dest.exists():return json.loads(dest.read_text())
 bpy.ops.wm.open_mainfile(filepath=str(fdir(variant)/'bodywork.blend'))
 g={}
 rot,origin=frame(variant)
 for o in bpy.data.collections['BODYWORK_B_mm'].objects:
  if o.type!='MESH':continue
  o.data.calc_loop_triangles();v=np.array([tuple(p.co) for p in o.data.vertices])@rot.T+origin;f=np.array([tuple(t.vertices) for t in o.data.loop_triangles]);g[o.name.removesuffix('_on_car')]={'vertices':v.tolist(),'triangles':f.tolist(),'kind':'mount' if 'KEEPER' in o.name else 'shell'}
 assert len(g)==6,(len(g),g.keys());save(dest,g);return g

def evidence(variant):return json.loads((A/'analysis'/f'evidence_{variant}.json').read_text()),np.load(A/'analysis'/f'evidence_{variant}.npz')
def dressed(variant,entries,data):
 """Optimistic Fable-style filter, applied identically to both bodies. Not a routed cable model."""
 rot,origin=frame(variant);G=json.loads((fdir(variant)/'checks.json').read_text())['design'];es=[];arrays={};audit=[]
 for e in entries:
  ee=dict(e);v=data[e['key']+'_v'].copy();f=data[e['key']+'_f']
  # Match flexible wires by model collection/name; connectors and LEDs stay in place.
  soft=e['category']=='ribbon' or e['name'] in json.loads((R/'soft_objects.json').read_text())[variant]
  if soft:
   pts,_=H.surface_samples(v,f,2.);pb=(pts-origin)@rot;x,y,z=pb.T;frac=np.clip((x-60)/75,0,1);w=G['W']+(G['Wn']-G['W'])*frac;zr=G['Z_roof_in']+(G['Z_nose_in']-G['Z_roof_in'])*np.clip((x-G['X_ramp0'])/(G['X_ramp1']-G['X_ramp0']),0,1)
   keep=(abs(y)<=w-11)&(x>=G['X_rear_in']+11)&(z<=zr-11)
   audit.append({'name':e['name'],'samples':len(pts),'retained':int(keep.sum()),'fraction_deleted':float(1-keep.mean())})
   if not keep.any():continue
   v=pts[keep];ee['lo']=v.min(0).tolist();ee['hi']=v.max(0).tolist()
  es.append(ee)
 return es,audit

def readstl(p):return M.readstl(p)
def topology(tri):
 v,inv=np.unique(np.round(tri.reshape(-1,3),5),axis=0,return_inverse=True);f=inv.reshape(-1,3);valid=(f[:,0]!=f[:,1])&(f[:,0]!=f[:,2])&(f[:,1]!=f[:,2]);removed=int((~valid).sum());f=f[valid];edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);und=np.sort(edges,1);u,idx,c=np.unique(und,axis=0,return_inverse=True,return_counts=True);sign=np.where(edges[:,0]<edges[:,1],1,-1);balance=np.bincount(idx,weights=sign,minlength=len(u));vol=np.einsum('ij,ij->i',tri[:,0],np.cross(tri[:,1],tri[:,2])).sum()/6
 return {'zero_area_collapsed_triangles_excluded':removed,'closed_edges':bool(np.all(c==2)),'boundary_edges':int((c==1).sum()),'nonmanifold_edges':int((c!=2).sum()),'inconsistent_winding_edges':int((balance!=0).sum()),'signed_volume_mm3':float(vol),'size_mm':np.ptp(tri.reshape(-1,3),axis=0).tolist()}
def print_audit(tri):
 v=tri.reshape(-1,3);f=np.arange(len(v)).reshape(-1,3);stock=W.audit_mesh({'vertices':v,'triangles':f});cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(cross,axis=1)/2;n=cross/np.maximum(area[:,None]*2,1e-20);down=(area>1e-4)&(n[:,2]<-math.cos(math.radians(35)))&(tri[:,:,2].max(1)>.41);span=np.min(np.ptp(tri[:,:,:2],axis=1),axis=1)
 tree=H.bvh(v,f);th=[];weights=[]
 for p,nn,ar in zip(tri.mean(1),n,area):
  if ar<.16:continue
  h=tree.ray_cast(Vector(p-nn*.001),Vector(-nn),250.)
  if h[0] is not None and h[3]>.05:th.append(h[3]+.001);weights.append(ar)
 return {'stock':stock,'normal_ray_all_faces_min_mm':min(th) if th else None,'normal_ray_p05_mm':float(np.percentile(th,5)) if th else None,'sampled_face_area_under_1p6_mm2':float(sum(a for t,a in zip(th,weights) if t<1.59)),'sampled_face_area_under_1p2_mm2':float(sum(a for t,a in zip(th,weights) if t<1.19)),'overhang_55_area_mm2':float(area[down].sum()),'unresolved_support_faces':int((down&(span>.41)).sum()),'note':'Normal rays are local samples, not exhaustive minimum ligaments. Axis-face stock matches Astra audit. Overhang screen includes bridges; slicer must decide support.'}
