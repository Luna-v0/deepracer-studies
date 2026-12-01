"""Post-export mesh/slicer screens. Numbers below are tagged algorithm estimates or CAD results."""
import json,math,struct,hashlib
from pathlib import Path
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
O=Path(__file__).resolve().parent
P=json.load(open(O/'parameters.json'));G=json.load(open(O/'analysis/bodywork_geometry.json'));parts=json.load(open(O/'parts.json'));mounts=json.load(open(O/'analysis/mounts_variants.json'))
MIN_FACE_AREA=1e-4 # estimate: numerical sliver cutoff in mm2, far below one extrusion footprint
NOZZLE=P['NOZZLE']['value'];EPS=.001 # estimate, ray offset in mm

def audit_mesh(g):
 v=np.array(g['vertices']);f=np.array(g['triangles']);t=v[f];c=t.mean(axis=1);n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);ar=np.linalg.norm(n,axis=1)/2;n/=np.maximum(2*ar[:,None],1e-20)
 tree=BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True);values=[]
 for p,nn,a in zip(c,n,ar):
  # Axis-aligned flat stock faces, excluding edge chamfer facets and vanishing slivers.
  if max(abs(nn))<.99999 or a<NOZZLE**2:continue
  hit=tree.ray_cast(Vector(p-nn*EPS),Vector(-nn),250.)
  if hit[0] is not None and hit[3]>.05:values.append(float(hit[3]+EPS))
 return {'tag':'CAD','axis_face_min_ray_thickness_mm':min(values) if values else None,'samples':len(values),'wall_1p6_pass':min(values)>=1.6-.01 if values else False,'loaded_2p4_nominal_mm':P['LOADED_WALL']['value'],'loaded_stock_ray_pass':min(values)>=P['LOADED_WALL']['value']-.001 if values else False,'limitation':'Flat-face normal rays on finished meshes. Does not certify corner ligament strength or anisotropy; bevel/curved-face slivers excluded.'}
rows=[]
for p in parts:
 name=p['name'];b=(O/'stl'/(name+'.stl')).read_bytes();count=struct.unpack_from('<I',b,80)[0];rec=np.frombuffer(b[84:],dtype=np.dtype([('n','<f4',3),('v','<f4',(3,3)),('attr','<u2')]))
 tri=rec['v'].astype(float);n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);areas=np.linalg.norm(n,axis=1)/2;n/=np.maximum(2*areas[:,None],1e-20)
 z=tri[:,:,2].max(axis=1);down=(areas>MIN_FACE_AREA)&(n[:,2]<-math.cos(math.radians(35)))&(z>P['LAYER']['value']+P['FIRST_LAYER_CHAMFER']['value']+.01)
 spans=np.ptp(tri[:,:,:2],axis=1);small=np.min(spans,axis=1)
 over={'area_over_55_deg_mm2':float(areas[down].sum()),'max_short_span_mm':float(small[down].max()) if any(down) else 0.,'unresolved_support_faces':int((down&(small>NOZZLE+.01)).sum()),'note':'Short span <= nozzle is a single-extrusion chamfer/apex bridge. No slicer-generated supports in holes; inspect sliced paths.'}
 thick=audit_mesh(G[name]);p['wall_screen']=thick;p['overhang_detail']=over
 p['time_h_estimate']=[abs(p['volume_mm3'])/(8*3600)*1.5,abs(p['volume_mm3'])/(4*3600)*1.5] # estimate: 4..8 mm3/s, 1.5 overhead multiplier
 rows.append({'name':name,'tag':'CAD',**thick,'overhang':over})
variant_walls={}
variant_print={}
for variant,gs in mounts.items():
 variant_walls[variant]={n:audit_mesh(g) for n,g in gs.items()};variant_print[variant]={}
 for name,g in gs.items():
  raw=(O/'stl'/('mounts_'+variant)/(name+'.stl')).read_bytes();rec=np.frombuffer(raw[84:],dtype=np.dtype([('n','<f4',3),('v','<f4',(3,3)),('attr','<u2')]))
  tri=rec['v'].astype(float);norm=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(norm,axis=1)/2;norm/=np.maximum(2*area[:,None],1e-20)
  down=(area>MIN_FACE_AREA)&(norm[:,2]<-math.cos(math.radians(35)))&(tri[:,:,2].max(axis=1)>P['LAYER']['value']+P['FIRST_LAYER_CHAMFER']['value']+.01)
  short=np.min(np.ptp(tri[:,:,:2],axis=1),axis=1);bad=int((down&(short>NOZZLE+.01)).sum())
  variant_print[variant][name]={'tag':'CAD','size_print_mm':g['size_print_mm'],'bed_pass':max(g['size_print_mm'])<=P['BED_EDGE']['value'],'unresolved_support_faces':bad,'support_screen_pass':bad==0,'topology':g['topology'],'wall_screen':variant_walls[variant][name]}

# Gross geometric vent area, independent of layer/infill choices.
vent=[]
for n in ['roof_rear','roof_front']:
 g=G[n];v=np.array(g['vertices']);t=v[np.array(g['triangles'])];cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);obstruction=np.maximum(cross[:,2],0).sum()/2;gross=float(np.ptp(v[:,0])*np.ptp(v[:,1]));vent.append({'name':n,'tag':'CAD','gross_area_mm2':gross,'open_area_mm2':gross-obstruction,'open_fraction':(gross-obstruction)/gross})
result={'tag':'CAD','numerical_face_area_cutoff_mm2_estimate':MIN_FACE_AREA,'stock_ray_checks':rows,'variant_clamp_wall_checks':variant_walls,'variant_clamp_print_checks':variant_print,'all_min_wall_pass':all(r['wall_1p6_pass'] for r in rows) and all(r['wall_1p6_pass'] for v in variant_walls.values() for r in v.values()),'all_loaded_stock_ray_pass':all(r['loaded_stock_ray_pass'] for r in rows) and all(r['loaded_stock_ray_pass'] for v in variant_walls.values() for r in v.values()),'all_support_screen_pass':all(r['overhang']['unresolved_support_faces']==0 for r in rows) and all(r['support_screen_pass'] for v in variant_print.values() for r in v.values()),'roof_vent_area':vent,'roof_open_area_total_mm2':sum(r['open_area_mm2'] for r in vent),'thermal_validation':'unverified; geometric free area is not a measured heat-transfer rate','print_time_h_estimate':[sum(p['time_h_estimate'][i] for p in parts) for i in [0,1]]}
(O/'printing_audit.json').write_text(json.dumps(result,indent=2));(O/'parts.json').write_text(json.dumps(parts,indent=2))
# Reproducibility evidence; only source files within the authorized workspace are read.
hashes={}
for p in (O.parent/'model').rglob('*'):
 if p.is_file():hashes[str(p.relative_to(O.parent))]=hashlib.sha256(p.read_bytes()).hexdigest()
(O/'analysis/source_sha256.json').write_text(json.dumps(hashes,indent=2))
print('PRINT_AUDIT',result['all_min_wall_pass'],result['all_support_screen_pass'],result['roof_open_area_total_mm2'],flush=True)
for r in rows:
 if not r['wall_1p6_pass'] or r['overhang']['unresolved_support_faces']:print('PRINT_REVIEW',r,flush=True)

# All requested outputs have been saved; avoid sandbox audio teardown hang.
import os,sys
sys.stdout.flush();sys.stderr.flush();os._exit(0)
