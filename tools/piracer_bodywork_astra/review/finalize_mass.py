"""Use closed raw meshes when available; reconstruct the invalid Fable nose volume as closed voxel columns."
"""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
# Same occupancy, perimeter and skin algorithm. Also retain the occupancy for a
# reproducible closed-volume reconstruction; never use open-mesh signed volume.
s=(A/'estimate_print_mass.py').read_text().split('rows={};paths=')[0]
s=s.replace("count=int(occ.sum());cc=int(core.sum());return", "count=int(occ.sum());cc=int(core.sum());globals()['LAST_OCC']=occ;globals()['LAST_AXES']=axes;return")
proxy=types.ModuleType('proxy');proxy.__file__=str(A/'estimate_print_mass.py');exec(compile(s,'mass_proxy','exec'),proxy.__dict__)
proxies={}
for variant in ['astra','fable','roll4']:
 p=R/'recovered_fable'/variant/'stl/NOSE.stl';tri=readstl(p);samples=[]
 for h in [.2,.4]:
  result=proxy.fraction(tri,h);occ=proxy.LAST_OCC;axes=proxy.LAST_AXES
  prev=np.zeros_like(occ);prev[:,:,1:]=occ[:,:,:-1];ix,iy,iz=np.nonzero(occ&~prev);del prev
  nxt=np.zeros_like(occ);nxt[:,:,:-1]=occ[:,:,1:];jx,jy,jz=np.nonzero(occ&~nxt);del nxt
  assert np.array_equal(ix,jx) and np.array_equal(iy,jy)
  lo=np.column_stack([axes[0][ix]-h/2,axes[1][iy]-h/2,axes[2][iz]-h/2]);hi=np.column_stack([axes[0][ix]+h/2,axes[1][iy]+h/2,axes[2][jz]+h/2]);volume=np.prod(hi-lo,axis=1).sum()
  assert abs(volume-result['voxel_volume_mm3'])<1e-5
  # Cuboid triangulation: 8 corners, 12 consistently oriented triangles; the
  # closed pieces have disjoint interiors. Their exact summed volume is used.
  corners=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]])
  faces=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
  # Per-column origin shift avoids cancellation; equivalent tetrahedron volume.
  vv=(hi-lo)[:,None,:]*corners;tt=vv[:,faces];meshvol=np.einsum('nfi,nfi->nf',tt[:,:,0],np.cross(tt[:,:,1],tt[:,:,2])).sum()/6
  assert abs(meshvol-volume)<1e-5
  dest=R/'mass_proxies'/f'nose_{variant}_{h:.1f}mm.npz';dest.parent.mkdir(exist_ok=True);np.savez_compressed(dest,lo_mm=lo,hi_mm=hi,corners_unit=corners,triangles=faces)
  result.update({'closed_column_mesh_count':len(lo),'closed_mesh_volume_mm3':float(meshvol),'PETG_g':float(meshvol/1000*1.27*(1-.8*result['infill_core_fraction'])),'artifact':str(dest.relative_to(R))});samples.append(result)
 proxies[variant]={'method':'Closed non-overlapping voxel-column meshes from original nose ray parity; their sum is a closed-volume proxy, not a repaired printable nose. Same perimeter/skin/core occupancy algorithm on the union. Missing/ambiguous source topology remains a delivery defect.','samples':samples,'grid_difference_g':abs(samples[0]['PETG_g']-samples[1]['PETG_g'])};print('PROXY',variant,samples[0]['PETG_g'],samples[1]['PETG_g'],flush=True)

allmass={};allparts={}
for design in ['astra','fable']:
 d=json.loads((R/('mass_'+design+'.json')).read_text())
 for key,row in d['parts'].items():
  p=ROOT/row['path'];row['topology']=topology(readstl(p));allparts[key]=row
 for variant in ['astra','fable','roll4']:
  keys=[k for k in d['parts'] if k.startswith(design+'/'+variant+'/')];pp=sum(d['parts'][k]['PETG_g'] for k in keys);solid=sum(d['parts'][k]['solid_PETG_g'] for k in keys);volume=sum(abs(d['parts'][k]['topology']['signed_volume_mm3']) for k in keys);grid=sum(d['parts'][k]['grid_disagreement_g'] for k in keys)
  if design=='fable':
   old=d['parts'][design+'/'+variant+'/NOSE'];p=proxies[variant]['samples'][0];pp+=p['PETG_g']-old['PETG_g'];solid+=(p['closed_mesh_volume_mm3']-abs(old['topology']['signed_volume_mm3']))/1000*1.27;volume+=p['closed_mesh_volume_mm3']-abs(old['topology']['signed_volume_mm3']);grid+=proxies[variant]['grid_difference_g']-old['grid_disagreement_g']
  base=d['variants'][design+'/'+variant];base.update({'closed':all(d['parts'][k]['topology']['closed_edges'] and d['parts'][k]['topology']['inconsistent_winding_edges']==0 for k in keys),'volume_mm3':volume,'printed_PETG_g':pp,'total_g':pp+11.44,'solid_total_g':solid+11.44,'uncertainty_print_g':max(.05*pp,grid),'grid_disagreement_g':grid,'nose_closed_volume_proxy_used':design=='fable','mass_target_pass':pp+11.44<=120})
  allmass[design+'/'+variant]=base
save(R/'mass_common.json',{'settings':M.S,'hardware_g':11.44,'variants':allmass,'parts':allparts,'nose_volume_proxies':proxies,'note':'Astra closed meshes after excluding collapsed zero-area triangles. Five Fable parts closed; nose is not. Fable totals use closed voxel-column reconstruction for nose, with 0.2/0.4 mm convergence; no claim that original nose is a valid printable solid. ±5% print estimate, hardware uncertainty additional.'})
print('FINAL_MASS',allmass,flush=True);sys.stdout.flush();sys.stderr.flush();os._exit(0)
