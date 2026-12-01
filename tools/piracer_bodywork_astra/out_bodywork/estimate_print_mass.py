"""Offline mass estimate from actual print-oriented STL; all process inputs estimates.
Voxel material fractions are normalized to exact signed CAD mesh volume. This is
an engineering estimate of walls/skins/infill, not a slicer or a weighed print.
"""
import json,math,struct,sys
from pathlib import Path
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
O=Path(__file__).resolve().parent
P=json.load(open(O/'parameters.json'));parts=json.load(open(O/'parts.json'))
G=json.load(open(O/'analysis/bodywork_geometry.json'));M=json.load(open(O/'analysis/mounts_variants.json'))
S={'tag':'estimate','line_width_mm':.4,'perimeters':4,'layer_mm':.2,'top_layers':4,'bottom_layers':4,'infill_fraction':.20,'voxel_steps_mm':[.2,.4],'ray_epsilon_mm':.0001,'density_PETG_g_cm3':1.27,'density_PLA_g_cm3':1.24,'uncertainty_relative':.05}

def readstl(path):
 raw=path.read_bytes();dt=np.dtype([('n','<f4',3),('v','<f4',(3,3)),('attr','<u2')]);return np.frombuffer(raw[84:],dtype=dt)['v'].astype(float)

def shift_and(dst,src,dx,dy,dz):
 ss=[];ds=[]
 for d,n in zip((dx,dy,dz),src.shape):
  if abs(d)>=n:dst[:]=False;return
  if d>=0:ss.append(slice(d,n));ds.append(slice(0,n-d))
  else:ss.append(slice(0,n+d));ds.append(slice(-d,n))
 dst[tuple(ds)] &= src[tuple(ss)]
 for axis,d in enumerate((dx,dy,dz)):
  if not d:continue
  sl=[slice(None)]*3;sl[axis]=slice(-d,None) if d>0 else slice(0,-d);dst[tuple(sl)]=False

def fraction(tri,h):
 v=tri.reshape(-1,3);tree=BVHTree.FromPolygons(v.tolist(),np.arange(len(v)).reshape(-1,3).tolist(),all_triangles=True)
 hi=v.max(axis=0);lo=v.min(axis=0);axes=[np.arange(a+h/2,b,h) for a,b in zip(lo,hi)]
 occ=np.zeros(tuple(len(a) for a in axes),dtype=bool);eps=S['ray_epsilon_mm']
 # Closed STL columns: successive crossings form material intervals, including holes.
 for ix,x in enumerate(axes[0]):
  for iy,y in enumerate(axes[1]):
   hits=[];zz=lo[2]-h
   for k in range(100):
    hit=tree.ray_cast(Vector((x,y,zz)),Vector((0,0,1)),float(hi[2]-zz+h))
    if hit[0] is None:break
    z=float(hit[0][2]);hits.append(z);zz=z+eps
   if len(hits)%2:continue # grazing degenerate sample excluded; convergence reported
   for z0,z1 in zip(hits[::2],hits[1::2]):occ[ix,iy]|=(axes[2]>=z0)&(axes[2]<=z1)
 core=occ.copy();r=S['line_width_mm']*S['perimeters'];n=math.ceil(r/h)
 for dx in range(-n,n+1):
  for dy in range(-n,n+1):
   if math.hypot(dx,dy)*h<=r+1e-6:shift_and(core,occ,dx,dy,0)
 for dz in range(-math.ceil(S['bottom_layers']*S['layer_mm']/h),math.ceil(S['top_layers']*S['layer_mm']/h)+1):shift_and(core,occ,0,0,dz)
 count=int(occ.sum());cc=int(core.sum());return {'step_mm':h,'occupied_voxels':count,'infill_core_voxels':cc,'infill_core_fraction':cc/count if count else 0.,'voxel_volume_mm3':count*h**3}

rows={};paths={p['name']:O/'stl'/(p['name']+'.stl') for p in parts}
for variant in M:
 for name in M[variant]:paths[variant+'/'+name]=O/'stl'/('mounts_'+variant)/(name+'.stl')
for key,path in paths.items():
 tri=readstl(path);t=tri;vol=abs(np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])).sum()/6)
 samples=[fraction(tri,h) for h in S['voxel_steps_mm']];ratios=[1-(1-S['infill_fraction'])*r['infill_core_fraction'] for r in samples]
 rows[key]={'tag':'estimate','exact_solid_volume_mm3_CAD':vol,'raster_samples':samples,'material_fraction_estimate':ratios[0],'PETG_g':vol/1000*S['density_PETG_g_cm3']*ratios[0],'PLA_g':vol/1000*S['density_PLA_g_cm3']*ratios[0],'grid_disagreement_PETG_g':vol/1000*S['density_PETG_g_cm3']*abs(ratios[0]-ratios[1])}
 print('MASS_PART',key,round(rows[key]['PETG_g'],3),'fraction',round(ratios[0],4),flush=True)

def vc(g):
 v=np.array(g['vertices']);t=v[np.array(g['triangles'])];w=np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2]))/6;vol=w.sum();return abs(vol),np.sum((t[:,0]+t[:,1]+t[:,2])*w[:,None]/4,axis=0)/vol
variants={};common=[p['name'] for p in parts if p['kind']!='mount'];hardware=json.load(open(O/'mass.json'))['hardware_g_guess']
for variant in M:
 keys=common+[variant+'/'+n for n in M[variant]];petg=sum(rows[k]['PETG_g'] for k in keys);pla=sum(rows[k]['PLA_g'] for k in keys);vcs=[vc(G[n]) for n in common]+[vc(g) for g in M[variant].values()];vol=sum(v for v,c in vcs)
 # Uniform solid centroid is exact CAD; estimate weighted printed centroid uses per-part material fractions.
 cg=sum(v*c for v,c in vcs)/vol;weights=[rows[k]['material_fraction_estimate']*v for k,(v,c) in zip(keys,vcs)];ecg=sum(w*c for w,(v,c) in zip(weights,vcs))/sum(weights)
 delta=sum(rows[k]['grid_disagreement_PETG_g'] for k in keys);unc=max(petg*S['uncertainty_relative'],delta)
 variants[variant]={'tag':'estimate','printed_PETG_20pct_g':petg,'printed_PLA_20pct_g':pla,'hardware_g_guess':hardware,'total_PETG_20pct_g':petg+hardware,'total_PLA_20pct_g':pla+hardware,'total_PETG_100pct_g':vol/1000*S['density_PETG_g_cm3']+hardware,'total_PLA_100pct_g':vol/1000*S['density_PLA_g_cm3']+hardware,'grid_disagreement_g':delta,'print_material_uncertainty_g':unc,'total_PETG_estimate_range_g':[petg+hardware-unc,petg+hardware+unc],'solid_printed_centroid_mm_CAD':cg.tolist(),'estimated_printed_centroid_mm':ecg.tolist(),'target_g':120.,'pass':bool(petg+hardware<=120.),'printed_volume_mm3_CAD':vol}
result={'settings':S,'method':'Ray-cast occupancy in print orientation; erode occupied XY by four extrusion widths and Z by top/bottom skins; only the remaining core receives 20% infill. Normalize fractions to closed-mesh CAD volume; compare voxel grids. Per-part uniform fraction for estimated centroid. No support/brim/purge mass. Hardware separate guess, not included in printed centroid.','limitations':'No slicer toolpath, extrusion overlap, acceleration, shrinkage, moisture or measured density. Report +/-5% printing uncertainty or larger grid disagreement; hardware uncertainty additional. FDM thin ribs are nearly solid.','variants':variants,'parts':rows}
(O/'mass_print_estimate.json').write_text(json.dumps(result,indent=2));print('MASS_ESTIMATE_WRITTEN',variants,flush=True)

# All requested outputs have been saved; avoid sandbox audio teardown hang.
import os,sys
sys.stdout.flush();sys.stderr.flush();os._exit(0)
