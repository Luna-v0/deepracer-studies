"""Offline geometric screens; no strength or physical-fit certification.
64 case definitions include multiple object-centred trajectories in each case.
"""
import sys,json,math,itertools,os,time
from pathlib import Path
import numpy as np
import bpy,bmesh
from mathutils import Vector
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import cad_helpers as H
from build_concepts import camera_pose,savejson,CONCEPTS
OUT=HERE.parent

def static(tree,sv,sf,entries,data):
 result=[]
 for e in entries:
  if not e['category']:continue
  v=data[e['key']+'_v'];f=data[e['key']+'_f']
  pts,err=H.surface_samples(v,f,3)
  dist=H.nearest(tree,pts)
  overlap=bool(tree.overlap(H.bvh(v,f)))
  result.append(dict(name=e['name'],category=e['category'],surface_intersection=overlap,sampled_clearance_mm=round(dist,4),lower_bound_mm=round(max(0,dist-err),4),passed=not overlap and dist>err))
 groups={}
 for e in result:
  cat=e['category'];groups[cat]=min(groups.get(cat,1e9),e['lower_bound_mm'])
 return dict(method='Evaluated source mesh surfaces, <=3 mm triangle subdivision; subtract 1.732 mm sample bound. Triangle intersections checked. These are fit clearances, impact stand-off is separate.',groups_min_lower_bound_mm=groups,rows=result,passed=all(r['passed'] for r in result))

def optics(v,f,C,R,family):
 pts,err=H.surface_samples(v,f,1.5);q=(pts-C)@R;ids=q[:,0]>.05;q=q[ids]
 hh=np.degrees(np.arctan2(q[:,1],q[:,0]));vv=np.degrees(np.arctan2(q[:,2],q[:,0]))
 margins=np.maximum(abs(hh)-60,abs(vv)-40)
 m=int(margins.argmin())
 bottom=(abs(hh)<60)&(vv<0)
 intr=max(0,float((vv[bottom]+40).max())) if bottom.any() else 0
 sideupper=(vv>=0)|(abs(hh)>=60)
 other=float(margins[sideupper].min()) if sideupper.any() else None
 # Sample the actual 120x80 sensor field; independent ray grid catches openings and interior faces.
 tree=H.bvh(v,f);hits=[];angles_h=np.linspace(-60,60,121);angles_v=np.linspace(-40,40,161)
 for h in angles_h:
  for u in angles_v:
   ray=R@np.array([1,math.tan(math.radians(h)),math.tan(math.radians(u))]);ray/=np.linalg.norm(ray)
   loc,normal,index,d=tree.ray_cast(Vector(C+ray*.05),Vector(ray),1000)
   if loc is not None:hits.append((float(h),float(u),float(d)))
 hmax=max((u+40 for h,u,d in hits),default=0)
 nonbottom=sum(u>=-30 for h,u,d in hits)
 return dict(method='Angular surface sampling at <=1.5 mm edges plus 121x161 ray grid; degrees are camera-local pinhole angles, measured from the exported camera_link. Mesh samples include mounts, exclude paint.',min_margin_deg=float(margins[m]),worst_camera_angles_deg=[float(hh[m]),float(vv[m])],bottom_intrusion_deg=intr,ray_grid_highest_intrusion_deg=hmax,other_edge_min_margin_deg=other,body_hit_rays=len(hits),rays_tested=19481,non_bottom_10deg_hits=nonbottom,passed=bool(margins.min()>=5) if family=='C' else bool(intr<=10.0001 and nonbottom==0),angular_result_precision_note='Quoted 3 decimals, surface samples are not a proof between samples; ray grid 1 deg H / 0.5 deg V.')

def tyre_motion(tree,entries,data,D):
 rows=[]
 for name in ['FL','FR','RL','RR']:
  e=next(e for e in entries if e['name']=='Tyre_'+name+'_rubber');v=data[e['key']+'_v']
  ctr=(v.min(0)+v.max(0))/2
  hub=next((e for e in entries if e['name']=='Hub_carrier_front_'+('L' if name.endswith('L') else 'R')),None)
  pivot=(np.array(hub['lo'])+hub['hi'])/2 if name.startswith('F') and hub else ctr
  widened=np.vstack([v+[0,3.2,0],v-[0,3.2,0],v]);best=1e9;pose=None
  for angle in np.arange(-35,35.01,5) if name.startswith('F') else [0]:
   a=math.radians(angle);r=np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]])
   p=(widened-pivot)@r.T+pivot
   for z in np.arange(-10,15.01,2.5):
    gap=H.nearest(tree,p+[0,0,z])
    if gap<best:best=gap;pose=[float(angle),float(z)]
  # motion interpolation allowance, including 2.5mm vertical sampling and <=2.5deg angle
  radius=float(np.linalg.norm(widened-pivot,axis=1).max());error=1.25+(radius*math.radians(2.5) if name.startswith('F') else 0)+.6
  rows.append(dict(wheel=name,sampled_min_mm=best,interpolation_allowance_mm=error,conservative_min_mm=best-error,worst_yaw_bump=pose,passed=bool(best-error>=5)))
 return dict(method='Actual source tyre vertices; widened 3.2 mm on both sides, +/-35 deg yaw around source hub, +15/-10 mm suspension. Bounded sample interpolation; 5 mm arch target. Shock kinematics not simulated.',rows=rows,min_conservative_mm=min(r['conservative_min_mm'] for r in rows),passed=all(r['passed'] for r in rows))

def sweep_cases(full):
 dirs={'front':[1,0,0],'front30':[math.cos(math.pi/6),math.sin(math.pi/6),0],'left':[0,1,0],'right':[0,-1,0],'rear':[-1,0,0],'roof':[0,0,1]}
 smoke=[('wall',k,0) for k in ['front','front30','left','right','rear']]+[('sphere40',k,0) for k in ['front','left','right','rear','roof']]+[('edge15',k,0) for k in ['front','roof']]
 if not full:return [(t,k,dirs[k],a) for t,k,a in smoke]
 # Sixteen orientations, four impactor shapes each = 64 explicit cases.
 ds=[]
 for yaw in [0,30,45,90,135,180,225,270,315,330]:
  a=math.radians(yaw);ds.append((f'yaw{yaw}',[math.cos(a),math.sin(a),0]))
 for yaw,tilt in [(0,90),(0,45),(90,45),(180,45),(270,45),(45,60)]:
  a,b=math.radians(yaw),math.radians(tilt);ds.append((f'roof_yaw{yaw}_tilt{tilt}',[math.cos(a)*math.cos(b),math.sin(a)*math.cos(b),math.sin(b)]))
 return [(t,k,n,a) for k,n in ds for t,a in [('wall',0),('sphere40',0),('edge15',0),('edge15',1)]]

def sweep(tree,sv,entries,C,full=False):
 boxes=[e for e in entries if e['category']];los=np.array([e['lo'] for e in boxes]);his=np.array([e['hi'] for e in boxes]);centers=(los+his)/2
 corners=np.vstack([H.box_corners(e['lo'],e['hi']) for e in boxes]);rows=[]
 for typ,label,nn,axis in sweep_cases(full):
  n=np.array(nn,float);n/=np.linalg.norm(n);req=10 if n[2]>.1 else 5
  if typ=='wall':
   shell=float((sv@n).max());support=np.sum(np.where(n>=0,his,los)*n,axis=1);gaps=shell-support;i=int(gaps.argmin())
   rows.append(dict(kind=typ,direction=label,normal=n.tolist(),required_mm=req,minimum_gap_mm=float(gaps[i]),object=boxes[i]['name'],passed=bool(gaps[i]>=req),trajectories=1));continue
  seed=np.array([0,0,1.]) if abs(n[2])<.9 else np.array([0,1.,0]);e1=np.cross(n,seed);e1/=np.linalg.norm(e1);e2=np.cross(n,e1)
  # All individual component centres plus optical origin. Each case is a suite of targeted paths.
  targets={tuple(np.round([c@e1,c@e2],2)) for c in centers};targets.add((float(C@e1),float(C@e2)))
  r=20 if typ=='sphere40' else 7.5
  line=np.zeros((1,3)) if typ=='sphere40' else np.linspace(-30,30,13)[:,None]*(e1 if axis==0 else e2)
  error=0 if typ=='sphere40' else 2.5
  worst=None;failed=0;none=0;cammin=1e9;groupmin={}
  for u,v in targets:
   start=u*e1+v*e2+n*((sv@n).max()+r+30)
   T,contact,hit=H.cast_shape(tree,start,-n,r,line)
   gaps=np.full(len(boxes),np.inf)
   for off in line:
    dist,at=H.segment_boxes(start+off,-n,T,los,his);gaps=np.minimum(gaps,dist-r-error)
   i=int(gaps.argmin());gap=float(gaps[i]);failed+=gap<req;none+=not hit
   for e,g in zip(boxes,gaps):
    groupmin[e['category']]=min(groupmin.get(e['category'],1e9),float(g))
   if worst is None or gap<worst['gap_mm']:worst=dict(gap_mm=gap,object=boxes[i]['name'],category=boxes[i]['category'],start_mm=start.tolist(),contact_centre_mm=contact.tolist(),shell_contact=hit)
  rows.append(dict(kind=typ,direction=label,axis=axis,normal=n.tolist(),required_mm=req,minimum_gap_mm=worst['gap_mm'],passed=failed==0,trajectories=len(targets),failed_trajectories=int(failed),no_shell_contact=int(none),worst=worst,min_by_category_mm=groupmin))
  print('SWEEP',label,typ,axis,'fail',failed,'of',len(targets),flush=True)
 return dict(method='Flat-wall support functions; 40 mm spheres and 15 mm diameter x 60 mm capsule edges advanced continuously to first actual printed-shell contact. Entire travelled segment tested against every source-object AABB. Capsule sampled at 5 mm, 2.5 mm error subtracted. No tyre/chassis contact credited; no cable deletion or redressing. Conservative broad-phase evidence, no strength model.',case_count=len(rows),rows=rows,failed_cases=sum(not r['passed'] for r in rows),passed=all(r['passed'] for r in rows),deflection_allowance_mm=0)

def mass(parts):
 # All 1.6mm skins and <=3.2mm ribs have no XY core after four 0.4mm perimeters.
 # Report exact solid CAD as conservative common-settings upper estimate, rather than multiply by 20%.
 volume=sum(p['solid_volume_mm3'] for p in parts);g=volume*.00127+11.44
 return dict(method='Conservative common-basis estimate: exact closed-mesh CAD solid volumes. Thin 1.6 mm shell / 2.4 mm bulkhead and clamp stock are effectively solid at four 0.4 mm perimeters or 4+4 skins. No blanket 20% multiplier. Small thick junction core not subtracted, making this an upper material estimate, not a slicer result.',density_g_cm3=1.27,perimeters=4,line_width_mm=.4,layer_mm=.2,bottom_top_layers=[4,4],infill_fraction=.2,hardware_g=11.44,solid_volume_mm3=volume,total_PETG_g=g,uncertainty_percent=8,soft_limit_g=180,passed=g<=180,supports_excluded=True)

def vents(cid,v,f):
 # Area bounded from the actual two surfaces at aperture planes using ray tests in a rectangular grid.
 cfg=CONCEPTS[cid];par=json.loads((OUT/cid/'parameters.json').read_text());tree=H.bvh(v,f);result=[]
 # Candidate slots credited only if straight path traverses shell without hit within local wall depth.
 for role,feature,xs,zs,ys in [
  ('intake','rocker intake',(46,112),[(z,z+6) for z in [43,52,61,70]],[-1,1]),
  ('intake','lower door intake',(46,112),[(z,z+5) for z in [84,92,100]],[-1,1]),
  ('intake','fender gill intake',(205,233),[(z,z+6) for z in [83,92,101]],[-1,1]),
  ('exhaust','side window exhaust',(77,137),[(z,z+5) for z in [119,128,137,146]],[-1,1])]:
  area=0;nom=0
  for side in ys:
   for z0,z1 in zs:
    for x in np.arange(xs[0]+.5,xs[1],1):
     for z in np.arange(z0+.5,z1,1):
      nom+=1
      # Check through only the local skin; interior clamp/stock can reduce free throat.
      loc,*_=tree.ray_cast(Vector((x,side*105,z)),Vector((0,-side,0)),65)
      if loc is None:area+=1
  result.append(dict(feature=feature,role=role,nominal_rectangle_cm2=nom/100,free_throat_cm2=area/100,sampling_mm=1))
 # Roof slots: 5 x 78, eight. Count at 1mm grid through upper 30mm only.
 area=0
 for x0 in range(70,150,10):
  for x in np.arange(x0+.5,x0+5,1):
   for y in np.arange(-38.5,39,1):
    if tree.ray_cast(Vector((x,y,195)),Vector((0,0,-1)),40)[0] is None:area+=1
 result.append(dict(feature='louvred sunroof',role='exhaust',nominal_rectangle_cm2=31.2,free_throat_cm2=area/100,sampling_mm=1))
 # Tail cutter passes through a sloped/tapered end; only count rows actually within skin footprint.
 area=0
 for z0 in [83,91,99]:
  for z in np.arange(z0+.5,z0+5,1):
   for y in np.arange(-60.5,61,1):
    if tree.ray_cast(Vector((-60,y,z)),Vector((1,0,0)),30)[0] is None:area+=1
 result.append(dict(feature='tail panel',role='exhaust',nominal_rectangle_cm2=18.3,free_throat_cm2=area/100,sampling_mm=1))
 ins=sum(r['free_throat_cm2'] for r in result if r['role']=='intake');ex=sum(r['free_throat_cm2'] for r in result if r['role']=='exhaust')
 return dict(features=result,intake_cm2=ins,exhaust_cm2=ex,total_cm2=ins+ex,intake_target_60_pass=ins>=60,exhaust_target_60_pass=ex>=60,earlier_total_232_pass=ins+ex>=232,method='1mm-grid line-of-sight throat within each specified slot rectangle; cosmetic window paint not counted. Slots are not filters. Vent flow coefficients estimated separately.')

def main(cid,full=False):
 dest=OUT/cid;g=json.loads((dest/'geometry_vehicle_mm.json').read_text());sv,sf=H.join(g.values());tree=H.bvh(sv,sf)
 parts=json.loads((dest/'parts.json').read_text());result=dict(concept=cid,provenance='CAD screens only. No new measured dimensions, no real-car test. Fixed Astra-default shell is tested unchanged against the three supplied variants.',mass=mass(parts),parts=parts,vent_areas=vents(cid,sv,sf),variants={})
 for variant in ['astra','fable','roll4']:
  print('CHECKING',cid,variant,flush=True)
  entries=json.loads((OUT/'evidence'/f'evidence_{variant}.json').read_text());data=np.load(OUT/'evidence'/f'evidence_{variant}.npz');C,R,D=camera_pose(variant)
  result['variants'][variant]={'camera_pose_mm':C.tolist(),'keepout_fit':static(tree,sv,sf,entries,data),'camera':optics(sv,sf,C,R,CONCEPTS[cid]['family']),'wheel_arches':tyre_motion(tree,entries,data,D),'smoke_sweep':({'skipped':True} if '--quick' in sys.argv else sweep(tree,sv,entries,C))}
  if full:result['variants'][variant]['full_64_case_sweep']=sweep(tree,sv,entries,C,True)
  savejson(dest/'checks.json',result)
 result['manufacturing']={'max_parts':8,'actual_parts':len(parts),'bed_180_pass':all(p['fits_180'] for p in parts),'closed_manifold_pass':all(p['nonmanifold_edges']==0 for p in parts),'nominal_panel_mm':1.6,'loaded_bulkhead_clamp_mm':2.4,'supports':'Required under arch lips, glazing slot roofs and saddle arms; support geometry/slicer validation still unverified.','mounting':'Four M3 plate clamp holes plus four M3 roof-splice holes modelled. Roof underside splice joins four quarters. Screw grip, washers, loaded roof stock and retention under impact remain unverified; concept only.','access':'Undo four roof-splice screws and four plate-clamp screws with one M3 hex key; lift shell quarters. Pi/USB-C/SD/GPIO/ribbon exposed; timed removal and source SD path not verified.'}
 result['full_brief_pass']=False
 savejson(dest/'checks.json',result)
 print('DONE CHECKS',cid,flush=True)

if __name__=='__main__':
 args=sys.argv[sys.argv.index('--')+1:];main(args[0],'--full' in args);sys.stdout.flush();sys.stderr.flush();os._exit(0)
