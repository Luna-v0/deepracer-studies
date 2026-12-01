"""Reproducible CAD screens. All distances mm; results CAD, motion inputs guess.
Model-derived AABBs can produce conservative failures. Sampling and stated error
bounds are geometric screens, not exhaustive collision or strength certification.
"""
import json,math,sys,itertools
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
OUT=Path(__file__).resolve().parent
P=json.loads((OUT/'parameters.json').read_text());get=lambda n:P[n]['value']
GEOM=json.loads((OUT/'analysis'/'bodywork_geometry.json').read_text())
MOUNTS=json.loads((OUT/'analysis'/'mounts_variants.json').read_text())
Q={'tag':'estimate','surface_max_edge_mm':2.,'trajectory_grid_mm':18.,'capsule_line_sample_mm':3.,'wall_angle_step_deg':.5,'advance_tolerance_mm':.02,'probe_clearance_mm':2.,'steering_sample_deg':5.,'suspension_sample_mm':2.,'fov_triangle_max_edge_mm':2.,'added_shell_only':True}

def join(geoms):
 vs=[];fs=[];off=0
 for g in geoms:
  v=np.array(g['vertices']);f=np.array(g['triangles']);vs.extend(v);fs.extend(f+off);off+=len(v)
 return np.array(vs),np.array(fs,dtype=int)

def bvh(v,f):return BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True,epsilon=0.)

def surface_samples(v,f,edge=2.):
 tri=v[f];done=[]
 for i in range(12):
  longest=np.maximum.reduce([np.linalg.norm(tri[:,a]-tri[:,b],axis=1) for a,b in [(0,1),(1,2),(2,0)]])
  ok=longest<=edge;done.append(tri[ok]);tri=tri[~ok]
  if not len(tri):break
  a,b,c=tri[:,0],tri[:,1],tri[:,2];ab=(a+b)/2;bc=(b+c)/2;ca=(c+a)/2
  tri=np.concatenate([np.stack([a,ab,ca],1),np.stack([ab,b,bc],1),np.stack([ca,bc,c],1),np.stack([ab,bc,ca],1)])
 if len(tri):done.append(tri)
 t=np.concatenate(done);points=np.unique(np.round(t.reshape(-1,3),6),axis=0)
 # Every point on a triangle is within max-edge/sqrt(3) of a sampled vertex.
 return points,edge/math.sqrt(3)

def nearest(tree,points):
 return min((tree.find_nearest(Vector(p))[3] for p in points),default=float('inf'))

def box_corners(lo,hi):return np.array(list(itertools.product(*zip(lo,hi))))

def boxgap(lo,hi,llo,hhi):return np.linalg.norm(np.maximum(0,np.maximum(lo-hhi,llo-hi)),axis=-1)

def segment_boxes(a,d,T,los,his):
 """Exact minimum centreline-segment to each closed AABB (piecewise quadratic)."""
 ds=np.where(abs(d)>1e-10,d,1e-10)
 br=np.concatenate([np.zeros((len(los),1)),np.full((len(los),1),T),(los-a)/ds,(his-a)/ds],axis=1)
 br=np.sort(np.clip(br,0,T),axis=1);tl=br[:,:-1];tr=br[:,1:];mid=(tl+tr)/2
 p=a+mid[:,:,None]*d;target=np.maximum(los[:,None,:],np.minimum(his[:,None,:],p));active=(p<los[:,None,:])|(p>his[:,None,:])
 denom=(active*d*d).sum(axis=2);num=(active*(a-target)*d).sum(axis=2)
 t=np.clip(-num/np.maximum(denom,1e-25),tl,tr);p=a+t[:,:,None]*d
 dist=np.linalg.norm(np.maximum(0,np.maximum(los[:,None,:]-p,p-his[:,None,:])),axis=2)
 ids=dist.argmin(axis=1);return dist[np.arange(len(los)),ids],t[np.arange(len(los)),ids]


def cast_shape(tree,a,d,radius,line):
 t=0.;max_t=650. # estimate: exceeds assembly diagonal
 for i in range(700):
  p=a+t*d;gap=min(tree.find_nearest(Vector(p+off))[3] for off in line)-radius
  if gap<=Q['advance_tolerance_mm']:return t,p,True
  t+=max(gap*.9,Q['advance_tolerance_mm']/2)
  if t>max_t:return max_t,a+max_t*d,False
 return t,a+t*d,False

def finite_sweep(tree,sv,boxes,camera):
 los=np.array([e['lo'] for e in boxes]);his=np.array([e['hi'] for e in boxes]);centers=(los+his)/2
 dirs={'front':[1,0,0],'rear':[-1,0,0],'left':[0,1,0],'right':[0,-1,0],'roof':[0,0,1],
       'front_left_45':[1,1,0],'front_right_45':[1,-1,0],'roof_left_45':[0,1,1],'roof_right_45':[0,-1,1]}
 result=[];worst=None
 for label,nn in dirs.items():
  n=np.array(nn,dtype=float);n/=np.linalg.norm(n);d=-n
  seed=np.array([0,0,1.]) if abs(n[2])<.9 else np.array([0,1.,0])
  e1=np.cross(n,seed);e1/=np.linalg.norm(e1);e2=np.cross(n,e1)
  corner=np.vstack([box_corners(e['lo'],e['hi']) for e in boxes]);uv=np.stack([corner@e1,corner@e2],1)
  # Dedicated camera/ribbon/component centre trajectories supplement the regular grid.
  targets={tuple(np.round(p,3)) for p in np.stack([centers@e1,centers@e2],1)}
  targets.add((float(camera@e1),float(camera@e2)))
  for u in np.arange(uv[:,0].min(),uv[:,0].max()+.01,Q['trajectory_grid_mm']):
   for v in np.arange(uv[:,1].min(),uv[:,1].max()+.01,Q['trajectory_grid_mm']):targets.add((float(u),float(v)))
  for typ,r,eline in [('sphere_40',get('SPHERE_DIAMETER')/2,None),('edge_15_axis_u',get('EDGE_CAPSULE_DIAMETER')/2,e1),('edge_15_axis_v',get('EDGE_CAPSULE_DIAMETER')/2,e2)]:
   line=np.zeros((1,3)) if eline is None else np.linspace(-get('EDGE_CAPSULE_LENGTH')/2,get('EDGE_CAPSULE_LENGTH')/2,int(get('EDGE_CAPSULE_LENGTH')/Q['capsule_line_sample_mm'])+1)[:,None]*eline
   offset_error=0 if eline is None else Q['capsule_line_sample_mm']/2
   counts={'pass':0,'fail':0,'no_shell_contact':0};mins={};record=None
   for u,v in sorted(targets):
    a=u*e1+v*e2+n*((sv@n).max()+r+30.) # estimate: start offset
    T,contact,hit=cast_shape(tree,a,d,r,line);T+=get('CONTACT_DEFLECTION_ALLOWANCE')
    clearance=np.full(len(boxes),np.inf);when=np.zeros(len(boxes))
    for off in line:
     dist,at=segment_boxes(a+off,d,T,los,his);better=dist-r-offset_error<clearance
     clearance[better]=dist[better]-r-offset_error;when[better]=at[better]
    m=int(clearance.argmin());gap=float(clearance[m]);margin=get('IMPACTOR_ROOF_MARGIN') if n[2]>0 else get('IMPACTOR_FRONT_SIDE_MARGIN')
    counts['pass' if gap>=margin else 'fail']+=1
    if not hit:counts['no_shell_contact']+=1
    for k,e in enumerate(boxes):mins[e['category']]=min(mins.get(e['category'],float('inf')),float(clearance[k]))
    if record is None or gap<record['min_gap_mm']:
     record={'min_gap_mm':gap,'object':boxes[m]['name'],'category':boxes[m]['category'],'start_mm':a.tolist(),'direction_inward':d.tolist(),'first_shell_contact_centre_mm':contact.tolist(),'closest_path_centre_mm':(a+d*when[m]).tolist(),'contact_found':hit,'radius_mm':r,'capsule_axis':None if eline is None else eline.tolist(),'capsule_length_mm':0 if eline is None else get('EDGE_CAPSULE_LENGTH')}
   row={'tag':'CAD','direction':label,'impactor':typ,'trajectories':len(targets),'min_by_category_mm':mins,'required_mm':margin,'pass':counts['fail']==0,'counts':counts,'worst':record,'capsule_clearance_sampling_error_mm':offset_error}
   result.append(row)
   if worst is None or record['min_gap_mm']<worst['worst']['min_gap_mm']:worst=row
   print('SWEEP',label,typ,counts,round(record['min_gap_mm'],3),flush=True)
 return {'method':'continuous conservative advancement against actual triangulated printed surfaces; test minimum over entire inward path through first contact plus allowed deflection, versus per-object source AABB keep-outs. Capsule centreline discretized, error subtracted. Discrete trajectories only, not exhaustive proof. Negative means keep-out entered, not a simulated deformation.','rows':result,'worst':worst,'pass':all(r['pass'] for r in result)}


def walls(sv,boxes):
 corners=[box_corners(e['lo'],e['hi']) for e in boxes];rows=[]
 for label,base in [('front',0),('left',90),('rear',180),('right',270),('roof',None)]:
  mins={};worst=None
  for a in np.arange(-45.,45.001,Q['wall_angle_step_deg']):
   if base is None:n=np.array([0,math.sin(math.radians(a)),math.cos(math.radians(a))])
   else:n=np.array([math.cos(math.radians(base+a)),math.sin(math.radians(base+a)),0.])
   shell=float((sv@n).max());req=get('IMPACTOR_ROOF_MARGIN') if base is None else get('IMPACTOR_FRONT_SIDE_MARGIN')
   # Bound unsampled orientations by support-function Lipschitz constants, origin shifted to midcar.
   origin=np.array([104.,0,84.]);radius=max(np.linalg.norm(sv-origin,axis=1).max(),max(np.linalg.norm(c-origin,axis=1).max() for c in corners))
   angular_error=2*radius*math.radians(Q['wall_angle_step_deg']/2)
   for e,c in zip(boxes,corners):
    gap=shell-(c@n).max()-get('CONTACT_DEFLECTION_ALLOWANCE')-angular_error
    mins[e['category']]=min(mins.get(e['category'],float('inf')),float(gap))
    if worst is None or gap<worst['gap_mm']:worst={'gap_mm':float(gap),'object':e['name'],'normal':n.tolist(),'plane_support_mm':shell,'angle_offset_deg':float(a),'angular_bound_mm':angular_error}
  rows.append({'tag':'CAD','direction':label,'min_by_category_mm':mins,'required_mm':req,'pass':worst['gap_mm']>=req,'worst':worst})
 return {'pass':all(r['pass'] for r in rows),'rows':rows,'method':'support planes over actual shell vertices, continuous angle bound applied between sampled orientations; full support surface, no hull mesh substituted for finite impactors'}


def camera_pose(variant):
 folder={'astra':'out','fable':'out_fable','roll4':'out_roll4'}[variant]
 src=json.loads((OUT.parent/'model'/folder/'piracer_params.yaml').read_text());D={k:v['value'] for k,v in src['dimensions'].items()}
 p=math.radians(D['camera_pitch_deg']);r=math.radians(D.get('deck_roll_deg',0));a=math.radians(D['deck_pitch_deg'])
 Ry=np.array([[math.cos(a),0,-math.sin(a)],[0,1,0],[math.sin(a),0,math.cos(a)]]);Rx=np.array([[1,0,0],[0,math.cos(r),-math.sin(r)],[0,math.sin(r),math.cos(r)]])
 rel=Ry@Rx@Ry.T;t=np.array([D['rear_pin_x']+D['body_pin_pitch']/2+D['deck_offset_x'],0,D['deck_bottom_z']]);C=np.array([D['camera_x'],D['camera_y'],D['camera_z']]);C=rel@(C-t)+t
 cam=np.array([[math.cos(p),0,math.sin(p)],[0,1,0],[-math.sin(p),0,math.cos(p)]])
 return C,rel@cam,D

def fov_check(sv,sf,C,R):
 points,err=surface_samples(sv,sf,Q['fov_triangle_max_edge_mm']);allq=(points-C)@R
 hh=get('FOV_HORIZONTAL')/2+get('FOV_HALF_ANGLE_MARGIN');vv=get('FOV_VERTICAL')/2+get('FOV_HALF_ANGLE_MARGIN')
 th=math.tan(math.radians(hh));tv=math.tan(math.radians(vv))
 # Signed normalized outside-halfspace distance. Include the back plane so
 # triangles crossing optical x=0 are not discarded. Each entire coverage ball
 # must be outside at least one frustum halfspace: a Euclidean bound, not a
 # spherical angular error used incorrectly for both projected image angles.
 outside=np.maximum.reduce([-allq[:,0],(abs(allq[:,1])-th*allq[:,0])/math.sqrt(1+th*th),(abs(allq[:,2])-tv*allq[:,0])/math.sqrt(1+tv*tv)])-err
 q=allq[allq[:,0]>0]
 if len(q):
  h=np.degrees(np.arctan2(abs(q[:,1]),q[:,0]));v=np.degrees(np.arctan2(abs(q[:,2]),q[:,0]))
  he=np.degrees(np.arcsin(np.minimum(1,err/np.linalg.norm(q[:,[0,1]],axis=1))))
  ve=np.degrees(np.arcsin(np.minimum(1,err/np.linalg.norm(q[:,[0,2]],axis=1))))
  margin=np.maximum(h-hh-he,v-vv-ve);angle=float(margin.min())
 else:angle=None
 return {'tag':'CAD','pass':bool(outside.min()>0),'min_angular_margin_deg':angle,'min_halfspace_separation_bound_mm':float(outside.min()),'intruding_sample_count':int((outside<=0).sum()),'surface_sample_error_mm':err,'method':'Rectangular perspective frustum half-angles 65/45 deg including requested margin. Each triangle coverage ball must lie outside a normalized frustum halfspace, including back plane. Separate projected-plane angular errors reported; bodywork only, no lens window.'}


def clearances(tree,entries,data):
 rows=[];groups={}
 for e in entries:
  if not e['category']:continue
  v=data[e['key']+'_v'];f=data[e['key']+'_f'];points,err=surface_samples(v,f,Q['surface_max_edge_mm']);dist=nearest(tree,points)
  overlap=bool(tree.overlap(bvh(v,f)))
  # Signed nearest face test catches an entirely enclosed small object inside a solid part.
  near=tree.find_nearest(Vector(points[0]));inside=np.dot(points[0]-np.array(near[0]),np.array(near[1]))< -1e-5
  bound=0. if overlap or inside else max(0.,dist-err)
  row={'object':e['name'],'category':e['category'],'tag':'CAD','sampled_surface_gap_mm':float(dist),'guaranteed_lower_bound_mm':float(bound),'sampling_error_mm':err,'surface_intersection':overlap,'inside_shell_solid':bool(inside),'pass_noninterference':not overlap and not inside and bound>0}
  rows.append(row);cat=e['category']
  if cat not in groups or bound<groups[cat]['min_clearance_lower_bound_mm']:groups[cat]={'min_clearance_lower_bound_mm':float(bound),'sample_gap_mm':float(dist),'object':e['name'],'pass':row['pass_noninterference']}
 return {'method':'evaluated source meshes to bodywork BVH, source surfaces subdivided with explicit coverage error; triangle overlap/inside tests; zero lower bound is not automatically actual collision','objects':rows,'groups':groups,'pass':all(r['pass_noninterference'] for r in rows)}


def motion(tree,entries,data,D):
 res=[]
 # Tyre cylinder includes spikes, max disputed width. Sweep mesh vertices about wheel centres.
 for name,front,sign in [('RL',False,1),('RR',False,-1),('FL',True,1),('FR',True,-1)]:
  wheel=[e for e in entries if e['name'].startswith('Tyre_'+name)]
  v=np.concatenate([data[e['key']+'_v'] for e in wheel]);x=D['wheelbase'] if front else 0.;y=sign*D['front_track' if front else 'rear_track']/2;z=D['wheel_radius'];c=np.array([x,y,z])
  v[:,1]=y+(v[:,1]-y)*max(1.,max(get('TYRE_WIDTH_RANGE'))/D['wheel_width']);mn=float('inf');pose=None
  for yaw in (np.arange(-get('STEERING_LOCK'),get('STEERING_LOCK')+.01,Q['steering_sample_deg']) if front else [0]):
   a=math.radians(yaw);R=np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]])
   for dz in np.arange(-get('SUSPENSION_DROOP'),get('SUSPENSION_BUMP')+.01,Q['suspension_sample_mm']):
    vv=(v-c)@R.T+c+[0,0,dz];dist=nearest(tree,vv)
    if dist<mn:mn=dist;pose=[float(yaw),float(dz)]
  angular_error=math.hypot(D['wheel_radius'],max(get('TYRE_WIDTH_RANGE'))/2)*math.radians(Q['steering_sample_deg']/2) if front else 0.
  uncertainty=get('MOTION_XY_ALLOWANCE')+Q['suspension_sample_mm']/2+angular_error+1. # estimate: tyre surface discretization
  res.append({'object':'tyre_'+name,'tag':'CAD','sampled_min_mm':mn,'conservative_min_mm':mn-uncertainty,'pose_yaw_bump':pose,'pass':mn>uncertainty})
 # Shock/arm/link swept model-derived AABBs, inflated for guessed travel and lateral motion.
 motion_entries=[e for e in entries if e['motion'] and not e['name'].startswith(('Tyre_','Rim_','Axle_'))]
 for e in motion_entries:
  lo=np.array(e['lo'])-[get('MOTION_XY_ALLOWANCE'),get('MOTION_XY_ALLOWANCE'),get('SUSPENSION_DROOP')];hi=np.array(e['hi'])+[get('MOTION_XY_ALLOWANCE'),get('MOTION_XY_ALLOWANCE'),get('SUSPENSION_BUMP')]
  # Box surface samples sufficient for disjointness; detect any shell vertices within envelope.
  vv=box_corners(lo,hi);ff=np.array([(0,1,3),(0,3,2),(4,6,7),(4,7,5),(0,4,5),(0,5,1),(2,3,7),(2,7,6),(0,2,6),(0,6,4),(1,5,7),(1,7,3)])
  pts,err=surface_samples(vv,ff,3.);gap=nearest(tree,pts)-err;hit=bool(tree.overlap(bvh(vv,ff)))
  res.append({'object':e['name'],'tag':'CAD','conservative_min_mm':max(0.,gap) if not hit else 0.,'surface_overlap':hit,'pass':not hit and gap>0})
 return {'tag':'CAD','pass':all(e['pass'] for e in res),'min_clearance_mm':min(e['conservative_min_mm'] for e in res),'rows':res,'limitation':'35 deg lock, +12/-8 mm travel, 3 mm lateral allowance are guesses; intervals bounded for tyres; AABB envelope for arms/shocks is conservative, no linkage kinematics measured'}


def ports(geom,entries):
 mounts={n:g for n,g in geom.items() if g['kind']=='mount'};v,f=join(mounts.values());tree=bvh(v,f)
 # Access means shell removed; probe corridors need clear only the retained clamps, not the existing car.
 targets={'Pi_USB_C':[-1,0,0],'Pi_micro_HDMI_0':[-1,0,0],'Pi_micro_HDMI_1':[-1,0,0],'Pi_USB2_stack':[0,-1,0],'Pi_USB3_stack':[0,-1,0],'Pi_Ethernet_RJ45':[0,-1,0],'Pi_GPIO_40pin':[0,0,1],'Battery_main_2pin_connector_pair':[0,1,0],'ESC_power_switch':[0,1,0],'LiPo_blue_wrapped_pack':[0,1,0]}
 rows=[]
 for name,dirn in targets.items():
  e=next((e for e in entries if e['name']==name),None)
  if not e:rows.append({'name':name,'status':'unmodelled','pass':False});continue
  lo=np.array(e['lo'])-Q['probe_clearance_mm'];hi=np.array(e['hi'])+Q['probe_clearance_mm'];d=np.array(dirn)
  hi+=np.maximum(d,0)*120.;lo+=np.minimum(d,0)*120. # estimate: hand/plug approach length
  vs=box_corners(lo,hi);ff=np.array([(0,1,3),(0,3,2),(4,6,7),(4,7,5),(0,4,5),(0,5,1),(2,3,7),(2,7,6),(0,2,6),(0,6,4),(1,5,7),(1,7,3)])
  overlap=bool(tree.overlap(bvh(vs,ff)));inside=bool(np.any(np.all((v>=lo)&(v<=hi),axis=1)))
  offending=[]
  for mn,mg in mounts.items():
   mv,mf=join([mg]);mt=bvh(mv,mf)
   if mt.overlap(bvh(vs,ff)) or np.any(np.all((mv>=lo)&(mv<=hi),axis=1)):offending.append(mn)
  # Remove complete upper/lower jaw pairs at any obstructing clamp station.
  stations=sorted({n.split('_',2)[2] for n in offending})
  remaining={n:g for n,g in mounts.items() if n.split('_',2)[2] not in stations}
  vv,fff=join(remaining.values())
  after_clear=not bvh(vv,fff).overlap(bvh(vs,ff)) and not np.any(np.all((vv>=lo)&(vv<=hi),axis=1)) if len(vv) else True
  rows.append({'name':name,'tag':'CAD','mode':'shell lifted off; retained clamps only','pass':not overlap and not inside,'probe_lo':lo.tolist(),'probe_hi':hi.tolist(),'obstructing_clamp_parts':offending,'full_service_remove_clamp_stations':stations,'full_service_extra_jaw_screws_count':len(stations),'full_service_added_bodywork_probe_pass':bool(after_clear),'full_service_note':'Additional jaw removal with same hex key; only added-bodywork obstruction tested. Source car, plug body, fingers and battery retention still need physical fit.'})
 rows.append({'name':'SD card','tag':'guess','pass':None,'status':'SD socket absent from source model; inspect real underside; shell removal clears bodywork, existing plate may block extraction'})
 return {'pass':all(r['pass'] is True for r in rows),'rows':rows,'removal':'4 M3 thumb screws; shell lifts as one assembly. Under one minute is unverified. Stock battery retainer and existing cable route not validated by clamp-only probe.'}


def main():
 checks={'provenance':'All output geometry values CAD, density/deflection/process estimates, motion guesses; inherited source positions photo_fit and nominal CAD. No new measured values.','algorithm_parameters':Q,'variants':{}}
 parts=json.loads((OUT/'parts.json').read_text());mass=json.loads((OUT/'mass.json').read_text())
 for variant in ['astra','fable','roll4']:
  print('VARIANT',variant,flush=True)
  geom={k:g for k,g in GEOM.items() if g['kind']!='mount'};geom.update(MOUNTS[variant]);sv,sf=join(geom.values());tree=bvh(sv,sf)
  entries=json.loads((OUT/'analysis'/f'evidence_{variant}.json').read_text());data=np.load(OUT/'analysis'/f'evidence_{variant}.npz');boxes=[e for e in entries if e['category']]
  C,R,D=camera_pose(variant)
  clear=clearances(tree,entries,data);print('CLEAR',clear['groups'],flush=True)
  fov=fov_check(sv,sf,C,R);print('FOV',fov,flush=True)
  wall=walls(sv,boxes);print('WALL',wall['pass'],flush=True)
  sweep=finite_sweep(tree,sv,boxes,C)
  mot=motion(tree,entries,data,D);print('MOTION',mot['pass'],mot['min_clearance_mm'],flush=True)
  po=ports(geom,entries)
  src=json.loads((OUT.parent/'model'/{'astra':'out','fable':'out_fable','roll4':'out_roll4'}[variant]/'analysis'/'checks.json').read_text())
  lower=float(sv[:,2].min());old_mount_mass=sum(p['mass_petg_solid_g'] for p in parts if p['kind']=='mount');new_mount_mass=sum(abs(g['topology']['volume_mm3'])/1000*get('PETG_DENSITY') for g in MOUNTS[variant].values())
  vmass={**mass,'printed_petg_g':mass['printed_petg_g']-old_mount_mass+new_mount_mass,'total_petg_g':mass['total_petg_g']-old_mount_mass+new_mount_mass}
  vmass['pass']=vmass['total_petg_g']<=get('MASS_TARGET')
  if (OUT/'mass_print_estimate.json').exists():
   pm=json.loads((OUT/'mass_print_estimate.json').read_text())['variants'][variant]
   vmass['bodywork_only_centroid_mm']=pm['solid_printed_centroid_mm_CAD']
   vmass['printed_pla_g']=pm['total_PLA_100pct_g']-pm['hardware_g_guess']
   vmass['perimeters_infill_estimate']=pm
  checks['variants'][variant]={'min_clearances':clear,'flat_wall_sweep':wall,'finite_impactor_sweep':sweep,'camera_FOV':fov,'port_access':po,'steering_suspension':mot,'ground_clearance':{'tag':'CAD','bodywork_lowest_mm':lower,'model_tub_mm':D['tub_bottom_z'],'retained_nominal_tub_ground_clearance':min(lower,D['tub_bottom_z']),'pass_no_added_ground_loss':lower>=get('MIN_GROUND_CLEARANCE'),'note':'Stock diffs/arms already below tub clearance; this is the brief tub datum, not a claim every stock part exceeds it.'},'bed_fit':{'tag':'CAD','pass':all(p['bed_pass'] for p in parts) and all(max(g['size_print_mm'])<=get('BED_EDGE') for g in MOUNTS[variant].values()),'parts':parts,'variant_mounts':[{ 'name':n,'size_print_mm':g['size_print_mm']} for n,g in MOUNTS[variant].items()]},'mass':vmass,'inherited_model_checks_summary':src.get('summary',{}),'inherited_model_checks_file':'model/'+{'astra':'out','fable':'out_fable','roll4':'out_roll4'}[variant]+'/analysis/checks.json'}
  (OUT/'checks.json').write_text(json.dumps(checks,indent=2))
 # Range screen, independent of endpoint fits: move lens through full range and use shared shell.
 geom={k:g for k,g in GEOM.items() if g['kind']!='mount'};sv,sf=join(geom.values());range_rows=[]
 for source in ['astra','fable','roll4']:
  geom={k:g for k,g in GEOM.items() if g['kind']!='mount'};geom.update(MOUNTS[source]);sv,sf=join(geom.values())
  C,R,D=camera_pose(source)
  for z in get('LENS_HEIGHT_RANGE'):
   cc=C.copy();cc[2]=z;f=fov_check(sv,sf,cc,R);range_rows.append({'source_pose':source,'lens_z_mm':z,**f})
 checks['disputed_range_screen']={'FOV_lens_height_endpoints':range_rows,'FOV_pass':all(r['pass'] for r in range_rows),'tyre_width_mm':get('TYRE_WIDTH_RANGE'),'plate_top_mm':get('PLATE_TOP_RANGE'),'note':'Lens-height FOV bounded by endpoint translations for each rigid orientation. Source deck meshes checked at supplied poses; independently moved deck/ribbon combinations not physically rerouted. Full Cartesian disputed space remains unverified.'}
 checks['manufacturing']={'tag':'CAD','nominal_loaded_wall_mm':get('LOADED_WALL'),'nominal_rib_mm':get('GRILLE_RIB_WIDTH'),'edge_chamfer_mm':get('FIRST_LAYER_CHAMFER'),'minimum_flat_after_two_chamfers_mm':get('LOADED_WALL')-2*get('FIRST_LAYER_CHAMFER'),'all_meshes_closed':all(p['non_manifold_edges']==0 for p in parts),'all_single_component':all(p['components']==1 for p in parts),'overhang_screen':[{'name':p['name'],'unsupported_downface_area_mm2':p['unsupported_downface_area_mm2']} for p in parts if p['unsupported_downface_area_mm2']>.1],'note':'Actual triangle orientation screen. Down-facing non-bed area needs review; short horizontal hole roofs may be bridges. No claim of support-free printing until these pass.'}
 for filename,key in [('printing_audit.json','printing_audit'),('assembly_audit.json','assembly_audit'),('removal_audit.json','removal_audit'),('mass_print_estimate.json','mass_process_estimate')]:
  path=OUT/filename
  if path.exists():checks[key]=json.loads(path.read_text())
 if 'printing_audit' in checks:
  checks['manufacturing']['all_support_screen_pass']=checks['printing_audit']['all_support_screen_pass']
  checks['manufacturing']['all_loaded_stock_ray_pass']=checks['printing_audit']['all_loaded_stock_ray_pass']
  checks['manufacturing']['nominal_structural_feature_min_mm']=min(get(k) for k in ['LOADED_WALL','GRILLE_RIB_WIDTH','BORDER_WIDTH','CLAMP_JAW_T','CLEAT_LEG'])
  checks['manufacturing']['nominal_feature_1p2_pass']=checks['manufacturing']['nominal_structural_feature_min_mm']>=1.2
  checks['manufacturing']['note']='Raw face areas include short extrusion bridges. Final per-part overhang, wall and loaded-stock screens are in printing_audit; numerical sliver cutoff and excluded bevels stated there. No physical print-strength certification.'
 checks['overall_status']={'full_brief_pass':False,'reason':'Finite-object intrusion and mass target fail; SD, removal time, strength/deflection, handling and independently varied deck/ribbon poses unverified. Port access requires extra jaw removal in some corridors.'}
 (OUT/'checks.json').write_text(json.dumps(checks,indent=2));print('CHECKS_WRITTEN',flush=True)
def refresh_fov():
 checks=json.loads((OUT/'checks.json').read_text());range_rows=[]
 for variant in ['astra','fable','roll4']:
  geom={k:g for k,g in GEOM.items() if g['kind']!='mount'};geom.update(MOUNTS[variant]);sv,sf=join(geom.values());C,R,D=camera_pose(variant)
  checks['variants'][variant]['camera_FOV']=fov_check(sv,sf,C,R)
  for z in get('LENS_HEIGHT_RANGE'):
   cc=C.copy();cc[2]=z;range_rows.append({'source_pose':variant,'lens_z_mm':z,**fov_check(sv,sf,cc,R)})
 checks['disputed_range_screen']['FOV_lens_height_endpoints']=range_rows
 checks['disputed_range_screen']['FOV_pass']=all(r['pass'] for r in range_rows)
 (OUT/'checks.json').write_text(json.dumps(checks,indent=2));print('FOV_REFRESH_WRITTEN',[(n,r['camera_FOV']) for n,r in checks['variants'].items()],flush=True)

if __name__=='__main__':
 if '--fov-only' in sys.argv:refresh_fov()
 else:main()
 # All requested outputs have been saved; avoid sandbox audio teardown hang.
 import os,sys
 sys.stdout.flush();sys.stderr.flush();os._exit(0)
