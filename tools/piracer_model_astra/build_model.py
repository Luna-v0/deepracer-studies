"""Parametric PiRacer, Blender 5.2. All modelling coordinates are mm; scene is metres.
CPU only: invoke through run_blender.py. Inputs are read-only; all outputs in out/.
--mode build : dimensional model + exports + photo overlays / orthographic views
--mode finish : add illustrative assembly, export final assets and make stages
--mode all : both passes (same geometry; measurement parameters remain authoritative)
"""
import bpy,math,json,sys,os,struct,argparse
from pathlib import Path
from mathutils import Vector,Matrix
import numpy as np
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'out';P=json.loads((ROOT/'piracer_params.yaml').read_text())
D={k:v['value'] for k,v in P['dimensions'].items()};A={k:v['value'] for k,v in P['assembly_illustrative'].items()}
M=.001
# Derived stack heights follow primary editable dimensions.
D['plate_top_z']=D['deck_bottom_z']+8*math.cos(math.radians(D['deck_pitch_deg']))
D['ground_clearance']=D['tub_bottom_z']
D['wheel_diameter']=2*D['wheel_radius']
D['overall_width']=max(D['front_track'],D['rear_track'])+D['wheel_width']
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['build','finish','all','renders','overlays'],default='build');ap.add_argument('--quick',action='store_true');opts=ap.parse_args(args)
for p in ['renders','overlays','analysis']: (OUT/p).mkdir(exist_ok=True)

def reset():
 bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
 for c in list(bpy.data.collections):
  if c.name!='Collection':bpy.data.collections.remove(c)
 if bpy.data.collections.get('Collection'):bpy.data.collections.remove(bpy.data.collections['Collection'])

def coll(name,parent=None):
 c=bpy.data.collections.new(name);(parent.children if parent else bpy.context.scene.collection.children).link(c);return c

def move(o,c):
 for old in list(o.users_collection):old.objects.unlink(o)
 c.objects.link(o)

def material(name,col,metal=0,rough=.4):
 m=bpy.data.materials.new(name);m.diffuse_color=(*col,1);m.use_nodes=True;p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*col,1);p.inputs['Metallic'].default_value=metal;p.inputs['Roughness'].default_value=rough;return m

def matsetup():
 global rubber,plastic,blue,silver,darkmetal,pla,green,pcbblue,gold,white,red,black,orange,yellow,wiregreen,wireblue,glass
 rubber=material('Tyre rubber | fine roughness',(0.024,.030,.027),0,.83)
 plastic=material('Moulded black nylon',(.022,.027,.030),0,.48)
 black=material('Wire insulation black',(.008,.011,.014),0,.4)
 blue=material('Blue anodised aluminium',(.012,.26,.64),.8,.24)
 silver=material('Machined aluminium',(.55,.60,.62),.88,.22)
 darkmetal=material('Black oxide steel',(.032,.040,.045),.7,.28)
 pla=material('Warm white PLA | 0.2 mm layers',(.79,.80,.75),0,.46)
 green=material('Raspberry Pi green soldermask',(.028,.23,.085),.08,.4)
 pcbblue=material('Waveshare blue soldermask',(.018,.12,.37),.08,.42)
 gold=material('Gold plated pins',(.7,.43,.095),.8,.22)
 white=material('White cable / connector',(.75,.77,.72),0,.4)
 red=material('Red wire',(.55,.014,.012),0,.37)
 orange=material('Orange motor and signal wire',(.95,.18,.012),0,.38)
 yellow=material('Yellow signal wire',(.9,.58,.016),0,.4)
 wiregreen=material('Green LED channel wire',(.025,.35,.04),0,.4)
 wireblue=material('Blue LED channel wire',(.015,.08,.6),0,.4)
 glass=material('Lens glass',(.004,.018,.028),.25,.1);p=glass.node_tree.nodes.get('Principled BSDF');p.inputs['Coat Weight'].default_value=.7
 # PLA bands in world metres; material geometry does not change metric surfaces.
 n=pla.node_tree.nodes;l=pla.node_tree.links;geo=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');mul=n.new('ShaderNodeMath');mul.operation='MULTIPLY';mul.inputs[1].default_value=2*math.pi/.0002;sn=n.new('ShaderNodeMath');sn.operation='SINE';b=n.new('ShaderNodeBump');b.inputs['Strength'].default_value=.17;b.inputs['Distance'].default_value=.000035
 l.new(geo.outputs['Position'],sep.inputs[0]);l.new(sep.outputs['Z'],mul.inputs[0]);l.new(mul.outputs[0],sn.inputs[0]);l.new(sn.outputs[0],b.inputs['Height']);l.new(b.outputs[0],n.get('Principled BSDF').inputs['Normal'])
 for mat,scale,strength,dist in [(rubber,1600,.22,.0001),(plastic,2500,.15,.000035)]:
  ns=mat.node_tree.nodes;ls=mat.node_tree.links;noise=ns.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=scale;geo=ns.new('ShaderNodeNewGeometry');bum=ns.new('ShaderNodeBump');bum.inputs['Strength'].default_value=strength;bum.inputs['Distance'].default_value=dist;ls.new(geo.outputs['Position'],noise.inputs['Vector']);ls.new(noise.outputs['Fac'],bum.inputs['Height']);ls.new(bum.outputs[0],ns.get('Principled BSDF').inputs['Normal'])

def tag(o,name,mat,c,group='chassis',lift=0,estimated=False):
 o.name=name;move(o,c)
 if mat and o.type in {'MESH','CURVE','FONT'}:o.data.materials.append(mat)
 o['stage_group']=group;o['assembly_lift_mm']=lift;o['estimated']=estimated
 if c!=STUDIO and c!=GUIDES:o.parent=BASE
 return o

def mesh(name,vertices,faces,mat,c,group='chassis',lift=0,smooth=False):
 me=bpy.data.meshes.new(name+'_mesh');me.from_pydata([(x*M,y*M,z*M) for x,y,z in vertices],[],faces);me.update();o=bpy.data.objects.new(name,me);c.objects.link(o);tag(o,name,mat,c,group,lift)
 if smooth:
  for p in me.polygons:p.use_smooth=True
 return o

def bevel(o,width=.5,segments=2):
 mod=o.modifiers.new('Edge radii','BEVEL');mod.width=width*M;mod.segments=segments
 mod=o.modifiers.new('Weighted face normals','WEIGHTED_NORMAL');return o

def box(name,loc,size,mat,c,group='chassis',lift=0,bev=0):
 bpy.ops.mesh.primitive_cube_add(size=1,location=Vector(loc)*M);o=bpy.context.object;o.dimensions=Vector(size)*M;bpy.ops.object.transform_apply(location=False,rotation=False,scale=True);tag(o,name,mat,c,group,lift)
 if bev:bevel(o,bev)
 return o

def cyl(name,a,b,r,mat,c,group='chassis',lift=0,n=32,r2=None):
 va=Vector(a)*M;vb=Vector(b)*M;dv=vb-va
 if r2 is None:bpy.ops.mesh.primitive_cylinder_add(vertices=n,radius=r*M,depth=dv.length,location=(va+vb)/2)
 else:bpy.ops.mesh.primitive_cone_add(vertices=n,radius1=r*M,radius2=r2*M,depth=dv.length,location=(va+vb)/2)
 o=bpy.context.object;o.rotation_euler=dv.to_track_quat('Z','Y').to_euler();tag(o,name,mat,c,group,lift)
 for p in o.data.polygons:p.use_smooth=len(p.vertices)==4
 return o

def tube(name,pts,r,mat,c,group='chassis',lift=0,bezier=False):
 cu=bpy.data.curves.new(name,'CURVE');cu.dimensions='3D';cu.resolution_u=12;cu.bevel_depth=r*M;cu.bevel_resolution=2
 if bezier:
  sp=cu.splines.new('BEZIER');sp.bezier_points.add(len(pts)-1)
  for b,pt in zip(sp.bezier_points,pts):b.co=Vector(pt)*M;b.handle_left_type=b.handle_right_type='AUTO'
 else:
  sp=cu.splines.new('POLY');sp.points.add(len(pts)-1)
  for b,pt in zip(sp.points,pts):b.co=(*[x*M for x in pt],1)
 o=bpy.data.objects.new(name,cu);c.objects.link(o);return tag(o,name,mat,c,group,lift)

def text3d(name,body,loc,size,mat,c,group='electronics',lift=220,rot=None):
 cu=bpy.data.curves.new(name,'FONT');cu.body=body;cu.size=size*M;cu.extrude=.005*M;cu.align_x='CENTER';o=bpy.data.objects.new(name,cu);c.objects.link(o);o.location=Vector(loc)*M
 if rot:o.rotation_euler=rot
 return tag(o,name,mat,c,group,lift)

def poly_prism(name,poly,z0,z1,mat,c,group='chassis',lift=0):
 n=len(poly);verts=[(x,y,z) for z in (z0,z1) for x,y in poly];faces=[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
 return mesh(name,verts,faces,mat,c,group,lift)

def ring_prism(name,poly,z0,z1,mat,c,group,lift):
 n=len(poly);a=np.array(poly,float);cent=a.mean(axis=0);inner=cent+(a-cent)*.54
 vs=[(x,y,z) for z in [z0,z1] for loop in [a,inner] for x,y in loop];fs=[]
 for i in range(n):
  j=(i+1)%n;fs.extend([(i,j,j+n,i+n),(2*n+i,3*n+i,3*n+j,2*n+j),(i,2*n+i,2*n+j,j),(n+j,3*n+j,3*n+i,n+i)])
 return mesh(name,vs,fs,mat,c,group,lift)

def dt(v,part='front'):
 x,y,z=v
 if part=='adapter':y-=62.9;z-=4
 elif part=='plate':z-=12
 a=math.radians(D['deck_pitch_deg']);xx=y;yy=-x;zz=z+4
 return (xx*math.cos(a)-zz*math.sin(a)+D['rear_pin_x']+62.9+D['deck_offset_x'],yy,xx*math.sin(a)+zz*math.cos(a)+D['deck_bottom_z'])

def import_cad(part,lift):
 path=ROOT/P['cad'][part];data=path.read_bytes();num=struct.unpack('<I',data[80:84])[0];verts=[];faces=[]
 for i in range(num):
  row=struct.unpack_from('<12fH',data,84+i*50);pts=[dt(row[j:j+3],part) for j in (3,6,9)];idx=len(verts);verts.extend(pts);faces.append((idx,idx+1,idx+2))
 o=mesh('PiMount_'+part+'_exact_STL',verts,faces,pla,DECK,'deck',lift);o['source_STL']=str(path.relative_to(ROOT));o['source_units']='mm';o['registration']='rigid fitted deck pose; no scaling of CAD'
 # Weld duplicated STL triangle vertices for normal consistency and compact exports.
 import bmesh
 bm=bmesh.new();bm.from_mesh(o.data);bmesh.ops.remove_doubles(bm,verts=bm.verts,dist=1e-7);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bm.to_mesh(o.data);bm.free();return o

def tyre(name,cx,cy,cz,R,W):
 # Cross-section matches the fitted rounded cylinder envelope; pin tread reaches R.
 profile=[(-W/2,R-4.2),(-W/2+1.0,R-2.5),(-W/2+2.2,R-1.8),(W/2-2.2,R-1.8),(W/2-1.0,R-2.5),(W/2,R-4.2),(W/2,R*.69),(-W/2,R*.69)]
 n=80;vs=[];fs=[]
 for y,r in profile:
  for i in range(n):a=2*math.pi*i/n;vs.append((cx+r*math.cos(a),cy+y,cz+r*math.sin(a)))
 for j in range(len(profile)):
  for i in range(n):fs.append((j*n+i,j*n+(i+1)%n,((j+1)%len(profile))*n+(i+1)%n,((j+1)%len(profile))*n+i))
 mesh('Tyre_'+name+'_rubber',vs,fs,rubber,WHEELS,'wheel_'+name,38,True)
 # Truncated square pin spikes, merged per wheel, staggered like the source buggy.
 vv=[];ff=[];rows=7
 for j in range(rows):
  q=-.92+1.84*j/(rows-1);y=q*W/2;tip=R-2.4*abs(q)**6;root=tip-1.8
  for i in range(40):
   a=2*math.pi*(i+(j%2)*.5)/40;ra=np.array([math.cos(a),0,math.sin(a)]);ta=np.array([-math.sin(a),0,math.cos(a)]);ya=np.array([0,1,0]);base=np.array([cx,cy+y,cz]);k=len(vv)
   for rad,s in [(root,1.18),(tip,.65)]:
    for u,t in [(-1,-1),(1,-1),(1,1),(-1,1)]:vv.append((base+ra*rad+ta*u*s+ya*t*.85*s).tolist())
   ff.extend([tuple(k+t for t in f) for f in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]])
 mesh('Tyre_'+name+'_pin_spikes',vv,ff,rubber,WHEELS,'wheel_'+name,38)
 # Rim barrel and lips, with three curved spokes and an inset axle hub.
 r=R*.725;sg=1 if cy>0 else -1;outside=cy+sg*(W/2-1);inside=cy-sg*(W/2-1);huby=cy+sg*D['hub_axial_offset']
 for end,yy in [('outer',outside),('inner',inside)]:
  vv=[];ff=[]
  for y,rad in [(yy-sg*.8,r),(yy+sg*.8,r),(yy+sg*.8,r-1.3),(yy-sg*.8,r-1.3)]:
   for i in range(64):a=2*math.pi*i/64;vv.append((cx+rad*math.cos(a),y,cz+rad*math.sin(a)))
  for j in range(4):
   for i in range(64):ff.append((j*64+i,j*64+(i+1)%64,((j+1)%4)*64+(i+1)%64,((j+1)%4)*64+i))
  mesh('Rim_'+name+'_'+end+'_bead',vv,ff,silver,WHEELS,'wheel_'+name,38,True)
 for j in range(3):
  a=j*2*math.pi/3;vs=[];fs=[];steps=10
  for thickness in [-.8,.8]:
   for t in np.linspace(0,1,steps):
    rad=4+(r-4)*t;angle=a+.45*t;half=(3.2+2.5*math.sin(t*math.pi))/rad
    for s in [-1,1]:vs.append((cx+rad*math.cos(angle+s*half),huby+(outside-huby)*t+sg*thickness,cz+rad*math.sin(angle+s*half)))
  for k in range(steps-1):fs.extend([(2*k,2*k+1,2*k+3,2*k+2),(2*steps+2*k+2,2*steps+2*k+3,2*steps+2*k+1,2*steps+2*k),(2*k,2*k+2,2*steps+2*k+2,2*steps+2*k),(2*k+3,2*k+1,2*steps+2*k+1,2*steps+2*k+3)])
  fs.extend([(0,2*steps,2*steps+1,1),(2*steps-2,2*steps-1,4*steps-1,4*steps-2)])
  mesh('Rim_'+name+f'_swept_spoke_{j}',vs,fs,silver,WHEELS,'wheel_'+name,38,True)
 cyl('Rim_'+name+'_hub',(cx,huby-2,cz),(cx,huby+2,cz),5,silver,WHEELS,'wheel_'+name,38)
 cyl('Axle_'+name+'_hex_nut',(cx,huby+sg*1.5,cz),(cx,huby+sg*3.5,cz),2.6,darkmetal,WHEELS,'wheel_'+name,38,n=6)

def shock(name,a,b):
 a=np.array(a,float);b=np.array(b,float);d=b-a;L=np.linalg.norm(d);e=d/L;u=np.cross(e,[1,0,0]);u/=np.linalg.norm(u);w=np.cross(e,u)
 cyl('Shock_'+name+'_blue_body',a+e*3,a+e*(L*.62),4,blue,SUSP,'shocks',70)
 cyl('Shock_'+name+'_piston',a+e*(L*.45),b,1.5,silver,SUSP,'shocks',70)
 for i,t in enumerate([2,L*.6,L-2]):cyl('Shock_'+name+f'_collar_{i}',a+e*(t-1.2),a+e*(t+1.2),5.1,blue,SUSP,'shocks',70)
 pts=[]
 for t in np.linspace(0,1,180):ang=t*2*math.pi*7;pt=a+e*(5+t*(L-9))+(u*math.cos(ang)+w*math.sin(ang))*5.1;pts.append(pt)
 tube('Shock_'+name+'_steel_spring',pts,.52,silver,SUSP,'shocks',70)
 for end,label in [(a,'top'),(b,'bottom')]:cyl('Shock_'+name+'_'+label+'_eye',end-[2,0,0],end+[2,0,0],3.3,blue,SUSP,'shocks',70)


def tubxy(x,y):
 return (D['tub_rear_corner_x']-6+(x-22)*D['tub_overall_length']/119,y*D['tub_width']/80.35)

def build_dimensional():
 WB=D['wheelbase'];R=D['wheel_radius'];W=D['wheel_width'];BW=D['tub_width'];lo=D['tub_bottom_z'];hi=D['rail_top_z'];h=BW/2
 poly=[tubxy(x,y) for x,y in [(22,0),(27,-32),(42,-40.175),(113,-40.175),(132,-31),(140,-15),(141,0),(136,22),(120,40.175),(42,40.175),(28,37)]]
 floor=poly_prism('Chassis_tub_floor',poly,lo,lo+D['tub_floor_thickness'],plastic,CHASSIS,'chassis',10);bevel(floor,.8)
 # Each wall is a closed trapezoid following the measured asymmetric tub outline.
 for i,(a,b) in enumerate(zip(poly,poly[1:]+poly[:1])):
  av=np.array(a,float);bv=np.array(b,float);ed=bv-av;normal=np.array([-ed[1],ed[0]]);normal/=np.linalg.norm(normal);t=D['tub_sidewall_thickness'];inside_a=av+normal*t;inside_b=bv+normal*t
  wall=poly_prism(f'Tub_wall_{i:02}',[a,b,inside_b.tolist(),inside_a.tolist()],lo+1,hi,plastic,CHASSIS,'chassis',10);bevel(wall,.6)
 # Longitudinal centre brace, shaft, front and rear differential housings.
 box('Chassis_central_upper_rail',(WB/2,0,hi+1),(WB-31,5,5),plastic,CHASSIS,'chassis',18,1)
 cyl('Propeller_shaft',(-10,0,R-4),(WB+10,0,R-4),1.6,darkmetal,CHASSIS,'drivetrain',25)
 for label,x,sg in [('rear',0,-1),('front',WB,1)]:
  box('Differential_'+label,(x,0,R+1),(27,22,22),plastic,CHASSIS,'drivetrain',25,4)
  endpoly=[(x-16,-11),(x+16,-11),(x+18,0),(x+13,11),(x-13,11),(x-18,0)]
  poly_prism('Differential_'+label+'_cap',endpoly,R+9,R+13,plastic,CHASSIS,'drivetrain',25)
  # Blue front gearbox/nose is visible in the supplied car photos.
  if label=='front':
   poly_prism('Front_blue_gear_cover',[(WB+5,-10),(WB+23,-7),(WB+27,0),(WB+23,7),(WB+5,10)],R-7,R+5,blue,CHASSIS,'drivetrain',25)
  track=D[label+'_track'];tz=D['tower_'+label+'_z'];tx=x+D['tower_'+label+'_offset'];span=D['tower_span']
  for sy,side in [(1,'L'),(-1,'R')]:
   wc=(x,sy*track/2,R);tyre(label[0].upper()+side,*wc,R,W)
   # Triangular A-arm assembly + adjustable upper link, axle shaft and upright.
   for j,dx in enumerate([-13,13]):cyl(f'Arm_{label}_{side}_{j}',(x+dx,sy*11,R-12),(x,sy*(track/2-8),R-10),2.1,plastic,SUSP,'suspension',25)
   ring_prism(f'Arm_web_{label}_{side}',[(x-10,sy*12),(x+10,sy*12),(x+3,sy*(track/2-12)),(x-3,sy*(track/2-12))],R-13,R-10,plastic,SUSP,'suspension',25)
   cyl(f'Upper_link_{label}_{side}',(x-4,sy*12,R+4),(x-4,sy*(track/2-6),R+5),1.5,darkmetal,SUSP,'suspension',25)
   cyl(f'Dogbone_{label}_{side}',(x,sy*10,R),(x,sy*(track/2),R),1.3,silver,SUSP,'suspension',25)
   box(f'Hub_carrier_{label}_{side}',(x,sy*(track/2-7),R),(8,5,14),plastic,SUSP,'suspension',25,1)
   shock(label+'_'+side,(tx,sy*span/2,tz),(x+sg*D['shock_lower_offset'],sy*D['shock_lower_span']/2,D['shock_lower_z']))
   lower=(x+sg*D['shock_lower_offset'],sy*D['shock_lower_span']/2,D['shock_lower_z'])
   box(f'Shock_lower_clevis_{label}_{side}',(lower[0],lower[1],(R-10+lower[2])/2),(6,5,lower[2]-(R-10)),plastic,SUSP,'suspension',25,1)
   cyl(f'Tower_{label}_{side}_post',(tx,sy*span/2,R+7),(tx,sy*span/2,tz-2),3.2,plastic,SUSP,'towers',55)
  box('Shock_tower_'+label+'_crossbar',(tx,0,tz-4),(7,span+7,7),plastic,SUSP,'towers',55,2)
  # Original rear shell supports, separate from the two calibrated centre pins.
  if label=='rear':
   for sy in [-1,1]:
    tube('Rear_shell_support_'+str(sy),[(tx,sy*7,tz-4),(tx-4,sy*7,tz+11),(tx-9,sy*7,tz+22)],1.8,plastic,SUSP,'towers',55)
    cyl('Rear_shell_support_cap_'+str(sy),(tx-9,sy*7,tz+21),(tx-9,sy*7,tz+23),3.7,plastic,SUSP,'towers',55)
 for name,x,height in [('rear',D['rear_pin_x'],D['body_pin_rear_height']),('front',D['rear_pin_x']+D['body_pin_pitch'],D['body_pin_front_height'])]:
  z=D['pin_rear_top_z']+(2 if name=='front' else 0)
  cyl('Body_pin_'+name+'_base',(x,0,R+12),(x,0,z-height),7.3,plastic,CHASSIS,'chassis',18)
  cyl('Body_pin_'+name+'_shaft',(x,0,z-height),(x,0,z),D['body_pin_diameter']/2,plastic,CHASSIS,'chassis',18)
 for part,lift in [('adapter',160),('plate',195),('front',230),('back',230)]:import_cad(part,lift)
 # Marker objects are never collision geometry.
 mark=bpy.data.objects.new('camera_link',None);MARKERS.objects.link(mark);mark.parent=BASE;mark.location=Vector([D['camera_'+a] for a in 'xyz'])*M;mark.rotation_euler=(0,math.radians(D['camera_pitch_deg']),0);mark.empty_display_type='ARROWS';mark.empty_display_size=.02;mark['pose_status']='CAD aperture plus unobserved module offset';mark['sd_position_mm']=[8,3,8];mark['sd_pitch_deg']=8
 optical=bpy.data.objects.new('camera_optical_frame',None);MARKERS.objects.link(optical);optical.parent=mark;optical.rotation_euler=Matrix(((0,0,1),(-1,0,0),(0,-1,0))).to_euler();optical.empty_display_type='ARROWS';optical.empty_display_size=.015;optical['convention']='optical z forward, x right, y down'
 tail=bpy.data.objects.new('tail_LED_ESTIMATE',None);MARKERS.objects.link(tail);tail.parent=BASE;tail.location=Vector([D['tail_led_'+a] for a in 'xyz'])*M;tail.empty_display_type='SPHERE';tail.empty_display_size=.005;tail['estimated']=True;tail['sd_mm']=[15,10,15]
 build_electronics()


def build_electronics():
 cx=D['rear_pin_x']+62.9+D['deck_offset_x'];zp=D['plate_top_z']+D['pi_standoff_height']+D['pi_pcb_thickness']/2
 pi=box('Raspberry_Pi_4_PCB_85x56',(cx,0,zp),(D['pi_pcb_length'],D['pi_pcb_width'],D['pi_pcb_thickness']),green,ELECTRONICS,'pi',280,.6);pi['dimension_source']='nominal public PCB 85 x 56 mm, no community mesh'
 for x in [cx-19,cx+39]:
  for y in [-24.5,24.5]:cyl(f'Pi_M2p5_standoff_{x:.1f}_{y}',(x,y,D['plate_top_z']),(x,y,zp-.8),2, gold,ELECTRONICS,'pi',265,n=6)
 for j,y in enumerate([-17,1,18]):
  size=(20,15,14) if j<2 else (21,16,13)
  box('Pi_USB_stack_'+str(j) if j<2 else 'Pi_Ethernet_RJ45',(cx-34,y,zp+size[2]/2+.8),size,silver,ELECTRONICS,'pi',280,.5)
  box('Pi_port_dark_insert_'+str(j),(cx-44.1,y,zp+6.4),(.2,11,9),plastic,ELECTRONICS,'pi',280,.1)
  if j<2:
   for zz in [zp+4,zp+10]:box('Pi_USB_blue_tongue_'+str(j)+'_'+str(zz),(cx-44.25,y,zz),(.3,9,1),blue,ELECTRONICS,'pi',280)
 box('Pi_BCM2711_package',(cx+4,-4,zp+2.4),(15,15,2.5),silver,ELECTRONICS,'pi',280,.6)
 box('Pi_RAM',(cx+22,-4,zp+1.6),(13,12,1.3),plastic,ELECTRONICS,'pi',280,.3)
 for x,name,sz in [(cx+29,'USB_C',(9,7,3)),(cx+14,'micro_HDMI_0',(7,5,3)),(cx+3,'micro_HDMI_1',(7,5,3))]:box('Pi_'+name,(x,-27,zp+2.2),sz,silver,ELECTRONICS,'pi',280,.3)
 box('Pi_CSI_connector',(cx+23,-9,zp+2.1),(3.5,22,2.5),white,ELECTRONICS,'pi',280,.3)
 box('Pi_GPIO_40pin',(cx+7,24,zp+5),(51,5,8),plastic,ELECTRONICS,'pi',280,.2)
 for i in range(20):
  for y in [22.73,25.27]:cyl(f'GPIO_pin_{i}_{y}',(cx-17+i*2.54,y,zp+6),(cx-17+i*2.54,y,zp+15),.32,gold,ELECTRONICS,'pi',280,n=6)
 # Nominal Waveshare PCB; connector and component locations are illustrative.
 zh=zp+D['hat_stack_height'];hc=cx+7
 hat=box('Waveshare_Servo_Driver_HAT_PCB_65x56p5',(hc,0,zh),(D['hat_pcb_length'],D['hat_pcb_width'],D['hat_pcb_thickness']),pcbblue,ELECTRONICS,'hat',325,.6);hat['dimension_source']='nominal public 65 x 56.5 mm PCB; offline unverified'
 box('HAT_GPIO_stackable_header',(cx+7,24,zh-8),(51,5,15),plastic,ELECTRONICS,'hat',325,.2)
 box('HAT_PCA9685',(hc,0,zh+1.7),(8,8,1.8),plastic,ELECTRONICS,'hat',325,.3)
 box('HAT_buck_inductor',(hc-19,5,zh+4),(8,8,6),darkmetal,ELECTRONICS,'hat',325,.4)
 box('HAT_VIN_screw_terminal',(hc-26,-9,zh+5),(9,12,8),wiregreen,ELECTRONICS,'hat',325,.4)
 for yy in [-12,-6]:cyl('HAT_VIN_screw_'+str(yy),(hc-26,yy,zh+8),(hc-26,yy,zh+9),1.5,silver,ELECTRONICS,'hat',325,n=16)
 for ch in range(16):
  x=hc-20+ch*2.54
  box('HAT_PWM_'+str(ch)+'_header',(x,-22,zh+2.3),(2.5,8,3),plastic,ELECTRONICS,'hat',325)
  for y in [-24.5,-22,-19.5]:cyl(f'HAT_PWM_{ch}_pin_{y}',(x,y,zh+2.5),(x,y,zh+8),.3,gold,ELECTRONICS,'hat',325,n=6)
 for i,x in enumerate([hc+19,hc-8]):cyl('HAT_capacitor_'+str(i),(x,9,zh+1),(x,9,zh+7),2.8,silver,ELECTRONICS,'hat',325)
 text3d('HAT_silkscreen','SERVO DRIVER HAT',(hc,-10,zh+1.1),2.2,white,ELECTRONICS,'hat',325)
 text3d('Pi_silkscreen','Raspberry Pi 4',(cx+12,-20,zp+1),2.0,white,ELECTRONICS,'pi',280)
 # Camera board perpendicular to the optical axis; position is explicitly uncertain.
 C=np.array([D['camera_'+a] for a in 'xyz']);a=math.radians(D['camera_pitch_deg']);forward=np.array([math.cos(a),0,-math.sin(a)]);up=np.array([math.sin(a),0,math.cos(a)]);left=np.array([0,1,0]);pc=C-forward*9
 # Local board axes: horizontal left/right, vertical up, normal forward.
 o=box('Camera_Module_2_nominal_PCB',pc,(D['camera_board_thickness'],D['camera_board_width'],D['camera_board_height']),green,ELECTRONICS,'camera',300,.4);o.rotation_euler[1]=a;o['estimated_variant']=True
 cyl('Camera_lens_barrel',C-forward*5,C+forward*1,4.2,plastic,ELECTRONICS,'camera',300)
 cyl('Camera_lens_glass',C+forward*.9,C+forward*1.2,3.3,glass,ELECTRONICS,'camera',300)
 for y in [-10.5,10.5]:
  for z in [-8.5,4.5]:
   q=pc+left*y+up*z;cyl('Camera_mount_M2_'+str(y)+'_'+str(z),q-forward*2,q+forward*2,1.5,silver,ELECTRONICS,'camera',300,n=16)
 # Small active-cooler fin block below the HAT, illustrative.
 box('Pi_cooler_base',(cx+4,-4,zp+5),(20,20,2),darkmetal,ELECTRONICS,'pi',280,.4)
 for i in range(8):box('Pi_cooler_fin_'+str(i),(cx-5+i*2.5,-4,zp+8),(.8,19,5),darkmetal,ELECTRONICS,'pi',280,.2)


def build_internal():
 # Hardware visible in photos; these illustrative dimensions never enter the fit.
 mx,my,mz=(A['motor_'+a] for a in 'xyz');L=A['motor_length'];r=A['motor_diameter']/2
 cyl('Motor_540_size_can',(mx-L/2,my,mz),(mx+L/2,my,mz),r,silver,INTERNAL,'motor',95,n=48)
 for x in [mx-L/2,mx+L/2]:cyl('Motor_endbell_'+str(x),(x-.8,my,mz),(x+.8,my,mz),r*.95,darkmetal,INTERNAL,'motor',95)
 # Blue heatsink wraps the upper and outboard half, with longitudinal fins.
 for j in range(13):
  a=math.radians(5+j*13);yy=my-math.cos(a)*(r+1);zz=mz+math.sin(a)*(r+1)
  o=box('Motor_blue_heatsink_fin_'+str(j),(mx-5,yy,zz),(22,1.1,5),blue,INTERNAL,'motor',95,.25);o.rotation_euler[0]=a-math.pi/2
 for j,a in enumerate([-.65,.65,2.5]):
  yy=my+r*math.cos(a);zz=mz+r*math.sin(a);o=box('Motor_vent_'+str(j),(mx+15,yy,zz),(8,1,4),black,INTERNAL,'motor',95,1);o.rotation_euler[0]=a
 bx,by,bz=(A['battery_'+a] for a in 'xyz');sz=[A['battery_'+a] for a in ['length','width','height']]
 wrap=material('Blue battery shrink wrap',(.009,.08,.62),.12,.3);box('LiPo_blue_wrapped_pack',(bx,by,bz),sz,wrap,INTERNAL,'battery',110,4)
 for yy in [by-6,by+6]:tube('Battery_retainer_rail_'+str(yy),[(bx-31,yy,bz+11),(bx,yy,bz+14),(bx+31,yy,bz+11)],1.5,plastic,INTERNAL,'battery',110)
 box('Battery_centre_strap',(bx,by,bz+13),(8,30,2),plastic,INTERNAL,'battery',110,.8)
 ex,ey,ez=(A['esc_'+a] for a in 'xyz');box('ESC_case',(ex,ey,ez),[A['esc_'+a] for a in ['length','width','height']],plastic,INTERNAL,'esc',125,1.3)
 label=material('ESC pale label',(.55,.57,.51),0,.8);box('ESC_label',(ex,ey,ez+7.6),(22,20,.2),label,INTERNAL,'esc',125)
 text3d('ESC_label_print','BRUSHED\nESC',(ex,ey-4,ez+7.8),2.5,black,INTERNAL,'esc',125)
 cyl('ESC_green_QC_sticker',(ex+8,ey+7,ez+7.7),(ex+8,ey+7,ez+7.9),3,wiregreen,INTERNAL,'esc',125)
 box('ESC_power_switch',(ex-9,ey+15,ez+1),(6,3,4),orange,INTERNAL,'esc',125,.5)
 sx,sy,sz=(A['servo_'+a] for a in 'xyz');box('Steering_servo',(sx,sy,sz),[A['servo_'+a] for a in ['length','width','height']],plastic,INTERNAL,'servo',125,1)
 cyl('Steering_servo_output',(sx+8,sy-6,sz+5),(sx+8,sy-12,sz+5),3,white,INTERNAL,'servo',125)
 box('Steering_servo_white_horn',(sx+8,sy-12,sz+5),(13,2.5,4),white,INTERNAL,'servo',125,1)
 tube('Steering_drag_link',[(sx+14,sy-12,sz+5),(D['wheelbase']-4,-26,D['wheel_radius']+5)],1.1,silver,INTERNAL,'servo',125)


def fasteners_and_wires():
 cx=D['rear_pin_x']+62.9+D['deck_offset_x'];zp=D['plate_top_z']+D['pi_standoff_height']+.8;zh=zp+D['hat_stack_height'];hc=cx+7
 for i,(x,y) in enumerate([(20.25,44.33),(0,49.67),(-20.25,44.33),(20.25,-44.33),(0,-49.67),(-20.25,-44.33)]):
  q=np.array(dt((x,y,7)));cyl('Deck_M2p5_screw_'+str(i),q-[0,0,11],q+[0,0,1],1.25,silver,FASTENERS,'fasteners',245,n=16);cyl('Deck_screw_head_'+str(i),q,q+[0,0,1.3],2.4,silver,FASTENERS,'fasteners',245,n=24)
  for sg in [-1,1]:tube('Deck_screw_cross_'+str(i)+'_'+str(sg),[q+[-1.2,sg*1.2,1.4],q+[1.2,-sg*1.2,1.4]],.16,darkmetal,FASTENERS,'fasteners',245)
 for x in [32,123]:
  for y in [-35,34]:cyl('Tub_fastener_'+str(x)+'_'+str(y),(x,y,D['rail_top_z']-.5),(x,y,D['rail_top_z']+1),2,silver,FASTENERS,'fasteners',145,n=16)
 # Electrical connectivity is represented both by geometry and object metadata.
 def cable(name,pts,mat,r=.65,net='',lift=350):
  o=tube(name,pts,r,mat,WIRING,'wiring',lift,True);o['electrical_net']=net;o['illustrative_routing_accuracy_mm']=10;return o
 # Motor leads: orange and black brushed-power outputs.
 for j,mat in enumerate([orange,black]):
  cable('ESC_to_motor_'+['orange','black'][j],[(80,-22+j*7,31),(95,-18+j*5,47),(104,4+j*4,44),(113,16+j*4,30)],mat,1.2,'ESC brushed output -> motor')
  cyl('Motor_bullet_connector_'+str(j),(96+j*5,-8+j*5,44),(104+j*5,0+j*5,44),2.2,gold,WIRING,'wiring',350)
 # Main 2-pin power and its housing.
 for j,mat in enumerate([red,black]):cable('Battery_main_2pin_'+['positive','negative'][j],[(95,20+j*3,A['battery_z']+2),(104,20+j*3,38),(115,12+j*3,38),(120,17+j*3,29)],mat,1.0,'Battery main 2-pin -> ESC')
 box('Battery_main_2pin_connector',(108,20,38),(9,7,6),black,WIRING,'wiring',350,1)
 # Balance red/black around the outside of the deck, then into VIN. Middle white is left disconnected.
 for j,mat in enumerate([red,black]):cable('Balance_'+['red_to_VIN_plus','black_to_VIN_minus'][j],[(64,32+j*2,A['battery_z']+2),(45,48+j*2,42),(35,57+j*2,72),(39,45+j*2,105),(hc-26,-7-j*4,zh+4)],mat,.65,'3-pin balance outer conductors -> HAT VIN')
 box('Balance_3pin_JST',(61,37,30),(8,4,5),white,WIRING,'wiring',350,.7)
 cable('Balance_middle_cell_wire_UNCONNECTED',[(64,35,A['battery_z']),(60,40,32),(57,44,35)],white,.5,'Middle balance cell wire intentionally not connected to VIN')
 # ch0 omits red +V. Signal orange and ground brown/black only.
 for j,mat in enumerate([orange,black]):cable('PWM0_ESC_'+['signal','ground_NO_red_power'][j],[(hc-20,-22+j*2,zh+8),(cx-15,-39+j*2,111),(cx+5,-56+j*2,77),(114,-43+j*2,46),(114,16+j*2,31)],mat,.5,'HAT PWM channel 0 -> ESC; red supply wire removed')
 for j,mat in enumerate([orange,red,black]):cable('PWM1_steering_'+str(j),[(hc-17.46,-24+j*2.5,zh+8),(cx+5,-40+j*2,105),(cx+31,-56+j*2,71),(116,-37+j*2,35)],mat,.48,'HAT PWM channel 1 -> steering servo')
 # Tail LED is explicitly an estimate, not an observed installation.
 tx,ty,tz=(D['tail_led_'+a] for a in 'xyz');ledmat=material('Estimated blue tail LED',(.005,.06,.8),.1,.18);ps=ledmat.node_tree.nodes.get('Principled BSDF');ps.inputs['Emission Color'].default_value=(.005,.04,1,1);ps.inputs['Emission Strength'].default_value=1.5
 box('Tail_LED_estimated_module',(tx+2,ty,tz),(2,14,12),plastic,TAIL,'tail',300,.5)
 cyl('Tail_LED_blue_ESTIMATE',(tx+1,ty,tz),(tx-5,ty,tz),2.5,ledmat,TAIL,'tail',300,n=32)
 for j,mat in enumerate([red,wiregreen,wireblue,black]):cable('Tail_LED_PWM_'+['ch2_R','ch3_G','ch4_B','common_ground'][j],[(hc-15+j*2.54,-22,zh+7),(cx-15,12+j*2,zh+15),(10,20+j*2,117),(tx+3,ty-4+j*2,tz)],mat,.42,'HAT ch2/ch3/ch4 RGB + ground -> estimated tail LED')
 # 15 mm white CSI ribbon with blue reinforced ends, a curved flat mesh.
 C=np.array([D['camera_'+a] for a in 'xyz']);path=np.array([[cx+23,-8,zp+3],[cx+24,-8,99],[cx+58,-8,125],[cx+90,-8,127],[cx+128,-8,123],C+[-8,-8,0]])
 from mathutils import geometry
 pts=[]
 # Catmull-Rom spline sampled without external packages.
 ext=np.vstack([path[0],path,path[-1]])
 for i in range(1,len(ext)-2):
  p0,p1,p2,p3=ext[i-1:i+3]
  for t in np.linspace(0,1,12,endpoint=False):pts.append(.5*((2*p1)+(-p0+p2)*t+(2*p0-5*p1+4*p2-p3)*t*t+(-p0+3*p1-3*p2+p3)*t*t*t))
 pts.append(path[-1]);vs=[]
 for q in pts:vs.extend([q+[0,-7.5,0],q+[0,7.5,0]])
 faces=[(i*2,i*2+1,i*2+3,i*2+2) for i in range(len(pts)-1)];o=mesh('CSI_white_15mm_ribbon',vs,faces,white,WIRING,'wiring',350,True);sol=o.modifiers.new('Ribbon thickness','SOLIDIFY');sol.thickness=.00015;o['electrical_net']='Raspberry Pi CSI -> camera module'
 for i,q in enumerate([path[0],path[-1]]):box('CSI_blue_stiffener_'+str(i),q,(5,15,.4),blue,WIRING,'wiring',350,.1)


def build_collision():
 R=D['wheel_radius'];W=D['wheel_width'];WB=D['wheelbase'];h=D['tub_width']/2
 for label,x in [('rear',0),('front',WB)]:
  for sg in [-1,1]:y=sg*D[label+'_track']/2;cyl('COLLISION_tyre_'+label+'_'+str(sg),(x,y-W/2,R),(x,y+W/2,R),R,None,COLLISION,'collision',0,n=24)
 poly_prism('COLLISION_tub',[tubxy(x,y) for x,y in [(22,-25),(40,-40.175),(120,-40.175),(141,-15),(141,15),(120,40.175),(40,40.175),(22,30)]],D['tub_bottom_z'],D['rail_top_z'],None,COLLISION,'collision')
 for part in ['adapter','plate']:
  if part=='adapter':corners=[(-30,-33.5,0),(30,-33.5,0),(30,163.3,0),(-30,163.3,0)];thick=4
  else:corners=[(-53.75,-55,12),(53.75,-55,12),(53.75,55,12),(-53.75,55,12)];thick=4
  vs=[dt((x,y,z+dz),part) for dz in [0,thick] for x,y,z in corners];mesh('COLLISION_'+part,vs,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],None,COLLISION,'collision')
 # Segmented simplified upright and rear bracket: closed beams along their CAD profile.
 for part,path in [('front',[(39,5.5),(48,5.5),(60,19.5),(108,19.5),(142,42),(153.5,84)]),('back',[(-39,5.5),(-49,5.5),(-62,19.5),(-81,19.5)])]:
  for i,(a,b) in enumerate(zip(path,path[1:])):
   va=np.array(dt((0,a[0],a[1])));vb=np.array(dt((0,b[0],b[1])));c=(va+vb)/2;dv=vb-va;o=box('COLLISION_'+part+'_'+str(i),c,(np.linalg.norm(dv)+2,54,3),None,COLLISION,'collision');o.rotation_euler[1]=-math.atan2(dv[2],dv[0])
 for o in COLLISION.objects:o.hide_render=True


def setup_scene():
 bpy.context.preferences.filepaths.save_version=0
 scene=bpy.context.scene;scene.unit_settings.system='METRIC';scene.unit_settings.length_unit='MILLIMETERS';scene.unit_settings.scale_length=1
 scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=16 if opts.quick else P['render']['samples'];scene.cycles.use_denoising=True;scene.cycles.denoiser='OPENIMAGEDENOISE';scene.cycles.preview_samples=8
 if hasattr(scene.cycles,'denoising_use_gpu'):scene.cycles.denoising_use_gpu=False
 scene.render.threads_mode='FIXED';scene.render.threads=8;scene.cycles.max_bounces=6;scene.cycles.diffuse_bounces=3;scene.cycles.glossy_bounces=3;scene.cycles.transparent_max_bounces=4
 scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGBA';scene.render.film_transparent=False
 scene.view_settings.view_transform='AgX';scene.view_settings.look='AgX - Medium High Contrast';scene.render.resolution_percentage=100;scene.render.bake.margin=4
 world=bpy.data.worlds.new('CC0 studio environment');scene.world=world;world.use_nodes=True;n=world.node_tree.nodes;l=world.node_tree.links;bg=n.get('Background');bg.inputs['Strength'].default_value=.2
 env=n.new('ShaderNodeTexEnvironment');env.image=bpy.data.images.load(str(ROOT/'inputs/assets_cc0/studio_small_09_2k.hdr'));l.new(env.outputs['Color'],bg.inputs['Color'])
 # Table texture in physical coordinates, scaled to approximately 60 cm per tile.
 wood=material('CC0 wood tabletop',(.15,.10,.06),0,.56);n=wood.node_tree.nodes;l=wood.node_tree.links;tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(ROOT/'inputs/assets_cc0/wood_table_001_diff_2k.jpg'));tc=n.new('ShaderNodeTexCoord');mapn=n.new('ShaderNodeMapping');mapn.inputs['Scale'].default_value=(1.5,1.5,1.5);l.new(tc.outputs['Object'],mapn.inputs['Vector']);l.new(mapn.outputs['Vector'],tex.inputs['Vector']);l.new(tex.outputs['Color'],n.get('Principled BSDF').inputs['Base Color'])
 rough=n.new('ShaderNodeTexImage');rough.image=bpy.data.images.load(str(ROOT/'inputs/assets_cc0/wood_table_001_rough_2k.jpg'));rough.image.colorspace_settings.name='Non-Color';l.new(mapn.outputs['Vector'],rough.inputs['Vector']);l.new(rough.outputs['Color'],n.get('Principled BSDF').inputs['Roughness'])
 ground=box('Studio_table',(90,0,-5),(3000,3000,10),wood,STUDIO,'studio');ground.parent=None
 for name,loc,power,size,color in [('Key_softbox',(250,350,600),5,.5,(1,.93,.83)),('Fill_softbox',(-200,-300,350),3,.4,(.78,.87,1)),('Rim_strip',(350,-120,450),5,.25,(1,1,1))]:
  ld=bpy.data.lights.new(name,'AREA');ld.energy=power;ld.shape='DISK';ld.size=size;ld.color=color;o=bpy.data.objects.new(name,ld);STUDIO.objects.link(o);o.location=Vector(loc)*M;o.rotation_euler=(Vector((.08,0,.08))-o.location).to_track_quat('-Z','Y').to_euler()
 camd=bpy.data.cameras.new('Studio_camera_50mm');cam=bpy.data.objects.new('Studio_camera_50mm',camd);STUDIO.objects.link(cam);scene.camera=cam;camd.lens=50;camd.sensor_width=36;camd.clip_start=.001;camd.clip_end=20
 return cam


def setcam(cam,loc,target,lens=50,ortho=None):
 cam.location=Vector(loc)*M;cam.rotation_euler=(Vector(target)*M-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.type='ORTHO' if ortho else 'PERSP';cam.data.lens=lens;cam.data.shift_x=cam.data.shift_y=0
 if ortho:cam.data.ortho_scale=ortho*M

def render(name,w=1200,h=1000,samples=None):
 s=bpy.context.scene;s.render.resolution_x=w;s.render.resolution_y=h;s.render.filepath=str(OUT/'renders'/name)
 if samples:s.cycles.samples=samples
 print('RENDER_BEGIN',name,flush=True);bpy.ops.render.render(write_still=True);print('RENDER_DONE',name,flush=True)

def hide_group(group,hide):
 for o in BASE.children_recursive:
  if o.get('stage_group')==group:o.hide_render=hide

def baseline_visibility(complete=True):
 for o in BASE.children_recursive:
  if o.type not in {'EMPTY'}:o.hide_render=o in list(COLLISION.objects)
 for c in [ELECTRONICS,TAIL,WIRING]:
  for o in c.objects:o.hide_render=not complete
 for o in GUIDES.objects:o.hide_render=True


def photo_overlays():
 s=bpy.context.scene;fit=json.loads((OUT/'analysis/fit.json').read_text());oldcam=s.camera;camd=bpy.data.cameras.new('Photo_solved_camera');cam=bpy.data.objects.new('Photo_solved_camera',camd);STUDIO.objects.link(cam);s.camera=cam;camd.type='PERSP';camd.sensor_fit='HORIZONTAL';camd.sensor_width=36;camd.clip_start=.001;camd.clip_end=20
 oldsamples=s.cycles.samples;s.cycles.samples=16 if opts.quick else 24;s.render.film_transparent=True
 ground=bpy.data.objects['Studio_table'];ground.hide_render=True
 for key in ['3','5','6','8','9','11','12']:
  po=fit['poses'][key];r=np.array(po['rvec']);theta=np.linalg.norm(r);axis=Vector(r/theta);R=Matrix.Rotation(theta,3,axis);t=Vector(po['tvec_mm'])*M;C=-(R.transposed()@t);rot=R.transposed()@Matrix.Diagonal((1,-1,-1));cam.matrix_world=rot.to_4x4();cam.location=C
  w,h=po['size'];camd.lens=po['K'][0][0]*36/w;camd.shift_x=camd.shift_y=0
  baseline_visibility(False)
  for o in DECK.objects:o.hide_render=not po['deck']
  # Physical deck screws are present only where the deck is installed.
  for o in FASTENERS.objects:o.hide_render=(not po['deck']) and o.name.startswith('Deck_')
  s.render.resolution_x=w;s.render.resolution_y=h;s.render.filepath=str(OUT/'overlays'/f'model_{int(key):02}.png')
  print('OVERLAY_RENDER',key,flush=True);bpy.ops.render.render(write_still=True)
 ground.hide_render=False;s.render.film_transparent=False;s.cycles.samples=oldsamples;s.camera=oldcam;baseline_visibility(True)


def ortho_views(cam):
 baseline_visibility(True)
 # Clean technical views use a neutral background and no table grain.
 s=bpy.context.scene;ground=bpy.data.objects['Studio_table'];ground.hide_render=True;s.render.film_transparent=True;old=ground.data.materials[0];neutral=material('Technical ground',(.55,.58,.6),0,.8);ground.data.materials[0]=neutral
 for name,loc,target,scale in [('front',(650,0,80),(85,0,80),300),('side',(85,-650,80),(85,0,80),320),('top',(85,0,750),(85,0,0),330),('iso',(460,380,350),(85,0,65),340)]:
  setcam(cam,loc,target,ortho=scale);render('view_'+name+'.png',1200,1000,24)
 ground.data.materials[0]=old;ground.hide_render=False;s.render.film_transparent=False


def export_assets():
 baseline_visibility(True);scene=bpy.context.scene
 resolved=json.loads(json.dumps(P))
 for key in ['plate_top_z','ground_clearance','wheel_diameter','overall_width']:
  resolved['dimensions'][key]['value']=round(D[key],4)
 sim=resolved['simulator']
 for key in ['wheelbase','front_track','rear_track','wheel_radius','wheel_width']:sim[key+'_m']=D[key]/1000
 sim['camera_position_m']=[D['camera_'+a]/1000 for a in 'xyz'];sim['camera_pitch_deg']=D['camera_pitch_deg'];sim['camera_pitch_rad']=math.radians(D['camera_pitch_deg'])
 (OUT/'piracer_params.yaml').write_text(json.dumps(resolved,indent=2)+'\n');(OUT/'simulator_params.yaml').write_text(json.dumps(sim,indent=2)+'\n')
 # Export only vehicle meshes/curves/markers; no stage, camera, light or collision.
 bpy.ops.object.select_all(action='DESELECT')
 for o in [BASE]+list(BASE.children_recursive):
  if o not in list(COLLISION.objects):o.select_set(True)
 bpy.context.view_layer.objects.active=BASE
 bpy.ops.export_scene.gltf(filepath=str(OUT/'piracer.glb'),export_format='GLB',use_selection=True,export_apply=True,export_extras=True,export_cameras=False,export_lights=False,export_animations=False)
 bpy.ops.object.select_all(action='DESELECT')
 for o in COLLISION.objects:o.hide_set(False);o.hide_render=False;o.select_set(True)
 if len(COLLISION.objects):bpy.context.view_layer.objects.active=list(COLLISION.objects)[0]
 bpy.ops.wm.stl_export(filepath=str(OUT/'piracer_collision.stl'),export_selected_objects=True,apply_modifiers=True,global_scale=1.0,ascii_format=False)
 bpy.ops.object.select_all(action='DESELECT')
 for o in COLLISION.objects:o.hide_set(True);o.hide_render=True
 BASE.select_set(True);bpy.context.view_layer.objects.active=BASE
 # Package assets so the blend opens with all PBR lighting/textures offline.
 for screen in bpy.data.screens:
  for area in screen.areas:
   if area.type=='VIEW_3D':
    sp=area.spaces.active;sp.clip_start=.001;sp.region_3d.view_location=(.09,0,.075);sp.region_3d.view_distance=.5;sp.region_3d.view_rotation=scene.camera.rotation_euler.to_quaternion()
 bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'piracer.blend'),compress=True)
 manifest={'objects':len([BASE]+list(BASE.children_recursive)),'mesh_objects':len([o for o in BASE.children_recursive if o.type=='MESH']),'collision_objects':len(COLLISION.objects),'scene_units':'m','base_link':[0,0,0],'camera_link_m':list(bpy.data.objects['camera_link'].location),'CPU_only':scene.cycles.device=='CPU','collections':[c.name for c in bpy.data.collections]}
 (OUT/'analysis/model_manifest.json').write_text(json.dumps(manifest,indent=2))


def stage_renders(cam):
 # All three panels use this exact perspective camera, lens and framing.
 # High enough target / framing accommodates the +Z exploded assembly.
 baseline_visibility(True);setcam(cam,(760,650,520),(90,0,190),lens=50)
 s=bpy.context.scene;s.cycles.samples=16 if opts.quick else 40
 baseline_visibility(False);render('stage_1_normal.png',1440,1200)
 baseline_visibility(True)
 # Pull every physical component up the assembly axis; no dimensional data changes.
 originals={o.name:o.location.copy() for o in BASE.children_recursive if o.type!='EMPTY' and o not in list(COLLISION.objects)}
 for name,pos in originals.items():
  o=bpy.data.objects[name];o.location.z+=o.get('assembly_lift_mm',10)*M
 # A dashed drop-line for every discrete part, from its original local centre.
 guide_mat=material('Assembly guide graphite',(.12,.19,.24),0,.7)
 for name,pos in originals.items():
  o=bpy.data.objects[name];lift=o.get('assembly_lift_mm',10)
  if lift<=0:continue
  if o.type=='MESH':local=sum((Vector(x) for x in o.bound_box),Vector())/8;anchor=o.matrix_world@local;anchor.z-=lift*M
  elif o.type=='CURVE':
   # Each cable's first control point is its mount/end point.
   sp=o.data.splines[0];q=sp.bezier_points[0].co if sp.type=='BEZIER' else Vector(sp.points[0].co[:3]);anchor=o.matrix_world@q;anchor.z-=lift*M
  else:anchor=Vector(pos)
  for z in np.arange(0,lift,8):
   a=np.array(anchor)*1000+[0,0,z];b=np.array(anchor)*1000+[0,0,min(z+3,lift)];cyl('Guide_'+name+'_'+str(int(z)),a,b,.16,guide_mat,GUIDES,'guides',n=6)
 bpy.ops.object.select_all(action='DESELECT')
 for o in GUIDES.objects:o.select_set(True)
 if len(GUIDES.objects):
  bpy.context.view_layer.objects.active=list(GUIDES.objects)[0];bpy.ops.object.join();bpy.context.object.name='Dashed_assembly_guides_all_parts'
 render('stage_2_exploded.png',1440,1200)
 for name,pos in originals.items():bpy.data.objects[name].location=pos
 for o in GUIDES.objects:o.hide_render=True
 baseline_visibility(True);render('stage_3_complete.png',1440,1200)
 setcam(cam,(430,370,330),(95,0,74),lens=50);render('hero_complete.png',1800,1350,48 if not opts.quick else 16)
 # Keep a composed, assembled view when opening the scene.


reset();DIM=coll('01_DIMENSIONAL');CHASSIS=coll('Chassis_and_tub',DIM);WHEELS=coll('Wheels_metric',DIM);SUSP=coll('Suspension',DIM);DECK=coll('PiMount_exact_CAD',DIM);ELECTRONICS=coll('Boards_nominal',DIM)
ASSEMBLY=coll('02_COMPLETED_ASSEMBLY_ILLUSTRATIVE');INTERNAL=coll('Motor_battery_ESC_servo',ASSEMBLY);FASTENERS=coll('Fasteners',ASSEMBLY);WIRING=coll('Wiring_documented_nets',ASSEMBLY);TAIL=coll('Tail_LED_estimated',ASSEMBLY)
MARKERS=coll('03_LINKS_AND_ESTIMATES');COLLISION=coll('90_COLLISION');STUDIO=coll('99_STUDIO');GUIDES=coll('Exploded_guides',STUDIO)
BASE=bpy.data.objects.new('base_link',None);MARKERS.objects.link(BASE);BASE.empty_display_type='ARROWS';BASE.empty_display_size=.05;BASE['origin']='rear axle centre on ground';BASE['axes']='x forward, y left, z up';BASE['parameter_file']='piracer_params.yaml'
matsetup();build_dimensional();build_internal();fasteners_and_wires();build_collision();cam=setup_scene();baseline_visibility(True)
setcam(cam,(430,370,330),(95,0,74),lens=50)
# The requested order: dimension model, overlays, then assembly illustrations.
if opts.mode in ['build','all','overlays']:
 export_assets();photo_overlays();ortho_views(cam)
if opts.mode in ['finish','all','renders']:stage_renders(cam)
if opts.mode!='overlays':export_assets()
print('BUILD_COMPLETE',opts.mode,flush=True)
