"""Astra 'Lifeboat' removable FDM bodywork. Offline, mm geometry, CPU Blender.
Run: ./run_blender.sh out_bodywork/build_bodywork.py -- [--renders] [--variant astra|fable|roll4]
Preferred contained-runtime runner: out_bodywork/run_blender.sh out_bodywork/build_bodywork.py -- --renders
All dimensional inputs are in P, tagged; derived dimensions inherit CAD/calculation status.
Numbers used only as array indices, signs, topology, numerical algorithms or unit conversion are not dimensions.
"""
import argparse, json, math, struct, sys, hashlib, faulthandler

from pathlib import Path
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix

OUT=Path(__file__).resolve().parent; ROOT=OUT.parent; MODEL=ROOT/'model'
P={}
OVERRIDES={}
if '--parameters' in sys.argv:
 OVERRIDES=json.loads(Path(sys.argv[sys.argv.index('--parameters')+1]).read_text())
def par(name,value,tag,unit='mm',note=''):
 value=OVERRIDES.get(name,value)
 P[name]={'value':value,'tag':tag,'unit':unit,'note':note};return value
# Fixed common shell: conservative across supplied variants; dimensions are design choices, not measurements.
REAR=par('REAR_X',-50.,'estimate'); FRONT=par('FRONT_X',242.,'estimate')
SPLIT=par('MODULE_SPLIT_X',104.,'estimate'); SIDE=par('SIDE_CENTRE_Y',82.,'estimate')
BOTTOM=par('SKIRT_BOTTOM_Z',30.,'estimate'); ROOF=par('ROOF_CENTRE_Z',168.,'estimate')
WALL=par('LOADED_WALL',2.4,'estimate'); RIM=par('BORDER_WIDTH',3.2,'estimate')
RIB=par('GRILLE_RIB_WIDTH',2.4,'estimate'); PITCH=par('GRILLE_PITCH',16.,'estimate')
CROSS=par('CROSS_RIB_PITCH',84.,'estimate'); CHAMFER=par('FIRST_LAYER_CHAMFER',.2,'estimate')
WHEEL_CLEAR_Z=par('WHEEL_ARCH_TOP_Z',80.,'estimate')
REAR_ARCH_START=par('REAR_ARCH_START_X',-37.,'estimate'); REAR_ARCH_END=par('REAR_ARCH_END_X',36.,'estimate')
FRONT_ARCH_START=par('FRONT_ARCH_START_X',108.,'estimate'); FRONT_ARCH_END=par('FRONT_ARCH_END_X',202.,'estimate')
NOSE_LOW_TOP=par('LOW_BUMPER_TOP_Z',49.,'estimate'); EYEBROW_BOTTOM=par('EYEBROW_BOTTOM_Z',154.,'estimate')
SLIP=par('SLIP_ALLOWANCE',.2,'estimate'); M3_BORE=par('M3_CLEARANCE_DIAMETER',3.4,'CAD')
NUT_AF=par('M3_NYLON_NUT_AF',5.5,'CAD',note='Confirm purchased polymer hardware'); NUT_T=par('M3_NYLON_NUT_THICKNESS',2.4,'CAD')
CLEAT=par('CLEAT_SIZE',12.,'estimate'); CLEAT_LEG=par('CLEAT_LEG',2.4,'estimate')
POCKET_EXIT=par('POCKET_EXIT_OVERTRAVEL',.04,'estimate',note='Boolean exit outside nut mouth; never subtract from bearing wall')
BOSS=par('NUT_BOSS_SIZE',11.4,'estimate'); BOSS_H=par('NUT_BOSS_HEIGHT',2.6,'estimate')
SPLICE_L=par('SPLICE_LENGTH',36.,'estimate'); SPLICE_W=par('SPLICE_WIDTH',12.,'estimate')
CLAMP_XS=par('CLAMP_GLOBAL_X',[44.,44.,76.,114.],'estimate')
CLAMP_GRIP=par('CLAMP_GRIP_INNER_Y',47.75,'estimate'); CLAMP_BOLT_Y=par('CLAMP_BOLT_Y',60.75,'estimate')
CLAMP_WIDTH=par('CLAMP_WIDTH_X',11.4,'estimate'); CLAMP_T=par('CLAMP_JAW_T',3.,'estimate')
MOUNT_Z=par('REMOVAL_BOLT_Z',94.,'estimate'); MOUNT_OUTER=SIDE-WALL/2-SLIP
MOUNT_PAD=par('MOUNT_PAD_SIZE',12.,'estimate')
MAX_BED=par('BED_EDGE',180.,'estimate'); NOZZLE=par('NOZZLE',.4,'estimate'); LAYER=par('LAYER',.2,'estimate')
PERIMETERS=par('PERIMETERS',4,'estimate','count'); INFILL=par('INFILL',1.,'estimate','fraction', 'Thin grilles solid; conservative solid mass for every part, no infill discount')
PETG=par('PETG_DENSITY',1.27,'estimate','g/cm3'); PLA=par('PLA_DENSITY',1.24,'estimate','g/cm3')
MASS_TARGET=par('MASS_TARGET',120.,'estimate','g'); FASTENER_MASS=par('NYLON_SCREW_NUT_PAIR_MASS',.22,'guess','g')
DEFLECT=par('CONTACT_DEFLECTION_ALLOWANCE',3.,'estimate',note='Kinematic allowance, not an FEA/crash prediction')
SIDE_MARGIN=par('IMPACTOR_FRONT_SIDE_MARGIN',5.,'estimate'); TOP_MARGIN=par('IMPACTOR_ROOF_MARGIN',10.,'estimate')
SPHERE_D=par('SPHERE_DIAMETER',40.,'estimate'); EDGE_D=par('EDGE_CAPSULE_DIAMETER',15.,'estimate')
EDGE_LENGTH=par('EDGE_CAPSULE_LENGTH',60.,'estimate'); LOCK=par('STEERING_LOCK',35.,'guess','deg')
BUMP=par('SUSPENSION_BUMP',12.,'guess'); DROOP=par('SUSPENSION_DROOP',8.,'guess'); MOTION_PAD=par('MOTION_XY_ALLOWANCE',3.,'guess')
GROUND_MIN=par('MIN_GROUND_CLEARANCE',22.,'estimate'); FOV_H=par('FOV_HORIZONTAL',120.,'estimate','deg'); FOV_V=par('FOV_VERTICAL',80.,'estimate','deg'); FOV_PAD=par('FOV_HALF_ANGLE_MARGIN',5.,'estimate','deg')
DECK_RANGE=par('PLATE_TOP_RANGE',[55.,80.],'photo_fit'); LENS_RANGE=par('LENS_HEIGHT_RANGE',[111.,136.],'photo_fit'); TYRE_RANGE=par('TYRE_WIDTH_RANGE',[17.,27.],'photo_fit')
RENDER_RES=par('RENDER_RESOLUTION',[1250,1000],'estimate','pixels'); SAMPLES=par('RENDER_SAMPLES',24,'estimate','count')
ROOF_JOINT_X=par('ROOF_JOINT_X',[-20.,70.,140.,232.],'estimate')
SIDE_JOINT_Z=par('SIDE_JOINT_Z',[114.,146.],'estimate')
TAIL_JOINT_Z=par('TAIL_JOINT_Z',[48.,144.],'estimate')
NOSE_JOINT_Z=par('NOSE_JOINT_Z',[40.,160.],'estimate')
ROOF_SPLICE_Y=par('ROOF_SPLICE_Y',58.,'estimate')
BRIDGE_OFFSET=par('REAR_BRIDGE_BELOW_REMOVAL_BOLT',5.,'estimate')
FORWARD_BRIDGE_Z=par('FORWARD_BRIDGE_Z',150.,'estimate')
BRACE_DROP=par('FORWARD_BRACE_DROP',12.,'estimate')
FIT_PLATE=par('FIT_PLATE_TOP_Z',None,'guess',note='Optional clamp-jaw height override only; does not settle/reroute source electronics. Recheck physical fit.')
FIT_ROLL=par('FIT_DECK_ROLL_DEG',None,'guess','deg',note='Optional clamp-jaw roll override; retained shell uses conservative envelope.')
CONTACT_WIRE=par('RENDER_CONTACT_WIRE_WIDTH',.6,'estimate'); PATH_RADIUS=par('RENDER_PATH_RADIUS',.45,'estimate')
STUDIO_LIGHTS=par('STUDIO_LIGHTS',[[[160,-250,550],15,400],[[100,360,400],10,300],[[-270,-50,300],8,250]],'estimate','mm,W,mm')
arg=argparse.ArgumentParser();arg.add_argument('--renders',action='store_true');arg.add_argument('--variant',choices=['astra','fable','roll4'],default='astra');arg.add_argument('--parameters',help='JSON overrides of P values, dimensions retain estimate provenance'); opts=arg.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
# Primary disputed parameters are kept in the source model and explicitly extracted for checks;
# edits to fixed shell constants can be made here. CLI JSON overrides applied before derived build in a re-exec.
if set(OVERRIDES)-set(P): raise ValueError('Unknown overrides: '+str(set(OVERRIDES)-set(P)))
M=.001
for d in ['stl','renders','analysis']: (OUT/d).mkdir(exist_ok=True)
PARTS=[]; CAR=[]; HOLES=[]; PRIMITIVES=[]; manifest=[]

def material(name,col):
 m=bpy.data.materials.new(name);m.diffuse_color=(*col,1);m.use_nodes=True
 p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*col,1);p.inputs['Roughness'].default_value=.78
 return m

def mm_vertices(o):
 dg=bpy.context.evaluated_depsgraph_get();e=o.evaluated_get(dg);me=e.to_mesh()
 a=np.array([tuple(o.matrix_world@v.co) for v in me.vertices])*1000
 tris=[];me.calc_loop_triangles()
 for f in me.loop_triangles: tris.append(tuple(f.vertices))
 e.to_mesh_clear();return a,np.array(tris,dtype=np.int32)

def mesh(name,vs,fs,mat=None):
 me=bpy.data.meshes.new(name);me.from_pydata((np.array(vs)*M).tolist(),[],fs);me.update()
 o=bpy.data.objects.new(name,me);bpy.context.scene.collection.objects.link(o)
 if mat:o.data.materials.append(mat)
 return o

def activate(o):
 bpy.ops.object.select_all(action='DESELECT');o.select_set(True);bpy.context.view_layer.objects.active=o

def boolean(a,b,op='DIFFERENCE'):
 activate(a);m=a.modifiers.new('manufacturing_'+op,'BOOLEAN');m.operation=op;m.solver='EXACT';m.object=b
 bpy.ops.object.modifier_apply(modifier=m.name);bpy.data.objects.remove(b,do_unlink=True)

def box(name,lo,hi,mat=None):
 lo=np.array(lo);hi=np.array(hi)
 vs=[(x,y,z) for x in [lo[0],hi[0]] for y in [lo[1],hi[1]] for z in [lo[2],hi[2]]]
 fs=[(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]
 return mesh(name,vs,fs,mat)

def prism(name,poly,low,high,axis=2,mat=None):
 # Extrude in third coordinate; cyclic permutation preserves handedness.
 def xyz(a,b,c): return (c,a,b) if axis==0 else ((b,c,a) if axis==1 else (a,b,c))
 n=len(poly);vs=[xyz(x,y,z) for z in [low,high] for x,y in poly]
 fs=[tuple(reversed(range(n))),tuple(range(n,n*2))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
 return mesh(name,vs,fs,mat)

def hole(o,center,axis=2,depth=50.,nut=False,teardrop=False,print_up=None):
 r=(NUT_AF+SLIP)/(2*math.cos(math.pi/6)) if nut else M3_BORE/2
 n=6 if nut else 24
 poly=[(r*math.cos(a*2*math.pi/n),r*math.sin(a*2*math.pi/n)) for a in range(n)]
 if teardrop and not nut:
  poly=[(r*math.cos(a),r*math.sin(a)) for a in np.linspace(math.pi/4,7*math.pi/4,23)]+[(r*math.sqrt(2),0)]
 if teardrop and not nut and (axis==0 or (axis==1 and print_up==0)):
  poly=[(-v,u) for u,v in poly]
 # profile axes follow prism mapping
 c=np.array(center);idx=[1,2,0] if axis==0 else ([2,0,1] if axis==1 else [0,1,2])
 poly=[(u+c[idx[0]],v+c[idx[1]]) for u,v in poly]
 b=prism('cutter',poly,c[axis]-depth/2,c[axis]+depth/2,axis)
 boolean(o,b)
 if nut and print_up is not None:
  lo=np.array(center)-r;hi=np.array(center)+r
  lo[axis]=center[axis]-depth/2;hi[axis]=center[axis]+depth/2
  lo[print_up]=center[print_up];hi[print_up]=center[print_up]+CLEAT*2
  boolean(o,box('open_top_nut_channel',lo,hi))

def register(o,name,orientation='xy',kind='panel',qty=1):
 print('PART',name,flush=True)
 o.name='BW_'+name;o['bodywork']=True;o['part_id']=name;o['kind']=kind
 o['print_orientation']=orientation;o['qty']=qty;PARTS.append(o)
 return o

def panel(name,u0,u1,v0,v1,normal,c,inside,holes=(),vertical=False,solid=False):
 """Watertight union of rectilinear cells; exact grille openings, no convex-hull shortcut.
 u,v mappings: side=x,z (normal y); roof=x,y (normal z); end=y,z (normal x).
 """
 ux={u0,u1,u0+RIM,u1-RIM};vy={v0,v1,v0+RIM,v1-RIM}
 for x in np.arange(u0+RIM+PITCH,u1-RIM,PITCH): ux.update((x-RIB/2,x+RIB/2))
 for z in np.arange(v0+RIM+CROSS,v1-RIM,CROSS):vy.update((z-RIB/2,z+RIB/2))
 if normal=='y':
  for x in [REAR_ARCH_START,REAR_ARCH_END,FRONT_ARCH_START,FRONT_ARCH_END]:
   if u0<x<u1: ux.update([x,max(u0,x-RIM),min(u1,x+RIM)])
  vy.update([WHEEL_CLEAR_Z,WHEEL_CLEAR_Z+RIM])
 # Mount and joint pads must be present, with rib ties to adjacent grille bars.
 for x,z in holes:
  ux.update([max(u0,x-MOUNT_PAD/2),min(u1,x+MOUNT_PAD/2)])
  vy.update([max(v0,z-MOUNT_PAD/2),min(v1,z+MOUNT_PAD/2),max(v0,z-RIB/2),min(v1,z+RIB/2)])
  ux.update([max(u0,x-PITCH/2-RIB),min(u1,x+PITCH/2+RIB)])
 us=sorted(set(round(t,6) for t in ux if u0<=t<=u1));vs=sorted(set(round(t,6) for t in vy if v0<=t<=v1))
 cells=set()
 def allowed(u,v):
  if normal=='y':return not ((REAR_ARCH_START<u<REAR_ARCH_END or FRONT_ARCH_START<u<FRONT_ARCH_END) and v<WHEEL_CLEAR_Z)
  return True
 def full(u,v):
  if solid:return True
  if min(u-u0,u1-u,v-v0,v1-v)<RIM:return True
  if normal=='y':
   if WHEEL_CLEAR_Z<=v<=WHEEL_CLEAR_Z+RIM:return True
   if v<WHEEL_CLEAR_Z+RIM and any(abs(u-e)<RIM for e in [REAR_ARCH_START,REAR_ARCH_END,FRONT_ARCH_START,FRONT_ARCH_END]):return True
  if any(abs(u-x)<MOUNT_PAD/2 and abs(v-z)<MOUNT_PAD/2 for x,z in holes): return True
  if any(abs(u-x)<PITCH/2+RIB and abs(v-z)<RIB/2 for x,z in holes): return True
  return any(abs(u-x)<RIB/2 for x in np.arange(u0+RIM+PITCH,u1-RIM,PITCH)) or any(abs(v-z)<RIB/2 for z in np.arange(v0+RIM+CROSS,v1-RIM,CROSS))
 for i in range(len(us)-1):
  for j in range(len(vs)-1):
   u=(us[i]+us[i+1])/2;v=(vs[j]+vs[j+1])/2
   if allowed(u,v) and full(u,v):cells.add((i,j))
 verts=[];faces=[];index={}
 def coord(u,v,w):
  return (u,w,v) if normal=='y' else ((w,u,v) if normal=='x' else (u,v,w))
 def add(points):
  inds=[]
  for p in points:
   p=tuple(round(a,7) for a in p)
   if p not in index:index[p]=len(verts);verts.append(p)
   inds.append(index[p])
  if len(set(inds))>=3:faces.append(tuple(inds))
 lo=c-WALL/2;hi=c+WALL/2
 for i,j in cells:
  a,b=us[i:i+2];d,e=vs[j:j+2]
  q=[(a,d),(b,d),(b,e),(a,e)]
  add([coord(u,v,lo) for u,v in reversed(q)]);add([coord(u,v,hi) for u,v in q])
  for di,dj,k in [(0,-1,0),(1,0,1),(0,1,2),(-1,0,3)]:
   if (i+di,j+dj) not in cells:
    u,v=q[k];uu,vv=q[(k+1)%4]
    add([coord(u,v,lo),coord(uu,vv,lo),coord(uu,vv,hi),coord(u,v,hi)])
  vmin=coord(a,d,lo);vmax=coord(b,e,hi)
  PRIMITIVES.append({'part':name,'lo':list(np.minimum(vmin,vmax)),'hi':list(np.maximum(vmin,vmax)),'type':'panel_cell'})
 o=mesh(name,verts,faces,orange if 'bumper' in name or 'eyebrow' in name else teal)
 print('PANEL_MESH',name,len(verts),len(faces),flush=True)
 # Correct normals, dissolve internal coplanar edges before subsequent booleans.
 bm=bmesh.new();bm.from_mesh(o.data);bmesh.ops.recalc_face_normals(bm,faces=bm.faces)
 bmesh.ops.dissolve_limit(bm,angle_limit=.0001,verts=bm.verts,edges=bm.edges);bm.to_mesh(o.data);bm.free()
 axis={'x':0,'y':1,'z':2}[normal]
 for u,v in holes:
  print('PANEL_HOLE',name,u,v,flush=True)
  center=coord(u,v,c);hole(o,center,axis=axis,depth=WALL*4)
 # A chamfer is applied to actual outer/grille edges, all nominal loaded sections remain WALL.
 activate(o);bev=o.modifiers.new('First layer and edge chamfers CAD','BEVEL');bev.width=CHAMFER*M;bev.segments=1
 bev.affect='EDGES';bev.limit_method='ANGLE';bev.angle_limit=math.radians(30);bpy.ops.object.modifier_apply(modifier=bev.name)
 return register(o,name,{'x':'yz','y':'xz','z':'xy'}[normal])


def cleat(name,corner,basis):
 # Local +x/+y legs meet at origin, extend positive; thickness WALL, height CLEAT.
 # Captive nuts sit behind each leg, with side-loading slots open toward local +z.
 a=box(name,[0,0,0],[CLEAT,CLEAT_LEG,CLEAT],dark)
 b=box('leg',[0,0,0],[CLEAT_LEG,CLEAT,CLEAT],dark);boolean(a,b,'UNION')
 for axis in [0,1]:
  ctr=[CLEAT/2,CLEAT/2,CLEAT/2];ctr[axis]=CLEAT_LEG+BOSS_H/2
  lo=np.array(ctr)-BOSS/2;hi=np.array(ctr)+BOSS/2;lo[axis]=CLEAT_LEG;hi[axis]=CLEAT_LEG+BOSS_H;lo[2]=0.
  boolean(a,box('boss',lo,hi),'UNION')
  ctr[axis]=(CLEAT_LEG+BOSS_H)/2;hole(a,ctr,axis=axis,depth=CLEAT*3,teardrop=True)
  ctr[axis]=CLEAT_LEG+BOSS_H/2+POCKET_EXIT/2;hole(a,ctr,axis=axis,depth=BOSS_H+POCKET_EXIT,nut=True,print_up=2)
 # Mesh world transform, preserving flat external leg faces.
 v=np.array([tuple(p.co) for p in a.data.vertices])*1000
 B=np.array(basis).T;v=v@B.T+np.array(corner)
 for p,co in zip(a.data.vertices,v):p.co=Vector(co*M)
 a.data.update();a['print_basis']=B.flatten().tolist()
 return register(a,name,'custom_cleat','cleat')

def splice(name,center,normal):
 axis={'y':1,'z':2}[normal];c=np.array(center)
 sz=np.array([SPLICE_L,SPLICE_W,WALL]) if axis==2 else np.array([SPLICE_L,WALL,SPLICE_W])
 a=box(name,c-sz/2,c+sz/2,dark)
 for off in [-SPLICE_L/3,SPLICE_L/3]:
  ctr=c.copy();ctr[0]+=off
  inside=-1 if axis==2 or c[1]>0 else 1
  bc=ctr.copy();bc[axis]+=inside*(WALL+BOSS_H)/2
  bs=np.full(3,BOSS);bs[axis]=BOSS_H
  boolean(a,box('splice_nutboss',bc-bs/2,bc+bs/2),'UNION')
  hole(a,ctr,axis=axis,depth=WALL*8)
  nutctr=bc.copy();nutctr[axis]+=inside*POCKET_EXIT/2
  hole(a,nutctr,axis=axis,depth=BOSS_H+POCKET_EXIT,nut=True)
  a['print_sign']=inside
 return register(a,name,'xy' if axis==2 else 'xz','splice')


def deck_data(variant):
 folder={'astra':'out','fable':'out_fable','roll4':'out_roll4'}[variant]
 src=json.loads((MODEL/folder/'piracer_params.yaml').read_text());D={k:v['value'] for k,v in src['dimensions'].items()}
 if FIT_PLATE is not None:D['deck_bottom_z']+=FIT_PLATE-D['plate_top_z']
 if FIT_ROLL is not None:D['deck_roll_deg']=FIT_ROLL
 pitch=math.radians(D['deck_pitch_deg']);roll=math.radians(D.get('deck_roll_deg',0))
 Ry=np.array([[math.cos(pitch),0,-math.sin(pitch)],[0,1,0],[math.sin(pitch),0,math.cos(pitch)]])
 Rx=np.array([[1,0,0],[0,math.cos(roll),-math.sin(roll)],[0,math.sin(roll),math.cos(roll)]])
 return D,Ry@Rx,np.array([D['rear_pin_x']+D['body_pin_pitch']/2+D['deck_offset_x'],0,D['deck_bottom_z']])

def mounts(variant):
 """Side-edge jaws on the existing PiMount plate, not the occupied adapter-bar ends.
 All fasteners are outside the plate. No drilled holes or PCB loads. Asymmetric x choices
 avoid the actual ribbon/PWM route and wheels; upper bridge is common shell datum.
 """
 D,R,t=deck_data(variant);made=[]
 for k,(x,sign) in enumerate(zip(CLAMP_XS,[1,-1,-1,-1])):
   local_x=(x-t[0])/R[0,0]
   def dz(y,z):return (R@np.array([local_x,sign*y,z])+t)[2]
   bar_top=D['adapter_thickness']+D['plate_thickness'];bar_bottom=D['adapter_thickness']
   bottom=dz(CLAMP_BOLT_Y,bar_bottom);top=dz(CLAMP_BOLT_Y,bar_top)
   y0=CLAMP_GRIP;y1=MOUNT_OUTER;knee=CLAMP_BOLT_Y+MOUNT_PAD/2
   z0=dz(y0,bar_top)+SLIP;knee_z=dz(knee,bar_top)+SLIP;bridge_z=MOUNT_Z-BRIDGE_OFFSET
   poly=[(y0,z0),(knee,knee_z),(knee,bridge_z),(y1,bridge_z),(y1,MOUNT_Z+MOUNT_PAD/2),
         (y1-CLAMP_T,MOUNT_Z+MOUNT_PAD/2),(y1-CLAMP_T,bridge_z+CLAMP_T),(knee-CLAMP_T,bridge_z+CLAMP_T),
         (knee-CLAMP_T,knee_z+CLAMP_T),(y0,z0+CLAMP_T)]
   if sign<0:poly=[(-y,z) for y,z in reversed(poly)]
   a=prism('upper',poly,x-CLAMP_WIDTH/2,x+CLAMP_WIDTH/2,0,dark)
   hole(a,[x,sign*CLAMP_BOLT_Y,top],2,depth=CLAMP_T*8,teardrop=True)
   bc=[x,sign*(y1-CLAMP_T-BOSS_H/2),MOUNT_Z];sz=np.array([BOSS,BOSS_H,BOSS])
   boolean(a,box('mount_nutboss',np.array(bc)-sz/2,np.array(bc)+sz/2),'UNION')
   hole(a,[x,sign*(y1-CLAMP_T/2),MOUNT_Z],1,depth=CLAMP_T*12,teardrop=True,print_up=0)
   hole(a,bc,1,depth=BOSS_H+.04,nut=True,print_up=0)
   bc=np.array([x,sign*CLAMP_BOLT_Y,top+SLIP+CLAMP_T+BOSS_H/2]);sz=np.array([BOSS,BOSS,BOSS_H])
   boolean(a,box('upper_nutboss',bc-sz/2,bc+sz/2),'UNION')
   hole(a,bc,2,depth=CLAMP_T*8,teardrop=True);hole(a,bc,2,depth=BOSS_H+.04,nut=True,print_up=0)
   made.append(register(a,f'clamp_upper_{k}_{"L" if sign>0 else "R"}','yz','mount'))
   yl=CLAMP_GRIP;yr=CLAMP_BOLT_Y+MOUNT_PAD/2
   poly=[(yl,dz(yl,bar_bottom)-SLIP-CLAMP_T),(yr,dz(yr,bar_bottom)-SLIP-CLAMP_T),
         (yr,dz(yr,bar_bottom)-SLIP),(yl,dz(yl,bar_bottom)-SLIP)]
   if sign<0:poly=[(-y,z) for y,z in reversed(poly)]
   b=prism('lower',poly,x-CLAMP_WIDTH/2,x+CLAMP_WIDTH/2,0,dark)
   hole(b,[x,sign*CLAMP_BOLT_Y,bottom],2,depth=CLAMP_T*8,teardrop=True)
   made.append(register(b,f'clamp_lower_{k}_{"L" if sign>0 else "R"}','yz','mount'))
 return made


def build():
 global teal,orange,dark,CAR
 folder={'astra':'out','fable':'out_fable','roll4':'out_roll4'}[opts.variant]
 bpy.ops.wm.open_mainfile(filepath=str(MODEL/folder/'piracer_merged.blend'))
 for o in list(bpy.context.scene.objects):
  if any(c.name in ['99_STUDIO','Exploded_guides','90_COLLISION'] for c in o.users_collection):bpy.data.objects.remove(o,do_unlink=True)
 CAR=[o for o in bpy.context.scene.objects if o.type in {'MESH','CURVE'}]
 teal=material('Astra matte petrol PETG',(.035,.28,.31));orange=material('Replaceable vermilion PETG',(.95,.16,.045));dark=material('Graphite PETG joints',(.08,.11,.13))
 roofxs=ROOF_JOINT_X # estimate: joint centres, mm
 sidejointz=SIDE_JOINT_Z # estimate: splice centres
 for sign in [-1,1]:
  for label,a,b in [('rear',REAR,SPLIT),('front',SPLIT,FRONT)]:
   hs=[(x,ROOF-WALL/2-CLEAT/2) for x in roofxs if a<x<b]
   hs +=[(x,MOUNT_Z) for x,ss in zip(CLAMP_XS,[1,-1,-1,-1]) if ss==sign and a<x<b]
   hs +=[(SPLIT+(-SPLICE_L/3 if label=='rear' else SPLICE_L/3),z) for z in sidejointz]
   hs += [(REAR+CLEAT/2,z) for z in TAIL_JOINT_Z] if label=='rear' else [(FRONT-CLEAT/2,z) for z in NOSE_JOINT_Z]
   panel(f'side_{"L" if sign>0 else "R"}_{label}',a,b,BOTTOM,ROOF-WALL/2,'y',sign*SIDE,sign,hs)
  for z in sidejointz:splice(f'side_splice_{sign}_{int(z)}',[SPLIT,sign*(SIDE-WALL),z],'y')
 for label,a,b in [('rear',REAR,SPLIT),('front',SPLIT,FRONT)]:
  hs=[(x,s*(SIDE-WALL/2-CLEAT/2)) for x in roofxs if a<x<b for s in [-1,1]]
  hs +=[(SPLIT+(-SPLICE_L/3 if label=='rear' else SPLICE_L/3),s*ROOF_SPLICE_Y) for s in [-1,1]] # estimate
  panel('roof_'+label,a,b,-SIDE-WALL/2,SIDE+WALL/2,'z',ROOF,1,hs)
 for sign in [-1,1]:splice(f'roof_splice_{sign}',[SPLIT,sign*ROOF_SPLICE_Y,ROOF-WALL],'z')
 panel('tail_grille',-SIDE+WALL/2,SIDE-WALL/2,BOTTOM,ROOF-WALL/2,'x',REAR-WALL/2,1,[(s*(SIDE-WALL/2-CLEAT/2),z) for s in [-1,1] for z in TAIL_JOINT_Z])
 panel('bumper_lower',-SIDE+WALL/2,SIDE-WALL/2,BOTTOM,NOSE_LOW_TOP,'x',FRONT+WALL/2,-1,[(s*(SIDE-WALL/2-CLEAT/2),NOSE_JOINT_Z[0]) for s in [-1,1]])
 panel('eyebrow',-SIDE+WALL/2,SIDE-WALL/2,EYEBROW_BOTTOM,ROOF-WALL/2,'x',FRONT+WALL/2,-1,[(s*(SIDE-WALL/2-CLEAT/2),NOSE_JOINT_Z[1]) for s in [-1,1]],solid=True)
 # corner local x and y point into body; local z along seam.
 for sign in [-1,1]:
  for x in roofxs:
   cleat(f'roof_cleat_{sign}_{int(x)}',[x-CLEAT/2,sign*(SIDE-WALL/2),ROOF-WALL/2],[[0,-sign,0],[0,0,-1],[1,0,0]])
  for end,x,zs in [('rear',REAR,TAIL_JOINT_Z),('front',FRONT,NOSE_JOINT_Z)]:
   d=1 if end=='rear' else -1
   for z in zs:
    cleat(f'{end}_cleat_{sign}_{int(z)}',[x,sign*(SIDE-WALL/2),z-CLEAT/2],[[d,0,0],[0,-sign,0],[0,0,1]])
 mounts(opts.variant)
 # Geometry normal correction after transforms, no source mesh is edited.
 for o in PARTS:
  if o['kind']!='panel':
   activate(o);mod=o.modifiers.new('First-layer chamfer','BEVEL');mod.width=CHAMFER*M;mod.segments=1;mod.limit_method='ANGLE';mod.angle_limit=math.radians(30);bpy.ops.object.modifier_apply(modifier=mod.name)
  bm=bmesh.new();bm.from_mesh(o.data);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bm.to_mesh(o.data);bm.free()


def stl(path,verts,faces):
 if np.einsum('ij,ij->i',verts[faces[:,0]],np.cross(verts[faces[:,1]],verts[faces[:,2]])).sum()<0:faces=faces[:,::-1]
 with path.open('wb') as f:
  f.write(b'Astra CAD mm; not physical measurements'.ljust(80,b' '));f.write(struct.pack('<I',len(faces)))
  for tri in faces:
   a,b,c=verts[tri];n=np.cross(b-a,c-a);length=np.linalg.norm(n);n=n/length if length else n
   f.write(struct.pack('<12fH',*n,*a,*b,*c,0))

def orient(v,o):
 ori=o['print_orientation']
 if ori=='xz':arr=v[:,[0,2,1]]
 elif ori=='yz':arr=v[:,[1,2,0]]
 elif ori=='custom_cleat':
  arr=v@np.array(o['print_basis']).reshape(3,3)
 else:arr=v.copy()
 if o.get('print_sign',1)<0:arr[:,2]*=-1
 arr-=arr.min(axis=0)
 return arr

def topology(o):
 bm=bmesh.new();bm.from_mesh(o.data);vol=bm.calc_volume(signed=True)*1e9
 bad=sum(not e.is_manifold for e in bm.edges)
 todo=set(bm.verts);components=0
 while todo:
  components+=1;stack=[todo.pop()]
  while stack:
   v=stack.pop()
   for e in v.link_edges:
    q=e.other_vert(v)
    if q in todo:todo.remove(q);stack.append(q)
 bm.free();return dict(volume_mm3=vol,non_manifold_edges=bad,components=components)

def export():
 for stale in (OUT/'stl').rglob('*.stl'):stale.unlink()
 allv=[];allf=[];off=0;geom={};tot=0;cent=np.zeros(3)
 for o in PARTS:
  v,f=mm_vertices(o);p=orient(v,o);top=topology(o);name=o['part_id'];stl(OUT/'stl'/f'{name}.stl',p,f)
  geom[name]={'vertices':v.tolist(),'triangles':f.tolist(),'kind':o['kind']}
  size=np.ptp(p,axis=0);mass=abs(top['volume_mm3'])/1000*PETG;tot+=mass
  # mesh signed tetra volume centroid
  tv=np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]]))/6
  cg=(tv[:,None]*(v[f[:,0]]+v[f[:,1]]+v[f[:,2]])/4).sum(axis=0)/tv.sum()
  cent+=mass*cg
  # Overhang screen after orientation; bridge faces separately identified.
  tri=p[f];ns=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);norm=np.linalg.norm(ns,axis=1);normal=ns/np.maximum(norm[:,None],1e-20)
  # orient() can reflect; recompute sign from oriented volume.
  pv=np.einsum('ij,ij->i',p[f[:,0]],np.cross(p[f[:,1]],p[f[:,2]])).sum()/6
  if pv<0:normal=-normal
  angle=np.degrees(np.arccos(np.clip(-normal[:,2],-1,1)))
  down=(normal[:,2]<0)&(angle<35)&(tri[:,:,2].max(axis=1)>LAYER+CHAMFER)
  worst_area=float((norm[down]/2).sum())
  manifest.append(dict(name=name,tag='CAD',size_print_mm=size.tolist(),orientation=o['print_orientation'],kind=o['kind'],mass_petg_solid_g=mass,mass_pla_solid_g=mass/PETG*PLA,centroid_mm=cg.tolist(),bed_pass=bool(np.all(size<=MAX_BED)),unsupported_downface_area_mm2=worst_area,**top))
  allv.extend(v);allf.extend(f+off);off+=len(v)
 # bodywork STL assembled separately; on-car contains source parts too, not boolean merged, checking only.
 stl(OUT/'bodywork_assembled_mm.stl',np.array(allv),np.array(allf))
 for o in CAR:
  v,f=mm_vertices(o)
  if len(v):allv.extend(v);allf.extend(f+off);off+=len(v)
 stl(OUT/'assembled_on_car_mm.stl',np.array(allv),np.array(allf))
 (OUT/'analysis'/'bodywork_geometry.json').write_text(json.dumps(geom,separators=(',',':')))
 (OUT/'parts.json').write_text(json.dumps(manifest,indent=2));(OUT/'parameters.json').write_text(json.dumps(P,indent=2))
 (OUT/'analysis'/'panel_cells.json').write_text(json.dumps(PRIMITIVES))
 # M3 only NEW hardware. Existing car's fasteners remain.
 bom={'tag':'CAD','panels':9,'cleats':16,'splices':6,'upper_clamps':4,'lower_clamps':4,
      'M3x10_nylon_socket_screws':44,'M3x12_nylon_thumb_screws':4,'M3x16_nylon_socket_screws':4,'M3_nylon_hex_nuts':52,
      'note':'Cleats: 32 pairs; splices: 12 pairs; removable mounts: 4 pairs; jaws: 4 pairs. Stock adapter fasteners unchanged. Verify lengths against purchased heads/nuts.'}
 hardware=(bom['M3x10_nylon_socket_screws']+bom['M3x12_nylon_thumb_screws']+bom['M3x16_nylon_socket_screws'])*FASTENER_MASS
 (OUT/'bom.json').write_text(json.dumps(bom,indent=2))
 (OUT/'mass.json').write_text(json.dumps({'tag':'estimate','method':'actual signed closed mesh volume x density, 100% solid, plus guessed nylon hardware; no infill discount','printed_petg_g':tot,'printed_pla_g':tot/PETG*PLA,'hardware_g_guess':hardware,'total_petg_g':tot+hardware,'target_g':MASS_TARGET,'pass':tot+hardware<=MASS_TARGET,'bodywork_only_centroid_mm':(cent/tot).tolist(),'note':'Added-body centroid only; whole-car handling requires measured car mass and CG. No supports/bed adhesion included.'},indent=2))
 # Variant-specific PiMount plate-edge clamps; common shell coordinates do not change.
 variant_mounts={}
 for variant in ['astra','fable','roll4']:
  if variant==opts.variant:items=[o for o in PARTS if o['kind']=='mount']
  else:
   items=mounts(variant)
   for o in items:
    activate(o);mod=o.modifiers.new('First-layer chamfer','BEVEL');mod.width=CHAMFER*M;mod.segments=1;mod.limit_method='ANGLE';mod.angle_limit=math.radians(30);bpy.ops.object.modifier_apply(modifier=mod.name)
    bm=bmesh.new();bm.from_mesh(o.data);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bm.to_mesh(o.data);bm.free()
  target=OUT/'stl'/('mounts_'+variant);target.mkdir(exist_ok=True)
  variant_mounts[variant]={}
  for o in items:
   v,f=mm_vertices(o);p=orient(v,o);stl(target/(o['part_id']+'.stl'),p,f)
   variant_mounts[variant][o['part_id']]={'vertices':v.tolist(),'triangles':f.tolist(),'kind':'mount','size_print_mm':np.ptp(p,axis=0).tolist(),'topology':topology(o)}
  if variant!=opts.variant:
   for o in items:PARTS.remove(o);bpy.data.objects.remove(o,do_unlink=True)
 (OUT/'analysis'/'mounts_variants.json').write_text(json.dumps(variant_mounts,separators=(',',':')))
 bpy.context.scene['bodywork_variant']=opts.variant
 # Exports before studio insertion. glTF metres; STL millimetres.
 bpy.ops.object.select_all(action='DESELECT')
 for o in CAR+PARTS:o.select_set(True)
 bpy.ops.export_scene.gltf(filepath=str(OUT/'assembly.glb'),export_format='GLB',use_selection=True,export_apply=True)
 bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'bodywork.blend'))
 print('BODYWORK_MASS_G',tot+hardware,'PARTS',len(manifest),flush=True)


def studio():
 scene=bpy.context.scene;scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=SAMPLES;scene.cycles.use_denoising=True
 scene.render.resolution_x=RENDER_RES[0];scene.render.resolution_y=RENDER_RES[1];scene.render.resolution_percentage=100
 scene.world.color=(.08,.08,.08);scene.view_settings.exposure=-2
 floor=box('STUDIO_floor',[-2000,-2000,-3],[2000,2000,-1],material('Studio warm grey',(.2,.23,.25)))
 for loc,power,size in STUDIO_LIGHTS:
  d=bpy.data.lights.new('softbox','AREA');d.energy=power;d.shape='DISK';d.size=size*M
  o=bpy.data.objects.new('softbox',d);scene.collection.objects.link(o);o.location=Vector(loc)*M;o.rotation_euler=(Vector((100,0,70))*M-o.location).to_track_quat('-Z','Y').to_euler()
 camd=bpy.data.cameras.new('Astra_review');cam=bpy.data.objects.new('Astra_review',camd);scene.collection.objects.link(cam);scene.camera=cam;camd.type='ORTHO';camd.lens=50
 scene.view_settings.view_transform='AgX'
 return cam

def render(cam,name,loc,target,scale):
 cam.location=Vector(loc)*M;cam.rotation_euler=(Vector(target)*M-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.ortho_scale=scale*M
 bpy.context.scene.render.filepath=str(OUT/'renders'/f'{name}.png');bpy.ops.render.render(write_still=True)


def renders():
 cam=studio();render(cam,'hero',(470,-430,340),(100,0,85),460)
 orig={o:o.matrix_world.copy() for o in PARTS}
 for o in PARTS:
  n=o['part_id'];v,_=mm_vertices(o);c=v.mean(axis=0)
  delta=np.array([0.,0.,0.])
  if n.startswith('roof_'):delta[2]=90
  elif n.startswith('side_'):delta[1]=90 if c[1]>0 else -90
  elif n=='tail_grille' or n.startswith('rear_cleat'):delta[0]=-65
  elif n in ['bumper_lower','eyebrow'] or n.startswith('front_cleat'):delta[0]=65
  elif 'clamp_lower' in n:delta[2]=-15
  o.location+=Vector(delta*M)
 render(cam,'exploded',(490,-560,420),(100,0,105),650)
 for o,mat in orig.items():o.matrix_world=mat
 # True central longitudinal cut through source Pi and camera; temporary evaluated copies only.
 originals=CAR+PARTS;cut_objects=[]
 for o in originals:
  v,f=mm_vertices(o)
  if not len(v):continue
  cut=mesh('SECTION_'+o.name,v,f,o.data.materials[0] if len(o.data.materials) else None)
  bm=bmesh.new();bm.from_mesh(cut.data)
  ret=bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),dist=.0000001,plane_co=(0,0,0),plane_no=(0,-1,0),clear_outer=True,clear_inner=False)
  edges=[e for e in ret['geom_cut'] if isinstance(e,bmesh.types.BMEdge) and e.is_boundary]
  if edges:bmesh.ops.holes_fill(bm,edges=edges,sides=0)
  bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bm.to_mesh(cut.data);bm.free();cut_objects.append(cut);o.hide_render=True
 render(cam,'section',(240,-520,180),(104,0,93),385)
 for o in cut_objects:bpy.data.objects.remove(o,do_unlink=True)
 for o in originals:o.hide_render=False
 # The saved worst trajectory comes from verify_bodywork.py. Show actual swept sphere at
 # minimum keep-out distance, and retain its first-shell-contact coordinates in the view data.
 checkpath=OUT/'checks.json'
 if checkpath.exists():
  ck=json.loads(checkpath.read_text());row=ck['variants'][opts.variant]['finite_impactor_sweep']['worst'];w=row['worst']
  c=np.array(w['closest_path_centre_mm']);radius=w['radius_mm']
  bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=24,radius=radius*M,location=Vector(c)*M)
  impact=bpy.context.object;impact.name='FAIL_swept_impactor';impact.data.materials.append(material('Impactor magenta',(.8,.035,.35)))
  # remove nearer shield just for the forensic image; shell contact was tested with it installed.
  hidden=[]
  for o in PARTS:
   if o['part_id'].startswith('side_R') or o['part_id'].startswith('roof_'):
    o.hide_render=True;hidden.append(o)
  # A second wire sphere marks the *first shell contact*, after the vulnerable corridor.
  cc=np.array(w['first_shell_contact_centre_mm'])
  bpy.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=16,radius=radius*M,location=Vector(cc)*M)
  contact=bpy.context.object;contact.name='First_shell_contact_wire';contact.data.materials.append(material('Contact amber',(.95,.38,.03)))
  wire=contact.modifiers.new('Contact witness wire','WIREFRAME');wire.thickness=CONTACT_WIRE*M
  curve=bpy.data.curves.new('Trajectory witness','CURVE');curve.dimensions='3D';curve.bevel_depth=PATH_RADIUS*M;curve.bevel_resolution=2
  spline=curve.splines.new('POLY');spline.points.add(1)
  for point,co in zip(spline.points,[np.array(w['start_mm']),cc]):point.co=(*tuple(co*M),1)
  path=bpy.data.objects.new('Trajectory witness',curve);bpy.context.scene.collection.objects.link(path);curve.materials.append(material('Path yellow',(.95,.65,.07)))
  render(cam,'worst_contact',(390,-430,270),(110,0,95),420)
  for o in hidden:o.hide_render=False
  for o in [impact,contact,path]:bpy.data.objects.remove(o,do_unlink=True)
  (OUT/'renders'/'worst_contact.json').write_text(json.dumps({'tag':'CAD','display':'Magenta solid sphere: minimum swept keep-out separation. Amber wire sphere: later first shell contact at rear grille. Yellow line: inward path from open front. Near shield/roof removed for visibility only; source sweep used complete bodywork. Keep-outs are source object AABBs, not an actual crash simulation.','sweep':row},indent=2))
 bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'bodywork.blend'))

if __name__=='__main__':
 build();export()
 if opts.renders:renders()

if __name__=="__main__":
 import os
 sys.stdout.flush();sys.stderr.flush();os._exit(0)
