"""Astra round 3. Offline parametric CAD, millimetres; Blender scene metres.
Run only via workspace ./run_blender.sh. Sources/model never changed.
"""
import bpy, bmesh, math, json, sys, struct, os
import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path
from mathutils import Vector, Matrix

HERE=Path(__file__).resolve().parent
OUT=HERE.parent
ROOT=OUT.parent.parent
sys.path.insert(0,str(HERE))
import cad_helpers as H

CONCEPTS={
 'C3':dict(name='FORWARD / cab-forward pickup',family='C',color=(.12,.39,.44),round=2.4,end=243,
   profile=[(-50,80,88,73),(-35,113,88,77),(5,114,90,78),(38,160,90,68),(63,169,90,65),(165,173,90,65),(210,170,87,68),(237,164,84,65),(243,160,82,65)],
   windows=[(72,121),(193,121),(205,151),(167,163),(77,161)],rearwindow=(45,65),hood_intrusion=0),
 'C4':dict(name='VECTOR / supercar wedge',family='C',color=(.67,.20,.055),round=1.1,end=258,
   profile=[(-50,83,87,70),(-32,115,90,77),(12,139,90,73),(47,166,90,62),(127,173,90,59),(195,170,87,65),(237,163,84,64),(258,73,77,62)],
   windows=[(33,121),(192,121),(185,149),(126,162),(72,161)],rearwindow=(25,61),hood_intrusion=0),
 'H3':dict(name='CLASSIC / retro coupe',family='H',color=(.12,.34,.25),round=4.0,end=291,
   profile=[(-50,80,84,68),(-27,115,89,75),(12,139,90,71),(45,167,90,62),(61,173,90,59),(126,175,90,59),(193,171,88,67),(237,163,84,70),(264,94,82,70),(291,65,75,62)],
   windows=[(31,123),(182,123),(178,147),(125,163),(65,162)],rearwindow=(24,57),hood_intrusion=8.0),
 'H4':dict(name='GRAND / long-hood GT',family='H',color=(.22,.29,.50),round=2.4,end=300,
   profile=[(-50,88,85,70),(-25,117,90,77),(10,138,90,74),(43,168,90,64),(60,175,90,61),(130,177,90,61),(202,171,88,69),(237,163,85,72),(269,86,82,70),(300,54,76,64)],
   windows=[(38,123),(191,123),(186,148),(131,165),(67,164)],rearwindow=(27,57),hood_intrusion=9.8)
}

def savejson(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(x,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)))

def material(name,color,metal=0,rough=.4):
 m=bpy.data.materials.new(name);m.diffuse_color=(*color,1);m.use_nodes=True
 n=m.node_tree.nodes.get('Principled BSDF');n.inputs['Base Color'].default_value=(*color,1)
 n.inputs['Metallic'].default_value=metal;n.inputs['Roughness'].default_value=rough
 return m

def paint_material(cid,cfg,dest,parts):
 """UV paint on actual CAD faces; no floating panels or blocked vent apertures."""
 def rgb(c):return tuple(round(255*(12.92*x if x<.0031308 else 1.055*x**(1/2.4)-.055)) for x in c)
 color=rgb(cfg['color']);accent=rgb((.016,.024,.031))
 im=Image.new('RGB',(3500,1600),color);d=ImageDraw.Draw(im)
 def pt(p):return ((p[0]+50)*10,(190-p[1])*10)
 def polygon(points,col):d.polygon([pt(p) for p in points],fill=col)
 polygon(cfg['windows'],accent)
 # Rear and front side glazing have an actual body-colour B pillar.
 if cid=='H4':polygon([(116,120),(122,120),(122,168),(116,168)],color)
 elif cid=='C3':polygon([(138,118),(143,118),(143,167),(138,167)],color)
 polygon([(44,41),(114,41),(114,78),(44,78)],accent)
 polygon([(45,83),(114,83),(114,106),(45,106)],accent)
 polygon([(203,81),(235,81),(235,110),(203,110)],accent)
 # The internal camera bulkhead becomes a dark nose intake behind the lip.
 polygon([(235,96),(242,96),(242,155),(235,161)],accent)
 # A single UV atlas keeps markings on the actual CAD surface (also exports to GLB).
 atlas=Image.new('RGB',(7500,2000),color);atlas.paste(im,(0,0));ad=ImageDraw.Draw(atlas)
 for rear in [False,True]:
  start=5500 if rear else 3500;zc=75 if rear else 88
  for side in [-1,1]:
   yc=side*58
   for bezel in [True,False]:
    rx,rz=(16,8) if bezel else (13,5)
    if cid=='H3' and not rear:rx=rz=10 if bezel else 7.5
    box=[start+(yc-rx+100)*10,(190-zc-rz)*10,start+(yc+rx+100)*10,(190-zc+rz)*10]
    col=accent if bezel else rgb((.48,.015,.02) if rear else (.87,.87,.77))
    (ad.ellipse if cid=='H3' and not rear else ad.rectangle)(box,fill=col)
 path=dest/'side_paint.png';atlas.save(path)
 image=bpy.data.images.load(str(path));image.pack()
 m=material(cid+' body with satin window and intake paint',cfg['color'],.1,.48)
 n=m.node_tree.nodes.new('ShaderNodeTexImage');n.image=image
 u=m.node_tree.nodes.new('ShaderNodeUVMap');u.uv_map='side paint coordinates';m.node_tree.links.new(u.outputs['UV'],n.inputs['Vector'])
 m.node_tree.links.new(n.outputs['Color'],m.node_tree.nodes.get('Principled BSDF').inputs['Base Color'])
 for o in parts:
  if 'keeper' in o.name:continue
  o.data.materials.clear();o.data.materials.append(m)
  if o.data.uv_layers.get('side paint coordinates'):o.data.uv_layers.remove(o.data.uv_layers['side paint coordinates'])
  uv=o.data.uv_layers.new(name='side paint coordinates')
  for poly in o.data.polygons:
   poly.material_index=0
   xs=[o.data.vertices[o.data.loops[li].vertex_index].co.x*1000 for li in poly.loop_indices]
   area='front' if max(xs)>240 else ('rear' if min(xs)<-25 else 'side')
   for li in poly.loop_indices:
    v=o.data.vertices[o.data.loops[li].vertex_index].co*1000
    u=(v.x+50)*10 if area=='side' else (3500 if area=='front' else 5500)+(v.y+100)*10
    uv.data[li].uv=(u/7500,1-(190-v.z)*10/2000)
  if cid=='H3' and ('front_' in o.name or 'rear_' in o.name):
   # Smooth only shallow bends; keep aperture edges and hard creases sharp.
   bm=bmesh.new();bm.from_mesh(o.data)
   for e in bm.edges:e.smooth=e.is_manifold and e.calc_face_angle(0)<math.radians(25)
   for f in bm.faces:f.smooth=True
   bm.to_mesh(o.data);bm.free()
 return m

def projected_lights(cid,tree,mat,accent,red):
 details=[]
 for side in [-1,1]:
  # Frontal markings are projected onto the CAD, with a proper pair of lights.
  for rear in [False,True]:
   zc=88 if not rear else 87;yc=side*58
   for is_bezel in [True,False]:
    rx=16 if is_bezel else 13;rz=8 if is_bezel else 5
    if cid=='H3' and not rear:rx=10 if is_bezel else 7.5;rz=10 if is_bezel else 7.5
    vertices=[];faces=[]
    for y in np.arange(yc-rx,yc+rx,.8):
     for z in np.arange(zc-rz,zc+rz,.8):
      if cid=='H3' and not rear and ((y+.4-yc)/rx)**2+((z+.4-zc)/rz)**2>1:continue
      q=[]
      for yy,zz in [(y,z),(y+.8,z),(y+.8,z+.8),(y,z+.8)]:
       hit=tree.ray_cast(Vector((-100 if rear else 400,yy,zz)),Vector((1 if rear else -1,0,0)),430)[0]
       if hit is None or (rear and hit.x>-20) or (not rear and hit.x<240):break
       q.append((hit.x+(-.12 if rear else .12)+(-.08 if rear else .08)*(not is_bezel),yy,zz))
      if len(q)==4:
       a=len(vertices);vertices.extend(q);faces.append((a,a+1,a+2,a+3))
    details.append(mesh('rear tail marking' if rear else 'headlight marking',vertices,faces,accent if is_bezel else (red if rear else mat)))
 return details

def mesh(name,v,f,mat=None):
 me=bpy.data.meshes.new(name);me.from_pydata((np.array(v)*.001).tolist(),[],f);me.update()
 o=bpy.data.objects.new(name,me);bpy.context.collection.objects.link(o)
 bm=bmesh.new();bm.from_mesh(me);bmesh.ops.triangulate(bm,faces=list(bm.faces));bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(me);bm.free()
 if mat:o.data.materials.append(mat)
 return o

def cube(name,lo,hi,mat=None):
 lo=np.array(lo);hi=np.array(hi)
 v=H.box_corners(lo,hi);f=[(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]
 return mesh(name,v,f,mat)

def boolean(o,c,op='DIFFERENCE'):
 # Work in millimetres in the Boolean solver; avoid metre-scale coplanar slivers.
 for a in [o,c]:
  a.data.transform(a.matrix_world);a.matrix_world=Matrix.Identity(4)
  a.data.transform(Matrix.Scale(1000,4))
 bpy.context.view_layer.objects.active=o
 mod=o.modifiers.new('CAD '+op,'BOOLEAN');mod.operation=op;mod.solver='MANIFOLD';mod.object=c
 bpy.ops.object.modifier_apply(modifier=mod.name);bpy.data.objects.remove(c,do_unlink=True)
 o.data.transform(Matrix.Scale(.001,4))

def bevel(o,r):
 bpy.context.view_layer.objects.active=o
 m=o.modifiers.new('Soft panel edges','BEVEL');m.width=r*.001;m.segments=3;m.affect='EDGES'
 m.limit_method='ANGLE';m.angle_limit=math.radians(25)
 bpy.ops.object.modifier_apply(modifier=m.name)

def clean(o):
 bpy.context.view_layer.objects.active=o
 bm=bmesh.new();bm.from_mesh(o.data)
 bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=.00000005)
 loose=[e for e in bm.edges if len(e.link_faces)==0]
 if loose:bmesh.ops.delete(bm,geom=loose,context='EDGES')
 bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(o.data);bm.free()
 # Keep polygon planes; weighted normal interpolation hides the triangular tessellation.
 for p in o.data.polygons:p.use_smooth=False

def profile_shape(p,inner=False):
 x,zt,w,g=p;t=1.6 if inner else 0
 zt-=t;w-=t;g-=t
 zb=29 if inner else 32
 belt=min(106,zt-9)
 # ten sided cross-section, with an actual shoulder and narrower greenhouse
 return [(w-5,zb),(w,70 if belt>76 else belt-6),(w,belt-4),(w-6,belt),(g,zt-5),(g-7,zt),(-g+7,zt),(-g,zt-5),(-w+6,belt),(-w,belt-4),(-w,70 if belt>76 else belt-6),(-w+5,zb)]

def loft(name,profile,mat,inner=False):
 v=[]
 for row in profile:
  v.extend((row[0],y,z) for y,z in profile_shape(row,inner))
 n=12;f=[]
 for j in range(len(profile)-1):
  for k in range(n):f.append((j*n+k,j*n+(k+1)%n,(j+1)*n+(k+1)%n,(j+1)*n+k))
 f.append(tuple(range(n-1,-1,-1)));f.append(tuple(range((len(profile)-1)*n,len(profile)*n)))
 return mesh(name,v,f,mat)

def cylinder_y(name,x,z,rx,rz,lo=-130,hi=130):
 v=[];n=80
 for y in [lo,hi]:
  v.extend((x+rx*math.cos(a),y,z+rz*math.sin(a)) for a in np.linspace(0,2*math.pi,n,endpoint=False))
 f=[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))]
 f.extend((i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n))
 return mesh(name,v,f)

def camera_pose(variant):
 d=json.loads((ROOT/'model'/('out' if variant=='astra' else 'out_'+variant)/'piracer_params.yaml').read_text())
 D={k:v['value'] for k,v in d['dimensions'].items()}
 # camera_link is the authoritative rolled pose in the exported scene manifest
 manifest=json.loads((ROOT/'model'/('out' if variant=='astra' else 'out_'+variant)/'analysis/model_manifest.json').read_text())
 C=np.array(manifest['camera_link_m'])*1000
 p=math.radians(D['camera_pitch_deg']);r=math.radians(D.get('deck_roll_deg',0));a=math.radians(D['deck_pitch_deg'])
 Ry=np.array([[math.cos(a),0,-math.sin(a)],[0,1,0],[math.sin(a),0,math.cos(a)]])
 Rx=np.array([[1,0,0],[0,math.cos(r),-math.sin(r)],[0,math.sin(r),math.cos(r)]])
 pitch=np.array([[math.cos(p),0,math.sin(p)],[0,1,0],[-math.sin(p),0,math.cos(p)]])
 return C,Ry@Rx@Ry.T@pitch,D

def cone(name,C,R,lower,margin=6):
 # local coordinates: forward, left, up. A rectangular 120x80 rectilinear frustum.
 v=[]
 for q in [0.01,650]:
  for h,u in [(-60-margin,lower),(60+margin,lower),(60+margin,40+margin),(-60-margin,40+margin)]:
   v.append(C+R@np.array([q,math.tan(math.radians(h))*q,math.tan(math.radians(u))*q]))
 return mesh(name,v,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])

def surface_y(profile,x,z):
 xs=[p[0] for p in profile];zt=np.interp(x,xs,[p[1] for p in profile]);w=np.interp(x,xs,[p[2] for p in profile]);g=np.interp(x,xs,[p[3] for p in profile]);belt=min(106,zt-9)
 if z<=belt-4:return w
 if z<=belt:return w-(z-belt+4)*1.5
 return (w-6)+(g-(w-6))*min(1,(z-belt)/max(.1,zt-5-belt))

def decal_side(name,xz,side,profile,mat):
 # A paint/material marking, not an added printed part or pretend glazing.
 v=[(x,side*(surface_y(profile,x,z)+.16),z) for x,z in xz]
 return mesh(name,v,[tuple(range(len(v)))],mat)

def polyline(name,points,mat,r=.45):
 c=bpy.data.curves.new(name,'CURVE');c.dimensions='3D';c.resolution_u=1;c.bevel_depth=r*.001;c.bevel_resolution=2
 s=c.splines.new('POLY');s.points.add(len(points)-1)
 for q,p in zip(s.points,points):q.co=(*[a*.001 for a in p],1)
 o=bpy.data.objects.new(name,c);bpy.context.collection.objects.link(o);o.data.materials.append(mat);return o

def geom(o):
 dg=bpy.context.evaluated_depsgraph_get();e=o.evaluated_get(dg);me=e.to_mesh();me.calc_loop_triangles()
 v=np.array([e.matrix_world@p.co for p in me.vertices])*1000
 f=np.array([t.vertices[:] for t in me.loop_triangles],dtype=int);e.to_mesh_clear()
 return v,f

def stl(path,v,f):
 with open(path,'wb') as out:
  out.write(b'Astra PiRacer mm'.ljust(80,b'\0'));out.write(struct.pack('<I',len(f)))
  for t in v[f]:
   n=np.cross(t[1]-t[0],t[2]-t[0]);n/=max(np.linalg.norm(n),1e-15)
   out.write(struct.pack('<12fH',*n,*t.ravel(),0))

def car_load():
 bpy.ops.wm.open_mainfile(filepath=str(ROOT/'model/out/piracer_merged.blend'))
 for o in list(bpy.context.scene.objects):
  if o.type in {'CAMERA','LIGHT'} or o.name.startswith('COLLISION') or any(c.name in {'99_STUDIO','Exploded_guides'} for c in o.users_collection):
   bpy.data.objects.remove(o,do_unlink=True)
 car=[o for o in bpy.context.scene.objects if o.type in {'MESH','CURVE'}]
 return car

def build(cid):
 cfg=CONCEPTS[cid];dest=OUT/cid;dest.mkdir(exist_ok=True);(dest/'stl').mkdir(exist_ok=True)
 if cid=='H3':
  # The retro study uses a curved longitudinal roof/trunk rather than the wedge's straight facets.
  p=np.array(cfg['profile'],float);xs=p[:,0];vals=p[:,1:];slopes=np.empty_like(vals)
  slopes[0]=(vals[1]-vals[0])/(xs[1]-xs[0]);slopes[-1]=(vals[-1]-vals[-2])/(xs[-1]-xs[-2])
  slopes[1:-1]=(vals[2:]-vals[:-2])/(xs[2:]-xs[:-2])[:,None]
  prof=[]
  for j in range(len(p)-1):
   dx=xs[j+1]-xs[j]
   for t in np.linspace(0,1,max(2,math.ceil(dx/5)),endpoint=False):
    v=(2*t**3-3*t*t+1)*vals[j]+(t**3-2*t*t+t)*dx*slopes[j]+(-2*t**3+3*t*t)*vals[j+1]+(t**3-t*t)*dx*slopes[j+1]
    prof.append([xs[j]+t*dx,*v])
  prof.append(list(p[-1]));cfg={**cfg,'profile':prof}
 car=car_load();bodymat=material(cid+' body / satin PETG',cfg['color'],.15,.36)
 dark=material('Graphite accent / matte',(.017,.025,.032),.1,.52)
 lamp=material('Headlight marking / warm white',(.87,.87,.77),.25,.29)
 red=material('Tail light marking',(.48,.015,.02),.25,.3)
 profile=cfg['profile'];outer=loft('body master',profile,bodymat)
 inp=[list(p) for p in profile];inp[0][0]+=1.6;inp[-1][0]-=1.6
 boolean(outer,loft('inside',inp,None,True))
 # Structural inner camera bulkhead closes the large styling mouth with a small real aperture.
 bh=loft('integrated nose bulkhead',profile,dark)
 boolean(bh,cube('bulkhead lower crop',(236.4,-110,55),(238.8,110,190)),'INTERSECT')
 boolean(outer,bh,'UNION')
 # Loaded rail stock is 2.4 mm; plate saddles connect directly to the rear shell quarters.
 for side in [-1,1]:
  for x in [58,112]:
   ya,yb=sorted([side*51.5,side*91])
   boolean(outer,cube('M3 saddle arm',(x-4,ya,70.8),(x+4,yb,73.2)),'UNION')
   bpy.ops.mesh.primitive_cylinder_add(vertices=32,radius=.0017,depth=.012,location=(x*.001,side*.059,.073))
   boolean(outer,bpy.context.object)
 # Strict motion arch: conservative capsule-like ellipses over complete tyre width.
 for x,rx,rz in [(0,39,52),(156.2759,44,52)]:
  boolean(outer,cylinder_y('wheel arch',x,29,rx,rz))
 # Vents are physical through slots. No area is credited for painted windows.
 vent=[]
 for side in [-1,1]:
  for z in [84,92,100]:
   boolean(outer,cube('side intake cutter',(46,side*100-14,z),(112,side*100+14,z+5)))
   vent.append(dict(feature='lower door intake',side=side,area_mm2=66*5,role='intake'))
  for z in [43,52,61,70]:
   boolean(outer,cube('rocker intake cutter',(46,side*100-17,z),(112,side*100+17,z+6)))
   vent.append(dict(feature='rocker intake',side=side,area_mm2=66*6,role='intake'))
  for z in [83,92,101]:
   boolean(outer,cube('front gill cutter',(205,side*90-20,z),(233,side*90+20,z+6)))
   vent.append(dict(feature='fender gill intake',side=side,area_mm2=28*6,role='intake'))
  for z in [119,128,137,146]:
   # Four horizontal slots in the rear side glass: the cutter intersects only this flank.
   xa=77;xb=137
   boolean(outer,cube('window exhaust cutter',(xa,side*73-30,z),(xb,side*73+30,z+5)))
   vent.append(dict(feature='side window exhaust',side=side,area_mm2=(xb-xa)*5,role='exhaust'))
 # Tail slots, positioned above the rear wheel opening.
 for z in [83,91,99]:
  boolean(outer,cube('tail slot',(-57,-61,z),(-32,61,z+5)))
  vent.append(dict(feature='tail panel exhaust',area_mm2=122*5,role='exhaust',clipping_note='CAD opening area measured separately; endpoint shape may trim slot'))
 for x in range(70,150,10):
  boolean(outer,cube('roof louvre cutter',(x,-39,155),(x+5,39,190)))
  vent.append(dict(feature='louvred sunroof exhaust',area_mm2=5*78,role='exhaust'))
 # Camera aperture uses the nominal source pose; all three fixed-shell poses are checked.
 # C nominal+6 degrees; H permitted lower intrusion, all upper/side edges +6 degrees.
 C,R,D=camera_pose('astra')
 lower=-46 if cfg['family']=='C' else -40+cfg['hood_intrusion']
 boolean(outer,cone('optical void',C,R,lower))
 # Four roof M3 positions connect all four shell quarters through one underside splice.
 for x in [120,130]:
  for y in [-44,44]:
   bpy.ops.mesh.primitive_cylinder_add(vertices=32,radius=.0017,depth=.030,location=(x*.001,y*.001,.173))
   boolean(outer,bpy.context.object)
 # Shallow brow ribs around the opening would compromise the FOV; the nose shell itself is the guard.
 clean(outer)
 paintv,paintf=geom(outer);painttree=H.bvh(paintv,paintf)
 # Four shell panels, centre hood/roof spine plus door shut line at X=125.
 parts=[];geoms={};rows=[]
 for tag,x0,x1 in [('rear',-51,124.8),('front',125.2,cfg['end']+1)]:
  for side in [-1,1]:
   o=outer.copy();o.data=outer.data.copy();bpy.context.collection.objects.link(o);o.name=f'{cid}_{tag}_{"L" if side>0 else "R"}'
   boolean(o,cube('split',(x0,.15 if side>0 else -110,25),(x1,110 if side>0 else -.15,190)),'INTERSECT')
   clean(o)
   parts.append(o)
 bpy.data.objects.remove(outer,do_unlink=True)
 # M3 plate clamps: saddle lands on existing plate edge, two end holes per side.
 for side in [-1,1]:
  y=side*59
  ya,yb=sorted([side*51.5,side*62])
  o=cube(f'{cid}_keeper_{side}',(52,ya,79.4),(119,yb,81.8),dark)
  for x in [58,112]:
   bpy.ops.mesh.primitive_cylinder_add(vertices=32,radius=.0017,depth=.012,location=(x*.001,y*.001,.080))
   boolean(o,bpy.context.object)
  parts.append(o)
 vz=[]
 for x in [116,134]:
  z=float(np.interp(x,[p[0] for p in profile],[p[1] for p in profile]))-1.85
  vz.extend([(x,-49,z-2.4),(x,49,z-2.4),(x,49,z),(x,-49,z)])
 splice=mesh(cid+'_splice',vz,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],dark)
 for x in [120,130]:
  for y in [-44,44]:
   bpy.ops.mesh.primitive_cylinder_add(vertices=32,radius=.0017,depth=.025,location=(x*.001,y*.001,.170))
   boolean(splice,bpy.context.object)
 parts.append(splice)
 paint_material(cid,cfg,dest,parts)
 # Frame marks are paint. Window slots remain open: no glossy transparent material in front of camera.
 details=[]
 # Lights are part of the single body UV atlas, not floating projection meshes.
 for side in [-1,1]:
  # A-post and door lines end above the rocker and never cover exposed tyres.
  pts=[(x,side*(surface_y(profile,x,z)+.3),z) for x,z in [(117,118),(116,86),(107,83),(48,83),(42,88),(42,110)]]
  details.append(polyline('door panel seam',pts,dark,.38))
  details.append(polyline('door handle',[(91,side*(surface_y(profile,91,111)+.5),111),(105,side*(surface_y(profile,105,111)+.5),111)],dark,.95))
  # Arch edge dark paint emphasizes wheel opening, without adding a separate fender.
  for x,rx,rz in [(0,39.6,52.6),(156.2759,44.6,52.6)]:
   pts=[]
   for a in np.linspace(.02,math.pi-.02,65):
    xx=x+rx*math.cos(a);zz=29+rz*math.sin(a)
    pts.append((xx,side*(surface_y(profile,xx,zz)+.3),zz))
   details.append(polyline('wheel arch trim',pts,dark,.7))
 # Front windshield, across the high sloping roof (black paint with physical slots elsewhere).
 a=166 if cid=='C3' else 134;b=219
 zs=lambda x:np.interp(x,[p[0] for p in profile],[p[1] for p in profile])+.2
 v=[(a,-51,zs(a)),(a,51,zs(a)),(b,58,zs(b)),(b,-58,zs(b))]
 # Triangulation is split at each loft station so the marking never floats above the windscreen.
 xs=sorted(set([a,b]+[p[0] for p in profile if a<p[0]<b]));v=[]
 for x in xs:
  w=np.interp(x,[a,b],[51,58]);v.extend([(x,-w,zs(x)),(x,w,zs(x))])
 details.append(mesh('windshield satin black painted panel',v,[(2*i,2*i+1,2*i+3,2*i+2) for i in range(len(xs)-1)],dark))
 # Front / rear light bars are markings on the original panels, the real camera remains visible.
 # Hood spine/racing stripe makes the actual centre seam deliberate.
 xs=[x for x in np.linspace(249 if cfg['family']=='C' else 240,cfg['end']-1,36)]
 vv=[]
 for x in xs:
  z=zs(x);q=R.T@(np.array([x,0,z])-C)
  # Keep all decorative faces out of the aperture.
  if q[0]<=0 or math.degrees(math.atan2(q[2],q[0]))>lower:continue
  vv.extend([(x,-3,z),(x,3,z)])
 if len(vv)>3:details.append(mesh('hood centre stripe',vv,[(2*i,2*i+1,2*i+3,2*i+2) for i in range(len(vv)//2-1)],dark))
 # Export CAD only; appearance marks are deliberately excluded from print STL.
 for o in parts:
  v,f=geom(o);bm=bmesh.new();bm.from_mesh(o.data)
  vol=abs(bm.calc_volume())*1e9;bad=sum(not e.is_manifold for e in bm.edges);bm.free()
  # Shell quarter prints on the long centre split face. Keeper prints flat.
  vp=v.copy()
  shell='keeper' not in o.name and 'splice' not in o.name
  if shell:vp=vp[:,[0,2,1]];vp[:,2]*=1 if '_L' in o.name else -1
  if 'splice' in o.name:
   a=math.atan2(vz[4][2]-vz[0][2],18);ca,sa=math.cos(a),math.sin(a)
   vp=vp@np.array([[ca,0,-sa],[0,1,0],[sa,0,ca]])
  vp-=vp.min(0);size=vp.max(0)
  stl(dest/'stl'/f'{o.name}_print_mm.stl',vp,f if (not shell or '_R' in o.name) else f[:,::-1])
  geoms[o.name]=dict(vertices=v.tolist(),triangles=f.tolist(),kind='mount' if 'keeper' in o.name else 'shell')
  rows.append(dict(name=o.name,size_print_mm=size.tolist(),fits_180=bool(max(size)<=180),solid_volume_mm3=vol,nonmanifold_edges=bad,print_orientation='centre split face down; automatic support required under windows/arches' if shell else 'flat'))
 v,f=H.join(geoms.values());stl(dest/'bodywork_on_car_mm.stl',v,f)
 savejson(dest/'geometry_vehicle_mm.json',geoms);savejson(dest/'parts.json',rows)
 savejson(dest/'parameters.json',{**cfg,'camera_origin_mm':C,'camera_axes':R,'nominal_skin_mm':1.6,'strict_arch_radii_mm':[[39,52],[44,52]],'vents_nominal_rectangles':vent,'source':'model/out/piracer_merged.blend','appearance_note':'Window/light/trim markings are paint, physical slots in CAD are separately counted.'})
 bpy.ops.object.select_all(action='DESELECT')
 for o in car+parts+details:
  if o.name in bpy.context.view_layer.objects:o.select_set(True)
 bpy.ops.export_scene.gltf(filepath=str(dest/'assembly.glb'),export_format='GLB',use_selection=True,export_apply=True)
 # body-only GLB handy for downstream CAD review
 bpy.ops.object.select_all(action='DESELECT')
 for o in parts+details:o.select_set(True)
 bpy.ops.export_scene.gltf(filepath=str(dest/'bodywork.glb'),export_format='GLB',use_selection=True,export_apply=True)
 setup_studio()
 bpy.ops.wm.save_as_mainfile(filepath=str(dest/'concept.blend'))
 print('BUILT',cid,len(parts),'solid grams',sum(p['solid_volume_mm3'] for p in rows)*.00127+11.44,flush=True)
 return car,parts,details

def setup_studio():
 sc=bpy.context.scene;sc.render.engine='CYCLES';sc.cycles.device='CPU';sc.cycles.samples=24;sc.cycles.use_denoising=True
 sc.render.resolution_x=1400;sc.render.resolution_y=1000;sc.render.resolution_percentage=100
 sc.world=bpy.data.worlds.new('Light grey studio');sc.world.use_nodes=True
 sc.world.node_tree.nodes['Background'].inputs[0].default_value=(.75,.77,.80,1);sc.world.node_tree.nodes['Background'].inputs[1].default_value=.5
 sc.view_settings.look='AgX - Medium High Contrast';sc.view_settings.exposure=-.4
 sc.view_settings.view_transform='AgX';sc.render.image_settings.file_format='PNG';sc.render.film_transparent=False
 floor=material('Studio pale grey',(.69,.71,.74),0,.83)
 cube('STUDIO_floor',(-50000,-50000,-4),(50000,50000,-3),floor)
 for name,loc,power,size in [('key',(.30,.40,.64),5,.5),('fill',(.15,-.4,.30),3,.45),('rim',(-.35,.10,.42),5,.35)]:
  d=bpy.data.lights.new(name,'AREA');d.energy=power;d.shape='DISK';d.size=size
  o=bpy.data.objects.new('STUDIO_'+name,d);bpy.context.collection.objects.link(o);o.location=loc;o.rotation_euler=(Vector((.10,0,.06))-o.location).to_track_quat('-Z','Y').to_euler()

def render(cid,views):
 dest=OUT/cid
 if bpy.data.filepath!=str(dest/'concept.blend'):bpy.ops.wm.open_mainfile(filepath=str(dest/'concept.blend'))
 sc=bpy.context.scene;sc.cycles.device='CPU';sc.cycles.samples=24
 data=bpy.data.cameras.new('comparison camera');cam=bpy.data.objects.new('STUDIO_camera',data);bpy.context.collection.objects.link(cam);sc.camera=cam
 target=Vector((.12,0,.084));data.clip_start=.0001;data.clip_end=30
 poses={'front34':((.64,.54,.37),.47),'side':((.12,.70,.084),.46),'rear34':((-.40,.50,.32),.47),'front':((.80,0,.084),.33),'exploded':((.63,.55,.50),.66),'section':((.64,.54,.37),.47)}
 for view in views:
  originals={};lens_hidden={};section_hidden={}
  if view=='pov':
   # A virtual camera at the entrance pupil must not render the illustrative lens in front of itself.
   for o in sc.objects:
    if o.name.startswith('Camera_lens'):
     lens_hidden[o]=o.hide_render;o.hide_render=True
   C,R,D=camera_pose('astra');cam.location=Vector(C*.001)
   rot=Matrix(np.column_stack([-R[:,1],R[:,2],-R[:,0]]).tolist());cam.rotation_euler=rot.to_euler();data.type='PERSP';data.lens=36/(2*math.tan(math.radians(60)));data.sensor_width=36;data.sensor_fit='HORIZONTAL'
   # 1400x1000 image with non-square display pixels yields exactly 120x80 optics.
   sc.render.pixel_aspect_x=(math.tan(math.radians(60))/math.tan(math.radians(40)))/(1400/1000);sc.render.pixel_aspect_y=1
  else:
   loc,scale=poses[view];cam.location=loc;data.type='ORTHO';data.ortho_scale=scale
   aim=Vector((.12,0,.17)) if view=='exploded' else target
   cam.rotation_euler=(aim-cam.location).to_track_quat('-Z','Y').to_euler();sc.render.pixel_aspect_x=1;sc.render.pixel_aspect_y=1
  if view=='exploded':
   for o in sc.objects:
    if o.name.startswith(cid+'_') or o.name.startswith(('painted','windshield','door','wheel arch','headlight','tail lamp','rear tail','hood centre')):
     originals[o]=o.location.copy();o.location.z+=.145
     if '_L' in o.name:o.location.y+=.055
     if '_R' in o.name:o.location.y-=.055
     if '_front_' in o.name:o.location.x+=.035
     if '_rear_' in o.name:o.location.x-=.035
     if not o.name.startswith(cid+'_'):o.hide_render=True
  if view=='section':
   for o in sc.objects:
    if (o.name.startswith(cid+'_') and ('_L' in o.name or 'splice' in o.name)) or o.name.startswith(('painted','windshield','door','wheel arch','headlight','tail lamp','rear tail','hood centre')):
     section_hidden[o]=o.hide_render;o.hide_render=True
  bpy.data.objects['STUDIO_floor'].hide_render=view in ['side','front']
  sc.render.filepath=str(dest/f'astra_{cid}_{view}.png');bpy.ops.render.render(write_still=True)
  for o,loc in originals.items():o.location=loc;o.hide_render=False
  for o,hidden in lens_hidden.items():o.hide_render=hidden
  for o,hidden in section_hidden.items():o.hide_render=hidden
  print('RENDERED',cid,view,flush=True)

if __name__=='__main__':
 args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
 cid=args[0] if args else 'C3';mode=args[1] if len(args)>1 else 'build'
 if mode in ['build','all']:build(cid)
 if mode in ['render','all']:render(cid,args[2:] or ['front34','side','rear34','front','pov'])
 sys.stdout.flush();sys.stderr.flush();os._exit(0)
