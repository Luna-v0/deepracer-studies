"""Presentation of the supplied merged saved scene (no rebuilding the model).
Only camera, lighting/studio, visibility, exploded translations and guides change.
The first three stages share exactly the same 50 mm camera and resolution.
"""
import bpy,json,math,sys,time,os
from pathlib import Path
from mathutils import Vector
import numpy as np
ROOT=Path(__file__).resolve().parents[1];O=ROOT/'out_review';R=O/'renders'
bpy.ops.wm.open_mainfile(filepath=str(O/'piracer_review.blend'));bpy.context.view_layer.update()
bpy.context.preferences.filepaths.save_version=0
s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=64;s.cycles.use_denoising=True;s.cycles.denoiser='OPENIMAGEDENOISE'
if hasattr(s.cycles,'denoising_use_gpu'):s.cycles.denoising_use_gpu=False
s.cycles.max_bounces=7;s.cycles.diffuse_bounces=3;s.cycles.glossy_bounces=3
s.cycles.adaptive_threshold=.035;s.cycles.time_limit=420
s.render.threads_mode='FIXED';s.render.threads=8
s.render.resolution_x=1440;s.render.resolution_y=1400;s.render.resolution_percentage=100
s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB';s.render.film_transparent=False
s.view_settings.view_transform='AgX';s.view_settings.look='AgX - Medium High Contrast'
# GPU attempt order is explicit even though overlays exposed none.
cp=bpy.context.preferences.addons['cycles'].preferences;attempts=[]
for backend in ['OPTIX','CUDA']:
 try:
  cp.compute_device_type=backend;cp.refresh_devices();devices=[d for d in cp.devices if d.type==backend]
  attempts.append({'backend':backend,'devices':[d.name for d in devices]})
  if devices:
   for d in cp.devices:d.use=d.type==backend
   s.cycles.device='GPU';break
 except Exception as e:attempts.append({'backend':backend,'error':str(e)})
print('DEVICE',attempts,s.cycles.device,flush=True)
# Work with world matrices so no child can receive a lift twice.
objects=[o for o in bpy.data.objects if o.type in {'MESH','CURVE','FONT'} and o.get('stage_group') not in ['collision','studio'] and not any(c.name in ['90_COLLISION','99_STUDIO','Exploded_guides'] for c in o.users_collection)]
original={o.name:o.matrix_world.copy() for o in objects}
collection_names=lambda o:[c.name for c in o.users_collection]
for o in bpy.data.objects:
 if any(c.name in ['90_COLLISION','Exploded_guides'] for c in o.users_collection):o.hide_render=True
# Use the saved CC0 studio, with a neutral seamless table for clear silhouettes.
# Keep the packed original table material in the copy, but assign a review surface.
mat=bpy.data.materials.new('Review neutral matte surface');mat.diffuse_color=(.31,.35,.37,1);mat.use_nodes=True
bs=mat.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.31,.35,.37,1);bs.inputs['Roughness'].default_value=.82
if 'Studio_table' in bpy.data.objects:
 table=bpy.data.objects['Studio_table'];table.data=table.data.copy();table.data.materials.clear();table.data.materials.append(mat);table.hide_render=False
# 50 mm front-left rig; target is the centre of assembled + exploded extents.
camd=bpy.data.cameras.new('Review_matched_50mm');cam=bpy.data.objects.new('Review_matched_50mm',camd);s.collection.objects.link(cam);s.camera=cam
camd.type='PERSP';camd.lens=50;camd.sensor_width=36;camd.sensor_fit='HORIZONTAL';camd.clip_start=.001;camd.clip_end=20;camd.dof.use_dof=False

def setcam(loc,target):
 cam.location=Vector(loc);cam.rotation_euler=(Vector(target)-cam.location).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update()
setcam((.63,.54,.46),(.095,0,.145))
# Label-independent detailed manifest makes every lift and visibility reviewable.
lifts={o.name:float(o.get('assembly_lift_mm',20))*.5 for o in objects}
# Explicit residual minimum ensures every displayed physical object is lifted.
lifts={n:max(5.0,v) for n,v in lifts.items()}
manifest={'source':'merged/out/piracer_merged.blend','copy':'out_review/piracer_review.blend','camera':{'lens_mm':50,'matrix_world':np.array(cam.matrix_world).tolist(),'resolution':[1440,1400],'view':'front-left three-quarter; +X front +Y left'},'device_attempts':attempts,'device':s.cycles.device,'samples':64,'denoiser':'OPENIMAGEDENOISE','time_limit_seconds_per_render':420,'lift_mm':lifts,'stages':{},'render_times_seconds':{}}

def visibility(stage):
 for o in objects:
  o.hide_render=False
  cols=collection_names(o)
  if stage=='normal' and (o.get('stage_group') in ['pi','hat','camera','tail','wiring'] or any(c in ['Boards_nominal','Tail_LED_estimated','Wiring_documented_nets'] for c in cols)):o.hide_render=True
  if stage=='exploded' and (o.get('kind') in ['ribbon','servo_lead','jumper','balance','battery_main','motor'] or o.get('stage_group')=='wiring' or o.name.startswith('CSI_blue_stiffener')):o.hide_render=True
 manifest['stages'][stage]={'visible_objects':[o.name for o in objects if not o.hide_render],'hidden_objects':[o.name for o in objects if o.hide_render]}

def render(name):
 s.render.filepath=str(R/name);start=time.monotonic();print('RENDER',name,flush=True)
 try:bpy.ops.render.render(write_still=True)
 except RuntimeError as e:
  manifest.setdefault('render_fallbacks',[]).append({'image':name,'error':str(e)});s.cycles.device='CPU';bpy.ops.render.render(write_still=True)
 manifest['render_times_seconds'][name]=time.monotonic()-start
 (O/'analysis/stage_render_manifest.json').write_text(json.dumps(manifest,indent=2));print('RENDER_DONE',name,manifest['render_times_seconds'][name],flush=True)

visibility('normal');render('stage_1_normal.png')
visibility('exploded')
for o in objects:
 mw=original[o.name].copy();mw.translation.z+=lifts[o.name]/1000;o.matrix_world=mw
bpy.context.view_layer.update()
# Dashed vertical assembly guides from every visible mesh/curve component centre
# to its original mount/reference point. Co-located centres share a line.
verts=[];faces=[];used=set();guide_count=0;radius=.00023
for o in objects:
 if o.hide_render or o.type=='FONT':continue
 local=sum((Vector(v) for v in o.bound_box),Vector())/8
 end=o.matrix_world@local;start=end-Vector((0,0,lifts[o.name]/1000));key=tuple(round(v,5) for v in start)
 if key in used:continue
 used.add(key);guide_count+=1
 for z in np.arange(start.z,end.z,.006):
  z2=min(z+.003,end.z)
  if z2-z<.0005:continue
  j=len(verts)
  for zz in [z,z2]:
   for k in range(6):
    t=k*math.tau/6;verts.append((start.x+radius*math.cos(t),start.y+radius*math.sin(t),zz))
  faces.extend([tuple(j+i for i in range(5,-1,-1)),tuple(j+6+i for i in range(6))])
  faces.extend([(j+i,j+(i+1)%6,j+6+(i+1)%6,j+6+i) for i in range(6)])
mesh=bpy.data.meshes.new('Review_dash_mesh');mesh.from_pydata(verts,[],faces);mesh.update();guide=bpy.data.objects.new('Review_dashed_assembly_guides',mesh);s.collection.objects.link(guide)
gm=bpy.data.materials.new('Review guide slate');gm.diffuse_color=(.09,.18,.23,1);gm.use_nodes=True;gb=gm.node_tree.nodes.get('Principled BSDF');gb.inputs['Base Color'].default_value=(.09,.18,.23,1);gb.inputs['Roughness'].default_value=.6;guide.data.materials.append(gm)
manifest['assembly_guides']={'count':guide_count,'axis':'vehicle +Z','dash_mm':3,'period_mm':6,'radius_mm':radius*1000,'meaning':'drop-line to original component centre/reference mount location; illustrative exploded assembly, not disassembly instructions'}
render('stage_2_exploded.png')
guide.hide_render=True
for o in objects:o.matrix_world=original[o.name]
bpy.context.view_layer.update();visibility('complete');render('stage_3_complete.png')
# Save the complete assembly with matched stage rig before the hero close-up.
bpy.ops.wm.save_as_mainfile(filepath=str(O/'piracer_review.blend'))
setcam((.435,.345,.295),(.105,0,.075));s.render.resolution_x=1800;s.render.resolution_y=1350;s.cycles.samples=96
manifest['hero_camera']={'lens_mm':50,'matrix_world':np.array(cam.matrix_world).tolist(),'resolution':[1800,1350]};render('hero_complete.png')
manifest['device_at_finish']=s.cycles.device;(O/'analysis/stage_render_manifest.json').write_text(json.dumps(manifest,indent=2))
sys.stdout.flush();os._exit(0)
