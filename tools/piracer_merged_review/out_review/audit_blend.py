import bpy, json, hashlib, sys
import numpy as np
from pathlib import Path
from mathutils import Matrix, Vector
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'out_review'

def snapshot(path):
    bpy.ops.wm.open_mainfile(filepath=str(path))
    bpy.context.view_layer.update()
    result={}
    for o in bpy.data.objects:
        if o.type not in {'MESH','CURVE','FONT','EMPTY'}: continue
        item={'type':o.type,'group':o.get('stage_group',''),'collections':[c.name for c in o.users_collection],
              'centre_mm':list(o.matrix_world.translation*1000),'size_mm':list(o.dimensions*1000),
              'matrix':np.asarray(o.matrix_world).tolist(),'lift_mm':o.get('assembly_lift_mm',0)}
        if o.type in {'MESH','CURVE','FONT'}:
            ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get()); me=ev.to_mesh()
            verts=np.array([o.matrix_world@v.co for v in me.vertices],dtype=float)*1000
            if len(verts):
                item.update(min_mm=verts.min(0).tolist(),max_mm=verts.max(0).tolist(),vertices=len(verts),
                            world_vertex_hash=hashlib.sha256(np.round(verts,5).tobytes()).hexdigest())
            ev.to_mesh_clear()
        result[o.name]=item
    return result

original=snapshot(ROOT/'out/piracer.blend')
merged=snapshot(OUT/'piracer_review.blend')
(OUT/'analysis/original_objects.json').write_text(json.dumps(original,indent=2))
(OUT/'analysis/merged_objects.json').write_text(json.dumps(merged,indent=2))
changed=[]
for name in sorted(original.keys() & merged.keys()):
    a,b=original[name],merged[name]
    if a.get('world_vertex_hash')!=b.get('world_vertex_hash') or not np.allclose(a['matrix'],b['matrix'],atol=1e-8):
        changed.append({'name':name,'group':b['group'],'centre_delta_mm':(np.array(b['centre_mm'])-a['centre_mm']).tolist(),
                        'size_delta_mm':(np.array(b['size_mm'])-a['size_mm']).tolist(),
                        'vertex_geometry_changed':a.get('world_vertex_hash')!=b.get('world_vertex_hash')})
report={'common':len(original.keys() & merged.keys()),'unchanged_count':len(original.keys() & merged.keys())-len(changed),
        'changed':changed,'removed':sorted(original.keys()-merged.keys()),'added':sorted(merged.keys()-original.keys())}
(OUT/'analysis/object_diff.json').write_text(json.dumps(report,indent=2))
print('GEOMETRY_DIFF',len(original),len(merged),len(changed),flush=True)

s=bpy.context.scene
s.render.engine='CYCLES';s.cycles.samples=16;s.cycles.use_denoising=True;s.cycles.denoiser='OPENIMAGEDENOISE'
if hasattr(s.cycles,'denoising_use_gpu'):s.cycles.denoising_use_gpu=False
s.cycles.device='CPU'; attempts=[]
cp=bpy.context.preferences.addons['cycles'].preferences
for backend in ('OPTIX','CUDA'):
    try:
        cp.compute_device_type=backend;cp.refresh_devices()
        ds=[d for d in cp.devices if d.type==backend]
        attempts.append({'backend':backend,'devices':[d.name for d in ds]})
        if ds:
            for d in cp.devices:d.use=d.type==backend
            s.cycles.device='GPU';break
    except Exception as e:attempts.append({'backend':backend,'error':str(e)})
(OUT/'analysis/overlay_device.json').write_text(json.dumps({'attempts':attempts,'selected':s.cycles.device},indent=2))
print('DEVICE',attempts,s.cycles.device,flush=True)
s.render.threads_mode='FIXED';s.render.threads=8
s.render.resolution_percentage=100;s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGBA';s.render.film_transparent=True
fit=json.loads((ROOT/'out/analysis/fit.json').read_text())
camd=bpy.data.cameras.new('Review_solved_camera');cam=bpy.data.objects.new('Review_solved_camera',camd);s.collection.objects.link(cam);s.camera=cam
camd.sensor_fit='HORIZONTAL';camd.sensor_width=36;camd.clip_start=.001;camd.clip_end=20
print('COLLECTIONS',[(c.name,len(c.objects)) for c in bpy.data.collections],flush=True)
for key,po in fit['poses'].items():
    for o in bpy.data.objects:
        groups=[c.name for c in o.users_collection]
        o.hide_render=any(x.startswith(('90_','91_')) or 'GUIDE' in x for x in groups)
        if o.get('stage_group') in ['pi','hat','camera','led','electronics','wiring','tail']:o.hide_render=True
        if any(x in ['Boards_nominal','Wiring_documented_nets','Tail_LED_estimated'] for x in groups):o.hide_render=True
        if not po['deck'] and (o.get('stage_group')=='deck' or o.name.startswith('Deck_')):o.hide_render=True
        if o.name=='Studio_table':o.hide_render=True
    r=np.array(po['rvec']);theta=np.linalg.norm(r);R=Matrix.Rotation(theta,3,Vector(r/theta));t=Vector(po['tvec_mm'])*.001
    cam.matrix_world=(R.transposed()@Matrix.Diagonal((1,-1,-1))).to_4x4();cam.location=-(R.transposed()@t)
    w,h=po['size'];camd.lens=po['K'][0][0]*36/w;camd.shift_x=camd.shift_y=0
    s.render.resolution_x=w;s.render.resolution_y=h;s.render.filepath=str(OUT/'overlays'/f'model_{int(key):02}.png')
    print('RENDER_PHOTO',key,flush=True)
    try:bpy.ops.render.render(write_still=True)
    except RuntimeError:
        s.cycles.device='CPU';bpy.ops.render.render(write_still=True)
