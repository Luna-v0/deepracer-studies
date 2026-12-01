"""Repair surface appearance without changing checked CAD geometry or print meshes."""
import sys, os, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bpy
import build_concepts as B
cid=sys.argv[sys.argv.index('--')+1]
dest=B.OUT/cid
bpy.ops.wm.open_mainfile(filepath=str(dest/'concept.blend'))
parts=[bpy.data.objects[p['name']] for p in json.loads((dest/'parts.json').read_text())]
for o in list(bpy.context.scene.objects):
 if o.name.startswith(('headlight marking','rear tail marking')):bpy.data.objects.remove(o,do_unlink=True)
B.paint_material(cid,json.loads((dest/'parameters.json').read_text()),dest,parts)
for mode in ['assembly','bodywork']:
 bpy.ops.object.select_all(action='DESELECT')
 for o in bpy.context.scene.objects:
  if o.type not in {'MESH','CURVE'} or o.name.startswith('STUDIO'):continue
  if mode=='assembly' or o in parts or o.name.startswith(('windshield','door','wheel arch','hood centre')):o.select_set(True)
 bpy.ops.export_scene.gltf(filepath=str(dest/(mode+'.glb')),export_format='GLB',use_selection=True,export_apply=True)
bpy.ops.wm.save_as_mainfile(filepath=str(dest/'concept.blend'))
B.render(cid,['front34','side','rear34','front','pov','exploded' if cid in ['C3','H4'] else 'section'])
sys.stdout.flush();sys.stderr.flush();os._exit(0)
