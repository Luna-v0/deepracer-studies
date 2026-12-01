import sys
from pathlib import Path
import bpy
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O));import build_bodywork as b
bpy.ops.wm.open_mainfile(filepath=str(O/'bodywork.blend'))
for o in list(bpy.context.scene.objects):
 if o.name.startswith(('STUDIO_','softbox','Astra_review')):bpy.data.objects.remove(o,do_unlink=True)
b.opts.variant=bpy.context.scene.get('bodywork_variant',b.opts.variant)
b.PARTS=[o for o in bpy.context.scene.objects if o.get('bodywork')]
b.CAR=[o for o in bpy.context.scene.objects if o.type in {'MESH','CURVE'} and not o.get('bodywork')]
b.renders()

# All requested outputs have been saved; avoid sandbox audio teardown hang.
import os,sys
sys.stdout.flush();sys.stderr.flush();os._exit(0)
