import bpy,sys,os
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent.parent
bpy.ops.wm.open_mainfile(filepath=str(root/'review_fable/bodywork.blend'))
for nm in ['CAGE','CAGE_on_car','NOSE','NOSE_on_car','PiMount_plate_exact_STL','Camera_lens_glass']:
 o=bpy.data.objects.get(nm)
 if o:print(nm,'matrix',list(map(list,o.matrix_world)),'dims',list(o.dimensions),'v0',list(o.data.vertices[0].co),'collections',[c.name for c in o.users_collection],flush=True)
print('units',bpy.context.scene.unit_settings.scale_length,flush=True)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
