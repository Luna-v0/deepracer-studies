import bpy,json,struct
from pathlib import Path
root=Path(__file__).resolve().parent;bpy.ops.wm.open_mainfile(filepath=str(root/'out/piracer.blend'))
for name in ['Tyre rubber | fine roughness','Moulded black nylon','Blue anodised aluminium']:
 m=bpy.data.materials[name];p=m.node_tree.nodes.get('Principled BSDF');print(name,list(p.inputs['Base Color'].default_value))
print('EXPOSURE',bpy.context.scene.view_settings.exposure,'WORLD',bpy.context.scene.world.node_tree.nodes.get('Background').inputs['Strength'].default_value)
print('STL options',[(x.identifier,x.default) for x in bpy.ops.wm.stl_export.get_rna_type().properties if x.type in ['BOOLEAN','STRING']])
cs=bpy.data.collections['90_COLLISION'];bpy.ops.object.select_all(action='DESELECT')
for o in cs.objects:o.hide_set(False);o.hide_render=False;o.select_set(True)
print('COLLISION_SELECTED',[(o.name,o.visible_get(),o.hide_get(),o.hide_render) for o in bpy.context.selected_objects])
bpy.ops.wm.stl_export(filepath=str(root/'out/piracer_collision.stl'),export_selected_objects=True,apply_modifiers=True,global_scale=1,ascii_format=False)
print('STL_SIZE', (root/'out/piracer_collision.stl').stat().st_size)
