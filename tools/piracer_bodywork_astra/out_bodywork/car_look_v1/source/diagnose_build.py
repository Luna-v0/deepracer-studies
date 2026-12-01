import bpy,sys,os
bpy.ops.mesh.primitive_cube_add()
o=bpy.context.object;m=o.modifiers.new('test','BOOLEAN')
print('SOLVERS',list(m.bl_rna.properties['solver'].enum_items.keys()),flush=True)
for name in ['bpy','manifold3d','PIL','scipy','trimesh']:
 try:mod=__import__(name);print('MODULE',name,'YES',flush=True)
 except ImportError:print('MODULE',name,'NO',flush=True)
sys.stdout.flush();os._exit(0)
