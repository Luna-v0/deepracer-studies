import bpy
s=bpy.context.scene
print('SETTINGS',s.view_settings.exposure,s.view_settings.gamma,s.render.engine,s.render.pixel_aspect_x,s.render.pixel_aspect_y,s.unit_settings.scale_length)
print('LIGHTS',[(o.name,o.data.energy) for o in s.objects if o.type=='LIGHT'])
print('OVERRIDE',[(v.name,str(v.material_override)) for v in s.view_layers])
print('RENDER',s.render.use_compositing)
print('CAMS',[(o.name,tuple(o.location)) for o in s.objects if o.type=='CAMERA'])
