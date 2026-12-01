import sys,os,bmesh
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
rows={}
for variant in ['astra','fable','roll4']:
 g=geometry('fable',variant)['NOSE'];rot,origin=frame(variant);v=(np.array(g['vertices'])-origin)@rot;f=np.array(g['triangles']);bpy.ops.object.select_all(action='DESELECT')
 mesh=bpy.data.meshes.new('nose');mesh.from_pydata(v.tolist(),[],f.tolist());obj=bpy.data.objects.new('nose',mesh);bpy.context.scene.collection.objects.link(obj);obj.select_set(True);bpy.context.view_layer.objects.active=obj
 # Resolve intersecting/coincident interior faces with exact self-union.
 other=obj.copy();other.data=obj.data.copy();bpy.context.scene.collection.objects.link(other)
 mod=obj.modifiers.new('resolve','BOOLEAN');mod.operation='UNION';mod.object=other;mod.solver='EXACT';mod.use_self=True;mod.use_hole_tolerant=True
 bpy.ops.object.modifier_apply(modifier=mod.name);bpy.data.objects.remove(other,do_unlink=True)
 obj.data.calc_loop_triangles();vv=np.array([tuple(p.co) for p in obj.data.vertices]);ff=np.array([tuple(t.vertices) for t in obj.data.loop_triangles]);top=topology(vv[ff]);rows[variant]=top;print(variant,top,flush=True)
 save(R/'recovered_fable'/variant/'nose_union_probe.json',{'vertices':vv.tolist(),'triangles':ff.tolist(),'topology':top})
save(R/'repair_probe.json',rows);sys.stdout.flush();sys.stderr.flush();os._exit(0)
