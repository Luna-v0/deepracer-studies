import bpy, bmesh, time
from mathutils import Vector
m = bpy.types.BooleanModifier.bl_rna.properties['solver']
print("SOLVERS", [e.identifier for e in m.enum_items])
print("MATMODE", [e.identifier for e in bpy.types.BooleanModifier.bl_rna.properties['material_mode'].enum_items])
def mk(name, size, loc, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=size, location=loc)
    o = bpy.context.active_object; o.name = name
    mt = bpy.data.materials.new(mat); o.data.materials.append(mt)
    return o
for solver in ("EXACT", "MANIFOLD"):
    a = mk("A_" + solver, 50, (0, 0, 0), "mA"); b = mk("B_" + solver, 30, (40, 0, 0), "mB")
    t = time.time()
    md = a.modifiers.new("b", 'BOOLEAN'); md.operation = 'DIFFERENCE'; md.object = b; md.solver = solver
    try:
        md.material_mode = 'TRANSFER'
    except Exception as e:
        print("matmode err", e)
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(a.evaluated_get(dg))
    print(solver, "time", round(time.time() - t, 3), "faces", len(me.polygons), "mats", [m_.name for m_ in me.materials], "mat idx used", sorted(set(p.material_index for p in me.polygons)))
    bm = bmesh.new(); bm.from_mesh(me)
    print("  manifold", all(e.is_manifold for e in bm.edges), "vol", round(bm.calc_volume(signed=True)))
