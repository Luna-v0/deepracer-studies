import bpy, bmesh
o = bpy.data.objects["NOSE"]
bm = bmesh.new(); bm.from_mesh(o.data)
bad = [e for e in bm.edges if not e.is_manifold]
print("NOSE non-manifold edges:", len(bad))
for e in bad:
    a, b = e.verts
    print([round(c, 2) for c in a.co], "->", [round(c, 2) for c in b.co], "faces", len(e.link_faces))
bm.free()
