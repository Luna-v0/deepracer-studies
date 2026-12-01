import bpy

# All dimensions in mm. MEASURED = caliper on the real car; ESTIMATE = still a v1 guess.
PIN_DIA = 4.0            # MEASURED: car body pin
PIN_HOLE_DIA = 4.3       # MEASURED: mating hole on the car (0.3 mm clearance)
PRINT_HOLE_COMP = 0.3    # MEASURED: v1 bore drawn 3.6 printed ~3.3 on the user's printer
FIT_SLACK = 2.0          # first-print slack on car-locating holes (user OK with a wobbly v2)
PIN_BORE = PIN_HOLE_DIA + PRINT_HOLE_COMP + FIT_SLACK
SOCKET_WALL = 2.0        # min wall around the bore for FDM strength
SOCKET_OD = PIN_BORE + 2 * SOCKET_WALL
SOCKET_DROP = 6.0        # ESTIMATE: how far the socket hangs below the plate
PIN_PITCH = 129.8 - PIN_DIA  # MEASURED: 129.8 across outer edges of both pins -> 125.8 c-c
# REAR pin at y=0 is the SHORT one (13 mm tall); FRONT pin at y=PIN_PITCH is the TALL one (15 mm). Notch marks the rear.
STAB_DY_SHORT = 22.0     # MEASURED (assumed centre-to-centre): short pin -> its screw hole, outward
STAB_DY_TALL = 26.0      # MEASURED (assumed centre-to-centre): tall pin -> its screw hole, outward
STAB_DX = 5.0            # ESTIMATE: stab screw offset from centreline
SLOT_COMP = 1.25         # MEASURED: v1 elliptical slots printed ~1.2-1.3 narrower than drawn
STAB_W = 5.2 + SLOT_COMP # printed target 5.2 (ESTIMATE: stab screw size unknown)
STAB_L = 13.0 + FIT_SLACK  # overall slot length (fore-aft adjustment)
PLATE_W = 60.0           # ESTIMATE: available chassis width
PLATE_T = 4.0
END_MARGIN = 4.0         # plastic left between a stab slot's end and the plate end
NOTCH_DIA = 4.0          # orientation notch on the side edge at the short pin
PI_CENTER_Y = PIN_PITCH / 2
PI_HOLES = [(0, 49.67), (0, -49.67), (20.25, 44.33), (-20.25, 44.33), (20.25, -44.33), (-20.25, -44.33)]  # upstream PiMount Sketch004
PI_SLOT_W = 2.9 + SLOT_COMP  # printed target 2.9 = M2.5 clearance
PI_SLOT_L = 8.0              # overall slot length (fore-aft adjustment)

bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete()
def box(n,cx,cy,cz,sx,sy,sz):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(cx,cy,cz))
    o=bpy.context.active_object; o.name=n; o.scale=(sx,sy,sz); bpy.ops.object.transform_apply(scale=True); return o
def cyl(cx,cy,dia,zc=2,depth=30,sy=1.0):
    bpy.ops.mesh.primitive_cylinder_add(radius=dia/2, depth=depth, location=(cx,cy,zc), vertices=48)
    o=bpy.context.active_object
    if sy!=1.0: o.scale=(1,sy,1); bpy.ops.object.transform_apply(scale=True)
    return o
def slot(cx,cy,w,l):
    """Straight-sided fore-aft slot with round ends; returns the cutter pieces."""
    r=w/2; d=l/2-r
    return [cyl(cx,cy-d,w), cyl(cx,cy+d,w), box("slot",cx,cy,2,w,2*d,30)]
def boolean(target, tool, op):
    m=target.modifiers.new("b","BOOLEAN"); m.operation=op; m.object=tool
    bpy.context.view_layer.objects.active=target; bpy.ops.object.modifier_apply(modifier="b")
    bpy.data.objects.remove(tool, do_unlink=True)

y0 = -(STAB_DY_SHORT + STAB_L/2 + END_MARGIN)
y1 = PIN_PITCH + STAB_DY_TALL + STAB_L/2 + END_MARGIN
plate=box("Adapter", 0, (y0+y1)/2, PLATE_T/2, PLATE_W, y1-y0, PLATE_T)

pins=[(0,0),(0,PIN_PITCH)]
for (px,py) in pins:
    depth = SOCKET_DROP + 1  # 1 mm into the plate for a clean weld
    tube=cyl(px,py,SOCKET_OD, zc=1-depth/2, depth=depth)
    boolean(plate, tube, 'UNION')

cutters=[cyl(px,py,PIN_BORE) for (px,py) in pins]
for sx in (STAB_DX, -STAB_DX):
    cutters += slot(sx, -STAB_DY_SHORT, STAB_W, STAB_L)
    cutters += slot(sx, PIN_PITCH+STAB_DY_TALL, STAB_W, STAB_L)
cutters.append(cyl(PLATE_W/2, 0, NOTCH_DIA))
for hx,hy in PI_HOLES:
    cutters += slot(hx, PI_CENTER_Y+hy, PI_SLOT_W, PI_SLOT_L)
for c in cutters:  # one boolean per cutter: slot pieces overlap each other
    boolean(plate, c, 'DIFFERENCE')

plate.select_set(True)
out=__file__.replace(".gen.py",".stl")
try: bpy.ops.wm.stl_export(filepath=out, export_selected_objects=True)
except Exception: bpy.ops.export_mesh.stl(filepath=out, use_selection=True)
print("WROTE",out)
