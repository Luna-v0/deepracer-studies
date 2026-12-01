"""Build the declared roll parameter, then independently compare actual vertices.
The v2 builder is the system under test; none of its check/export functions run.
"""
import bpy,json,sys,os,math
import numpy as np
from pathlib import Path
from mathutils.kdtree import KDTree
ROOT=Path(__file__).resolve().parents[1];O=ROOT/'out_review2'
def capture():
    bpy.context.view_layer.update();out={}
    for o in bpy.data.objects:
        row={'group':o.get('stage_group',''),'position_mm':np.array(o.matrix_world.translation,dtype=float)*1000,'matrix':np.array(o.matrix_world),'type':o.type}
        if o.type=='MESH':row['vertices_mm']=np.array([o.matrix_world@v.co for v in o.data.vertices],float)*1000
        out[o.name]=row
    return out
bpy.ops.wm.open_mainfile(filepath=str(ROOT/'v2/out/piracer_merged.blend'));zero=capture()
source=ROOT/'v2/build_merged.py';code=source.read_text();code=code[:code.index('checks = check_model(write=True)')]
sys.argv=['blender','--','--mode','checks','--roll','4','--out',str(O/'roll4')]
ns={'__name__':'__main__','__file__':str(source)};exec(compile(code,str(source),'exec'),ns)
four=capture()
d={k:v['value'] for k,v in json.loads((ROOT/'v2/out/piracer_params.yaml').read_text())['dimensions'].items()}
a=np.deg2rad(d['deck_pitch_deg']);r=np.deg2rad(4)
Ry=np.array([[np.cos(a),0,-np.sin(a)],[0,1,0],[np.sin(a),0,np.cos(a)]])
Rx=np.array([[1,0,0],[0,np.cos(r),-np.sin(r)],[0,np.sin(r),np.cos(r)]])
Q=Ry@Rx@Ry.T;t=np.array([d['rear_pin_x']+62.9+d['deck_offset_x'],0,d['deck_bottom_z']])
rows=[]
groups={'deck','pi','hat','camera','tail','fasteners'}
for name,z in zero.items():
    if name not in four or z['group'] not in groups:continue
    f=four[name]
    if 'vertices_mm' not in z or 'vertices_mm' not in f or z['vertices_mm'].shape!=f['vertices_mm'].shape:continue
    # Only deck fasteners follow roll; chassis wheel screws do not.
    if z['group']=='fasteners' and not name.startswith(('Deck_','Pi_','HAT_','Camera_')):continue
    expected=(z['vertices_mm']-t)@Q.T+t
    def directed_nearest(a,b):
        tree=KDTree(len(b))
        for i,v in enumerate(b):tree.insert(v,i)
        tree.balance()
        return max(tree.find(v)[2] for v in a)
    rows.append({'name':name,'indexwise_vertex_delta_mm':float(np.linalg.norm(f['vertices_mm']-expected,axis=1).max()),'max_vertex_set_distance_mm':max(directed_nearest(expected,f['vertices_mm']),directed_nearest(f['vertices_mm'],expected)),'vertex_centroid_error_mm':float(np.linalg.norm(f['vertices_mm'].mean(0)-expected.mean(0)))})
plate=bpy.data.objects['PiMount_plate_exact_STL'];normals=[];centres=[];areas=[]
for p in plate.data.polygons:
    n=plate.matrix_world.to_3x3()@p.normal
    if n.z>.9:
        normals.append(np.array(n));centres.append(np.array(plate.matrix_world@p.center)*1000);areas.append(p.area)
normal=np.average(normals,axis=0,weights=areas);normal/=np.linalg.norm(normal)
centre=np.average(centres,axis=0,weights=areas);plane_d=float(normal@centre)
# Sample the fitted actual top plane at the three named CAD top datums.
width=d['plate_width'];levels={}
for label,lateral in [('left',width/2),('centre',0),('right',-width/2)]:
    expected=Ry@Rx@np.array([0,lateral,8])+t
    measured_z=(plane_d-normal[0]*expected[0]-normal[1]*expected[1])/normal[2]
    levels[label]={'world_xyz_mm':[float(expected[0]),float(expected[1]),float(measured_z)],'expected_z_mm':float(expected[2])}
camera0=zero['camera_link']['position_mm'];camera4=four['camera_link']['position_mm'];expected=Q@(camera0-t)+t
cam=bpy.data.objects['camera_link'];euler=np.degrees(np.array(cam.matrix_world.to_euler('XYZ')))
# Check core chassis meshes remain fixed, separately from moving deck.
fixed=[]
for name,z in zero.items():
    if name not in four or z['group'] not in {'chassis','wheels','shocks','towers','battery','motor','esc','servo'}:continue
    f=four[name]
    if 'vertices_mm' in z and 'vertices_mm' in f and z['vertices_mm'].shape==f['vertices_mm'].shape:
        fixed.append({'name':name,'max_vertex_movement_mm':float(np.linalg.norm(f['vertices_mm']-z['vertices_mm'],axis=1).max())})
contacts=[]
for o in bpy.data.objects:
    if not o.get('kind') or o.type!='CURVE':continue
    for end,point in [('a',o.data.splines[0].points[0]),('b',o.data.splines[0].points[-1])]:
        cn=o.get('contact_'+end)
        if not cn:continue
        anchor=bpy.data.objects['anchor_'+cn];xyz=np.array(o.matrix_world@point.co.xyz)*1000;origin=np.array(anchor.matrix_world.translation)*1000;axis=np.array(anchor['contact_axis'])
        contacts.append({'wire':o.name,'contact':cn,'lateral_mm':float(np.linalg.norm(np.cross(xyz-origin,axis)))})
result={'roll_input_deg':4,'actual_plate_top_plane_normal':normal.tolist(),'plate_width_mm':width,'plate_top_datums':levels,'camera_zero_mm':camera0.tolist(),'camera_four_mm':camera4.tolist(),'camera_delta_mm':(camera4-camera0).tolist(),'camera_transform_error_mm':float(np.linalg.norm(camera4-expected)),'camera_euler_XYZ_deg':euler.tolist(),'moving_deck_meshes':rows,'maximum_deck_vertex_set_distance_mm':max(x['max_vertex_set_distance_mm'] for x in rows),'maximum_deck_centroid_error_mm':max(x['vertex_centroid_error_mm'] for x in rows),'maximum_CAD_transform_error_mm':max(x['max_vertex_set_distance_mm'] for x in rows if x['name'].startswith('PiMount_')),'fixed_core_meshes':fixed,'maximum_fixed_core_movement_mm':max(x['max_vertex_movement_mm'] for x in fixed),'round_wire_contacts':contacts,'max_round_contact_lateral_mm':max(x['lateral_mm'] for x in contacts),'comparison_note':'CAD merge can reorder vertex indices; compare unordered vertex sets. Rebuilt cylinders may change facet phase about their own axis; report their centroid separately.'}
(O/'analysis/roll_audit.json').write_text(json.dumps(result,indent=2))
bpy.ops.wm.save_as_mainfile(filepath=str(O/'roll4/piracer_roll4_audited.blend'))
print(json.dumps({k:v for k,v in result.items() if k not in ('moving_deck_meshes','fixed_core_meshes','round_wire_contacts')},indent=2),flush=True)
os._exit(0)
