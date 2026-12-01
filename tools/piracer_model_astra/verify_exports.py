"""Read-only export checks: STL topology/scale, GLB container/units/links, figures.
Run after Blender and compose_figures.py. No input or model mutation.
"""
from pathlib import Path
import json,struct,collections,math,hashlib
import numpy as np
from PIL import Image
OUT=Path('out');P=json.loads((OUT/'piracer_params.yaml').read_text());S=P['simulator'];result={'checks':{},'warnings':[]}
def check(name,condition,detail):
 result['checks'][name]={'pass':bool(condition),'detail':detail}
 if not condition:print('FAIL',name,detail)
# Binary STL triangles, manifold components and metre scale.
b=(OUT/'piracer_collision.stl').read_bytes();n=struct.unpack_from('<I',b,80)[0]
check('STL_nonempty_binary',n>0 and len(b)==84+50*n,{'triangles':n,'bytes':len(b)})
dt=np.dtype([('normal','<f4',(3,)),('v','<f4',(3,3)),('attribute','<u2')]);tri=np.frombuffer(b,dtype=dt,count=n,offset=84)['v'].astype(float)
vertices,inv=np.unique(np.round(tri.reshape(-1,3),8),axis=0,return_inverse=True);faces=inv.reshape(-1,3)
edges=collections.Counter(tuple(sorted((int(f[i]),int(f[(i+1)%3])))) for f in faces for i in range(3));bad=[e for e,count in edges.items() if count!=2]
check('STL_all_shell_edges_manifold',not bad,{'weld_tolerance_m':1e-8,'nonmanifold_edges':len(bad),'vertices':len(vertices)})
parent=list(range(len(vertices)))
def find(x):
 while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
 return x
for a,c in edges:
 ra,rc=find(a),find(c)
 if ra!=rc:parent[ra]=rc
components=collections.defaultdict(list)
for i,f in enumerate(faces):components[find(int(f[0]))].append(i)
volumes=[float(np.sum(np.einsum('ij,ij->i',tri[ix,0],np.cross(tri[ix,1],tri[ix,2])))/6) for ix in components.values()]
check('STL_closed_shell_volumes_positive',all(x>0 for x in volumes),{'shells':len(volumes),'volumes_m3':volumes,'note':'Overlapping closed submeshes form a compound collider; not a boolean union.'})
lo=vertices.min(0);hi=vertices.max(0)
check('STL_metre_bounds',.2<hi[0]-lo[0]<.35 and .12<hi[1]-lo[1]<.23 and -.0001<=lo[2]<.0001,{'min_m':lo.tolist(),'max_m':hi.tolist(),'dimensions_m':(hi-lo).tolist()})
check('STL_width_matches_params',abs((hi-lo)[1]-(max(S['front_track_m'],S['rear_track_m'])+S['wheel_width_m']))<.0001,{'actual_m':float((hi-lo)[1]),'expected_m':max(S['front_track_m'],S['rear_track_m'])+S['wheel_width_m']})
# GLB header, JSON, mesh index and canonical frame positions.
b=(OUT/'piracer.glb').read_bytes();magic,ver,total=struct.unpack_from('<4sII',b,0);size,kind=struct.unpack_from('<I4s',b,12);g=json.loads(b[20:20+size]);nodes=g['nodes'];names={node.get('name'):i for i,node in enumerate(nodes)}
check('GLB_valid_container',magic==b'glTF' and ver==2 and total==len(b) and kind==b'JSON',{'bytes':len(b),'nodes':len(nodes),'meshes':len(g.get('meshes',[]))})
check('GLB_visual_only',not any(x.startswith('COLLISION') or x.startswith('Studio_') or x.startswith('Guide_') for x in names if x),{'excluded':'collision meshes, studio lights/cameras/table and exploded guides'})
def local(node):
 if 'matrix' in node:return np.array(node['matrix']).reshape(4,4).T
 q=node.get('rotation',[0,0,0,1]);x,y,z,w=q
 r=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
 m=np.eye(4);m[:3,:3]=r@np.diag(node.get('scale',[1,1,1]));m[:3,3]=node.get('translation',[0,0,0]);return m
parents={child:i for i,node in enumerate(nodes) for child in node.get('children',[])}
def world(i):return (world(parents[i]) if i in parents else np.eye(4))@local(nodes[i])
for name in ['base_link','camera_link','camera_optical_frame','tail_LED_ESTIMATE']:check('GLB_link_'+name,name in names,{'node':names.get(name)})
if 'camera_link' in names:
 c=world(names['camera_link'])[:3,3];x,y,z=S['camera_position_m'];expected=np.array([x,z,-y]);check('GLB_camera_metres_Y_up',np.linalg.norm(c-expected)<1e-5,{'actual_glTF_m':c.tolist(),'expected_glTF_m':expected.tolist()})
check('GLB_tail_marker_flag',nodes[names['tail_LED_ESTIMATE']].get('extras',{}).get('estimated')==True,nodes[names['tail_LED_ESTIMATE']].get('extras',{}))
# Every final requested figure exists, decodes, and is nonblank.
figures=['stage_1_normal','stage_2_exploded','stage_3_complete','stages_strip','hero_complete','view_front','view_side','view_top','view_iso','technical_views']
for name in figures:
 path=OUT/'renders'/(name+'.png')
 if not path.exists():check('figure_'+name,False,'missing');continue
 im=Image.open(path);im.load();ar=np.array(im.convert('RGB'));check('figure_'+name,ar.std()>5,{'size':im.size,'bytes':path.stat().st_size,'pixel_sd':float(ar.std())})
for k in [3,5,6,8,9,11,12]:
 path=OUT/'overlays'/f'overlay_{k:02}.jpg';im=Image.open(path);im.load();check('overlay_'+str(k),True,{'size':im.size,'bytes':path.stat().st_size})
# Input manifests make the scope and original-file provenance explicit.
manifest=json.loads((OUT/'analysis/photo_manifest.json').read_text());check('EXIF_transpose_manifest',len(manifest)==16 and {x['orientation'] for x in manifest}=={1,3,6,8}, {'orientations':[x['orientation'] for x in manifest],'photo_1_role':manifest[0]['role']})
check('simulator_placeholders',S['mass_kg'] is None and S['steering_lock_deg'] is None,'Unknown values remain null; no invented mass or steering lock.')
size=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file());check('out_below_150_MB',size<150_000_000,{'bytes':size,'MB_decimal':size/1e6})
result['all_pass']=all(x['pass'] for x in result['checks'].values());(OUT/'analysis/export_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));raise SystemExit(0 if result['all_pass'] else 1)
