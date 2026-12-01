"""Check final CAD evidence matches the rendered scene and required deliverables exist."""
import sys, os, json, struct, hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bpy, numpy as np
from PIL import Image
import build_concepts as B
OUT=B.OUT
result={'scope':'Artifact integrity only, not engineering acceptance','concepts':{},'errors':[]}
for cid in ['C3','C4','H3','H4']:
    dest=OUT/cid;parts=json.loads((dest/'parts.json').read_text());g=json.loads((dest/'geometry_vehicle_mm.json').read_text())
    bpy.ops.wm.open_mainfile(filepath=str(dest/'concept.blend'))
    rows=[]
    for part in parts:
        name=part['name'];v,f=B.geom(bpy.data.objects[name]);ref=g[name]
        same_v=v.shape==np.array(ref['vertices']).shape and np.allclose(v,ref['vertices'],atol=1e-4,rtol=0)
        canonical=lambda faces:sorted(tuple(sorted(face)) for face in faces)
        same_f=canonical(f)==canonical(ref['triangles'])
        p=dest/'stl'/f'{name}_print_mm.stl';blob=p.read_bytes();n=struct.unpack_from('<I',blob,80)[0]
        stl_ok=len(blob)==84+50*n and n==len(f)
        ok=bool(same_v and same_f and stl_ok and part['fits_180'] and part['nonmanifold_edges']==0)
        rows.append({'part':name,'checked_mesh_matches_scene':bool(same_v and same_f),'STL_triangle_count':n,'passed':ok})
        if not ok:result['errors'].append(cid+' '+name+' mesh integrity')
    renders=[]
    for view in ['front34','side','rear34','front','pov','exploded' if cid in ['C3','H4'] else 'section']:
        p=dest/f'astra_{cid}_{view}.png'
        if not p.exists():result['errors'].append(str(p)+' missing');continue
        size=Image.open(p).size
        if size!=(1400,1000):result['errors'].append(str(p)+' resolution')
        renders.append({'file':p.name,'pixels':size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    for filename in ['assembly.glb','bodywork.glb']:
        p=dest/filename;blob=p.read_bytes();magic,version,length=struct.unpack_from('<4sII',blob)
        if magic!=b'glTF' or version!=2 or length!=len(blob):result['errors'].append(cid+' '+filename+' invalid header')
    checks=json.loads((dest/'checks.json').read_text())
    for variant,v in checks['variants'].items():
        if v['smoke_sweep'].get('case_count')!=12:result['errors'].append(cid+' '+variant+' smoke incomplete')
        if cid=='C3' and v.get('full_64_case_sweep',{}).get('case_count')!=64:result['errors'].append(cid+' '+variant+' full sweep incomplete')
        if cid!='C3' and 'full_64_case_sweep' in v:result['errors'].append(cid+' unexpected full sweep')
    result['concepts'][cid]={'parts':rows,'renders':renders,'geometry_sha256':hashlib.sha256((dest/'geometry_vehicle_mm.json').read_bytes()).hexdigest()}
result['passed']=not result['errors']
B.savejson(OUT/'artifact_verification.json',result)
print(json.dumps({'passed':result['passed'],'errors':result['errors'],'parts':sum(len(c['parts']) for c in result['concepts'].values()),'renders':sum(len(c['renders']) for c in result['concepts'].values())},indent=2))
sys.stdout.flush();sys.stderr.flush();os._exit(0 if result['passed'] else 1)
