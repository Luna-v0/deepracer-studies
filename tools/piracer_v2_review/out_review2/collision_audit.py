"""Independent binary STL topology, connected component and signed-volume check."""
import json,struct,collections
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'v2/out/piracer_collision.stl';raw=p.read_bytes();n=struct.unpack_from('<I',raw,80)[0]
assert len(raw)==84+50*n
dt=np.dtype([('normal','<f4',3),('verts','<f4',(3,3)),('attribute','<u2')])
t=np.frombuffer(raw,offset=84,dtype=dt)['verts'].astype(float)
# Exact float-coordinate welding: STL repeats coordinates on each triangle.
v,inv=np.unique(t.reshape(-1,3),axis=0,return_inverse=True);f=inv.reshape(-1,3)
edgefaces=collections.defaultdict(list)
for i,face in enumerate(f):
    for a,b in zip(face,np.roll(face,-1)):edgefaces[tuple(sorted((int(a),int(b))))].append((i,int(a<b)))
adj=[set() for _ in f]
for incidents in edgefaces.values():
    ids=[i for i,_ in incidents]
    for i in ids:adj[i].update(ids)
seen=set();shells=[]
for i in range(len(f)):
    if i in seen:continue
    stack=[i];part=[]
    while stack:
        j=stack.pop()
        if j in seen:continue
        seen.add(j);part.append(j);stack.extend(adj[j]-seen)
    tt=t[part];origin=tt.mean(axis=(0,1));tt=tt-origin
    vol=float(np.einsum('ij,ij->i',tt[:,0],np.cross(tt[:,1],tt[:,2])).sum()/6)
    shells.append({'triangles':len(part),'signed_volume_m3':vol,'bounds_m':[t[part].min(axis=(0,1)).tolist(),t[part].max(axis=(0,1)).tolist()],'vertex_indices':sorted(set(f[part].ravel().tolist()))})
vertex_links=[{'components':[i,j], 'shared_vertices':len(set(a['vertex_indices']) & set(b['vertex_indices']))} for i,a in enumerate(shells) for j,b in enumerate(shells) if j>i and set(a['vertex_indices']) & set(b['vertex_indices'])]
for shell in shells:del shell['vertex_indices']
r={'vertex_only_component_links':vertex_links,'triangles':n,'vertices_after_exact_weld':len(v),'shells':len(shells),'nonmanifold_edges':sum(len(q)!=2 for q in edgefaces.values()),'inconsistently_oriented_edges':sum(len(q)==2 and q[0][1]==q[1][1] for q in edgefaces.values()),'degenerate_triangles':int((np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)<1e-15).sum()),'all_volumes_positive':all(s['signed_volume_m3']>0 for s in shells),'minimum_volume_m3':min(s['signed_volume_m3'] for s in shells),'bounds_m':[v.min(0).tolist(),v.max(0).tolist()],'components':shells,'note':'Closed positive-volume components do not establish a disjoint union or physical mass/CoM.'}
(ROOT/'out_review2/analysis/collision_audit.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='components'},indent=2))
