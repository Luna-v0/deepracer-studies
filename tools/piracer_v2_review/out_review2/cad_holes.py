import numpy as np,json,collections
from pathlib import Path
p=Path('inputs/pimount_cad/PiMount v1.3-Plate-NoLegs.stl');dt=np.dtype([('n','<f4',3),('v','<f4',(3,3)),('a','<u2')]);tri=np.frombuffer(p.read_bytes(),dtype=dt,offset=84)['v'];top=tri[np.all(abs(tri[:,:,2]-16)<1e-4,axis=1)]
edges=collections.Counter()
for t in top:
 for i in range(3):edges[tuple(sorted([tuple(np.round(t[i,:2],4)),tuple(np.round(t[(i+1)%3,:2],4))]))]+=1
adj=collections.defaultdict(set)
for (a,b),n in edges.items():
 if n==1:adj[a].add(b);adj[b].add(a)
loops=[];seen=set()
for a in adj:
 if a in seen:continue
 todo=[a];part=[]
 while todo:
  u=todo.pop()
  if u in seen:continue
  seen.add(u);part.append(u);todo.extend(adj[u]-seen)
 vv=np.array(part);loops.append({'centre_bbox':((vv.max(0)+vv.min(0))/2).tolist(),'extent':np.ptp(vv,axis=0).tolist(),'vertices':len(vv)})
Path('out_review2/analysis/plate_top_boundary_loops.json').write_text(json.dumps(loops,indent=2));print(json.dumps(loops,indent=1))
