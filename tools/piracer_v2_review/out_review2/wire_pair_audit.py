"""Exact minimum distances between all saved round-wire polyline segments.
Each constrained quadratic minimum is either an interior stationary point or
one of the four segment-boundary minima. No mesh/ray-parity assumptions.
"""
import json
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent/'analysis';w=json.loads((O/'actual_wire_paths.json').read_text())
w={k:v for k,v in w.items() if k!='CSI_white_16mm_ribbon'}
def closest(p,q):
    a=p[:-1,None,:];b=q[None,:-1,:];u=np.diff(p,axis=0)[:,None,:];v=np.diff(q,axis=0)[None,:,:];d=a-b
    uu=(u*u).sum(2);vv=(v*v).sum(2);uv=(u*v).sum(2);ud=(u*d).sum(2);vd=(v*d).sum(2)
    den=uu*vv-uv*uv;good=den>1e-12
    s=np.divide(uv*vd-vv*ud,den,out=np.zeros_like(den),where=good);t=np.divide(uu*vd-uv*ud,den,out=np.zeros_like(den),where=good)
    candidates=[(s,t,good&(s>=0)&(s<=1)&(t>=0)&(t<=1))]
    for fixed in [0.,1.]:
        candidates.append((np.full_like(den,fixed),np.clip((vd+fixed*uv)/vv,0,1),np.ones_like(good)))
        candidates.append((np.clip((fixed*uv-ud)/uu,0,1),np.full_like(den,fixed),np.ones_like(good)))
    best=None
    for s,t,valid in candidates:
        delta=d+s[:,:,None]*u-t[:,:,None]*v;dist=(delta*delta).sum(2);dist[~valid]=np.inf
        i,j=np.unravel_index(np.argmin(dist),dist.shape);value=float(np.sqrt(dist[i,j]))
        if best is None or value<best[0]:best=(value,(a[i,0]+s[i,j]*u[i,0]).tolist(),(b[0,j]+t[i,j]*v[0,j]).tolist())
    return best
rows=[]
for i,(name,a) in enumerate(w.items()):
    for j,(other,b) in enumerate(w.items()):
        if j<=i:continue
        distance,pa,pb=closest(np.array(a['points_mm']),np.array(b['points_mm']));gap=distance-a['radius_mm']-b['radius_mm']
        rows.append({'a':name,'b':other,'same_lead':a['lead']==b['lead'],'centerline_distance_mm':distance,'surface_gap_mm':gap,'a_point_mm':pa,'b_point_mm':pb})
r={'method':'Exact pairwise segment minimum; surface gap uses the sum of nominal circular wire radii. Negative gap means volumetric overlap, not just touching.','round_wire_pairs':len(rows),'inter_lead_margin_violations':[v for v in rows if not v['same_lead'] and v['surface_gap_mm']<.5-1e-5],'same_lead_penetrations':[v for v in rows if v['same_lead'] and v['surface_gap_mm']<-1e-5],'minimum_inter_lead_gap':min((v for v in rows if not v['same_lead']),key=lambda x:x['surface_gap_mm']),'all_pairs':rows}
(O/'wire_pair_audit.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='all_pairs'},indent=2))
