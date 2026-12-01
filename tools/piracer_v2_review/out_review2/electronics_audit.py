"""Independent saved-mesh audit. Does not import or call the v2 checker.
Geometry is in mm during all calculations. POLY paths come from actual splines,
ribbon sections from mesh vertices; ID properties only identify intended nets.
"""
import bpy, json, os, math
import numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out_review2/analysis'
bpy.ops.wm.open_mainfile(filepath=str(ROOT/'v2/out/piracer_merged.blend'))
bpy.context.view_layer.update(); dg=bpy.context.evaluated_depsgraph_get()
def world(o,vs):return np.array([o.matrix_world@Vector(v[:3]) for v in vs],float)*1000
def unit(v):return v/np.linalg.norm(v,axis=-1,keepdims=True)
def radius(p):
    a=np.diff(p,axis=0)[:-1];b=np.diff(p,axis=0)[1:]
    den=2*np.linalg.norm(np.cross(a,b),axis=1)
    rr=np.full(len(a),np.inf);good=den>1e-8
    rr[good]=np.linalg.norm(a[good],axis=1)*np.linalg.norm(b[good],axis=1)*np.linalg.norm(a[good]+b[good],axis=1)/den[good]
    return rr
def stations(p):return np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
def densify(p,step=.25):
    out=[p[0]]
    for a,b in zip(p[:-1],p[1:]):
        n=max(1,int(np.ceil(np.linalg.norm(b-a)/step)))
        out.extend(a+(b-a)*t for t in np.linspace(0,1,n+1)[1:])
    return np.array(out)
wires=[o for o in bpy.data.objects if o.get('kind') and o.get('electrical_net')]
rib=next(o for o in wires if o.get('kind')=='ribbon')
rv=world(rib,[v.co for v in rib.data.vertices]).reshape(-1,2,3)
rc=rv.mean(1);rh=(rv[:,1]-rv[:,0])/2
# Connected components of the actual ribbon sheet (the three creases split it).
adj={i:set() for i in range(len(rv))}
for f in rib.data.polygons:
    ids={i//2 for i in f.vertices}
    for i in ids:adj[i].update(ids-{i})
comps=[];seen=set()
for i in adj:
    if i in seen:continue
    stack=[i];part=[]
    while stack:
        j=stack.pop()
        if j in seen:continue
        seen.add(j);part.append(j);stack.extend(adj[j]-seen)
    comps.append(sorted(part))
paths={o.name:world(o,[p.co for p in o.data.splines[0].points]) for o in wires if o.type=='CURVE'}
paths[rib.name]=rc
(OUT/'actual_wire_paths.json').write_text(json.dumps({o.name:{'points_mm':paths[o.name].tolist(),'lead':o.get('lead'),'radius_mm':.075 if o==rib else o.data.bevel_depth*1000} for o in wires},indent=2))
contacts=[]
for o in wires:
    p=paths[o.name]
    for end,xyz in [('a',p[0]),('b',p[-1])]:
        cn=o.get('contact_'+end)
        if not cn:continue
        anchor=bpy.data.objects['anchor_'+cn];origin=np.array(anchor.matrix_world.translation)*1000
        axis=unit(np.array(anchor['contact_axis'],float));delta=xyz-origin
        axial=float(delta@axis);lateral=float(np.linalg.norm(np.cross(delta,axis)))
        rec={'wire':o.name,'end':end,'contact':cn,'lateral_mm':lateral,'axial_mm':axial,'pass':lateral<=.3 and -.5<=axial<=anchor['contact_housing_mm']}
        # Compare JR/DuPont targets against actual metal pin geometry as well as named anchors.
        pin=bpy.data.objects.get(anchor.get('pin',''))
        if pin and pin.name.startswith(('HAT_PWM_','Tail_LED_pin_','Motor_bullet_')):
            pc=np.array(pin.matrix_world.translation)*1000
            rec['physical_pin_axis_lateral_mm']=float(np.linalg.norm(np.cross(xyz-pc,axis)))
        contacts.append(rec)
report={'method':'Actual spline/mesh geometry; named anchors identify intended contact axes. BVH surfaces independently rebuilt. No v2 check results consumed.',
        'contacts':contacts,'contact_summary':{'count':len(contacts),'pass':sum(r['pass'] for r in contacts),'max_lateral_mm':max(r['lateral_mm'] for r in contacts)},'bends':[]}
for o in wires:
    if o==rib:continue
    rr=radius(paths[o.name]);k=int(np.argmin(rr));r=float(rr[k]);od=2*o.data.bevel_depth*1000
    report['bends'].append({'wire':o.name,'OD_mm':od,'min_radius_mm':r,'required_mm':1.5*od,'pass':r>=1.5*od,'at_mm':paths[o.name][k+1].tolist(),'max_stored_sample_difference_mm':float(np.max(np.abs(paths[o.name]-np.array(o['samples']))))})
# Recompute geometry-derived ribbon statistics; crease halfwidth is deliberately
# oblique, so exclude crease sections when measuring the regular width frame.
legs=[]
for k,indices in enumerate(comps):
    p=rc[indices];h=rh[indices];start=1 if k else 0;end=-1 if k<len(comps)-1 else len(p)
    pp=p[start:end];ww=unit(h[start:end]);r=radius(pp)
    tangent=unit(np.gradient(pp,axis=0));angles=[];edge=[]
    for j in range(len(tangent)-1):
        t0,t1=tangent[j],tangent[j+1];v=np.cross(t0,t1);s=np.linalg.norm(v);c=np.clip(t0@t1,-1,1)
        w=ww[j]
        if s>1e-10:
            axis=v/s;w=w*c+np.cross(axis,w)*s+axis*(axis@w)*(1-c)
        angles.append(math.degrees(math.atan2(t1@np.cross(w,ww[j+1]),w@ww[j+1])))
    for j in range(1,len(pp)-1):
        a=unit(pp[j]-pp[j-1]);b=unit(pp[j+1]-pp[j]);edge.append(abs(math.degrees(math.asin(np.clip((b-a)@ww[j]/max(np.linalg.norm(b-a),1e-12),-1,1)))))
    legs.append({'mesh_sections':len(p),'length_mm':float(stations(p)[-1]),'min_flatwise_radius_mm':float(r.min()),'net_parallel_transport_twist_deg':sum(angles),'max_step_twist_deg':max(map(abs,angles)),'regular_width_minmax_mm':[float(np.linalg.norm(h[start:end],axis=1).min()*2),float(np.linalg.norm(h[start:end],axis=1).max()*2)]})
folds=[]
for a,b in zip(comps[:-1],comps[1:]):
    incoming=unit(rc[a[-1]]-rc[a[-2]]);outgoing=unit(rc[b[1]]-rc[b[0]])
    folds.append(float(np.degrees(np.arccos(np.clip(incoming@outgoing,-1,1)))))
report['ribbon_geometry']={'components':len(comps),'fold_route_turn_deg':folds,'legs':legs,'mesh_centerline_length_mm':sum(x['length_mm'] for x in legs),'min_flatwise_radius_mm':min(x['min_flatwise_radius_mm'] for x in legs),'max_net_twist_deg':max(abs(x['net_parallel_transport_twist_deg']) for x in legs),'note':'Fold angle is route heading change, not material dihedral; no physical crease radius is modeled.'}
raw=np.array(rib['samples'],float);cuts=np.r_[0,np.cumsum(rib['leg_sizes'])];rawlegs=[raw[a:b] for a,b in zip(cuts[:-1],cuts[1:])]
rawturns=[]
for a,b in zip(rawlegs[:-1],rawlegs[1:]):rawturns.append(float(np.degrees(np.arccos(np.clip(unit(a[-1]-a[-2])@unit(b[1]-b[0]),-1,1)))))
report['ribbon_design_path']={'note':'Recomputed from defining path samples, not the stored claimed length/fold/twist fields; trimmed curved parts of this path are absent from final sheet mesh.', 'length_mm':sum(float(stations(p)[-1]) for p in rawlegs),'fold_route_turn_deg':rawturns,'max_mesh_section_distance_to_design_sample_mm':max(float(np.linalg.norm(raw-p,axis=1).min()) for p in rc)}

# Construct independent surface acceleration structures, in mm for numerical stability.
trees={}
for o in bpy.data.objects:
    if o.type not in ('MESH','CURVE') or o.get('stage_group') in ('collision','studio') or o.name.startswith(('COLLISION_','Studio_','Dashed_assembly_')):continue
    ev=o.evaluated_get(dg);me=ev.to_mesh()
    if not me.polygons:ev.to_mesh_clear();continue
    v=world(o,[v.co for v in me.vertices]);faces=[tuple(f.vertices) for f in me.polygons]
    trees[o.name]=(BVHTree.FromPolygons([Vector(x) for x in v],faces),v.min(0),v.max(0))
    ev.to_mesh_clear()
def is_inside(tree,p):
    votes=[]
    for direction in ((.973,.151,.173),(-.371,.891,.263),(.213,-.319,.923)):
        d=Vector(direction).normalized();q=Vector(p);n=0
        for _ in range(100):
            hit=tree.ray_cast(q,d,1000)
            if hit[0] is None:break
            q=hit[0]+d*.001;n+=1
        votes.append(bool(n%2))
    return sum(votes)>=2
def probe(points,names,need,inside=False):
    result=[]
    for name in names:
        tree,lo,hi=trees[name]
        ix=np.flatnonzero(np.all((points>=lo-need)&(points<=hi+need),axis=1))
        nbad=ninside=0;best=math.inf;at=None
        for j in ix:
            q=points[j];hit=tree.find_nearest(Vector(q))
            if hit[0] is None:continue
            dist=hit[3];ins=is_inside(tree,q) if inside and np.all(q>=lo) and np.all(q<=hi) else False
            if dist<need-1e-5 or ins:
                nbad+=1;ninside+=int(ins)
                if dist<best:best=dist;at=q.tolist()
        if nbad:result.append({'object':name,'samples_below_margin':nbad,'inside':ninside,'minimum_surface_distance_mm':best,'required_mm':need,'at_mm':at})
    return result
# Nine points at every actual mesh section, including the slanted crease sections.
native=np.array([q+h*f for q,h in zip(rc,rh) for f in np.linspace(-1,1,9)])
cum=stations(rc);native_s=np.repeat(cum,9);mask=(native_s>=6)&(native_s<=cum[-1]-6)
# Densify every sheet quad in both directions, retaining folds as real surfaces.
dense=[];dense_s=[]
for indices in comps:
    for i,j in zip(indices[:-1],indices[1:]):
        n=max(1,int(np.ceil(max(np.linalg.norm(rv[j,0]-rv[i,0]),np.linalg.norm(rv[j,1]-rv[i,1]))/.5)))
        for t in np.linspace(0,1,n+1):
            q=rc[i]*(1-t)+rc[j]*t;h=rh[i]*(1-t)+rh[j]*t
            for f in np.linspace(-1,1,max(33,1+int(np.ceil(2*np.linalg.norm(h)/.5)))):
                dense.append(q+h*f);dense_s.append(cum[i]*(1-t)+cum[j]*t)
dense=np.array(dense);dense_s=np.array(dense_s);dm=(dense_s>=6)&(dense_s<=cum[-1]-6)
names=[n for n in trees if n not in paths]
# Only ribbon's own terminal bodies are excluded, and only within the same 6 mm
# terminal trim as the published claim. Other hardware remains in the probe.
report['ribbon_native_clearance']={'total_samples':len(native),'tested_after_terminal_trim':int(mask.sum()),'violations':probe(native[mask],names,.575,True)}
report['ribbon_dense_clearance']={'total_samples':len(dense),'tested_after_terminal_trim':int(dm.sum()),'violations':probe(dense[dm],names,.575,True)}
print('RIBBON',json.dumps(report['ribbon_geometry']),flush=True)
print('RIBBON_CLEAR',json.dumps(report['ribbon_native_clearance']),flush=True)
print('RIBBON_DENSE_CLEAR',json.dumps(report['ribbon_dense_clearance']),flush=True)
(OUT/'electronics_geometry_audit.json').write_text(json.dumps(report,indent=2))

# Pairwise lead surface checks, including ribbon edges and inter-section samples.
cc=[];siblings=[]
for o in wires:
    pts=dense if o==rib else densify(paths[o.name]);need=.575 if o==rib else o.data.bevel_depth*1000+.5
    others=[x.name for x in wires if x!=o and x.get('lead')!=o.get('lead')]
    for v in probe(pts,others,need,False):cc.append({'wire':o.name,**v})
    same=[x.name for x in wires if x!=o and x.get('lead')==o.get('lead')]
    if same:
        # Touching is allowed inside a flat lead, penetration is not.
        for v in probe(pts,same,need-.5,False):siblings.append({'wire':o.name,**v})
report['cable_vs_cable']={'violations_directed':cc,'sibling_penetrations_directed':siblings,'margin_mm':.5,'dense_ribbon_samples':len(dense)}
print('CABLE_VS_CABLE',json.dumps(report['cable_vs_cable']),flush=True)
report['summary']={'contacts_on_axis':sum(x['pass'] for x in contacts),'contacts':len(contacts),'ordinary_wire_bend_pass':sum(x['pass'] for x in report['bends']),'ordinary_wire_count':len(report['bends']),'ribbon_native_violating_objects':len(report['ribbon_native_clearance']['violations']),'ribbon_dense_violating_objects':len(report['ribbon_dense_clearance']['violations']),'cable_vs_cable_violations_directed':len(cc)}
(OUT/'electronics_geometry_audit.json').write_text(json.dumps(report,indent=2))
print('SUMMARY',json.dumps(report['summary']),flush=True)
os._exit(0)
