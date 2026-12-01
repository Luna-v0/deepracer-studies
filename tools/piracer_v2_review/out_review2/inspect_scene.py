import bpy,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
bpy.ops.wm.open_mainfile(filepath=str(ROOT/'v2/out/piracer_merged.blend'))
bpy.context.view_layer.update()
def simple(v):
    if hasattr(v,'to_list'):return v.to_list()
    if hasattr(v,'to_dict'):return v.to_dict()
    return v
out={}
for o in bpy.data.objects:
    if o.get('kind') or o.get('anchor'):
        rec={'type':o.type,'parent':o.parent.name if o.parent else None,'world_mm':list(o.matrix_world.translation*1000),'properties':{k:simple(v) for k,v in o.items()}}
        if o.type=='CURVE':rec['splines']=[{'type':s.type,'points':len(s.points),'bezier':len(s.bezier_points)} for s in o.data.splines]
        if o.type=='MESH':rec['vertices']=len(o.data.vertices);rec['polygons']=len(o.data.polygons)
        out[o.name]=rec
(ROOT/'out_review2/analysis/scene_wiring_inventory.json').write_text(json.dumps(out,indent=2,default=lambda v:list(v)))
for n,r in out.items():
    if r['properties'].get('kind'):print(n,r['type'],r.get('splines'),r.get('vertices'),r['properties'].get('contact_a'),r['properties'].get('contact_b'),flush=True)
os._exit(0)
