"""Re-evaluate saved contact paths with exact soft-object membership; no recasting or trajectory changes."""
import sys,os,csv,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *

def frustum_triangles(tri,hh,vv):
 normals=np.array([[-1.,0,0],[-math.tan(math.radians(hh)),1,0],[-math.tan(math.radians(hh)),-1,0],[-math.tan(math.radians(vv)),0,1],[-math.tan(math.radians(vv)),0,-1]])
 # Inside is dot <= 0. Reject triangles wholly outside any half-space first.
 val=tri@normals.T;candidates=np.flatnonzero(~np.any(np.all(val>1e-9,axis=1),axis=1));hits=[]
 for ii in candidates:
  poly=list(tri[ii])
  for n in normals:
   out=[]
   for a,b in zip(poly,poly[1:]+poly[:1]):
    da=float(a@n);db=float(b@n);ina=da<=1e-9;inb=db<=1e-9
    if ina:out.append(a)
    if ina!=inb:out.append(a+(b-a)*(da/(da-db)))
   poly=out
   if not poly:break
  if poly:hits.append(int(ii))
 return hits

def exact_fov(sv,sf,C,rot):
 tri=((sv-C)@rot)[sf];lo=-30.;hi=30.
 for _ in range(25):
  mid=(lo+hi)/2
  if frustum_triangles(tri,65+mid,45+mid):hi=mid
  else:lo=mid
 return {'method':'Analytic triangle clipping against rectangular perspective frustum; bisection of common added half-angle to first contact. Tolerance 1e-9 mm.','uniform_extra_halfangle_deg':(lo+hi)/2,'nominal_120x80_hit_triangles':len(frustum_triangles(tri,60,40)),'margin_130x90_hit_triangles':len(frustum_triangles(tri,65,45))}

for design in ['astra','fable']:
 for variant in ['astra','fable','roll4']:
  path=R/'checks'/f'{design}_{variant}.json'
  if not path.exists():continue
  dest=R/'supplement'/f'{design}_{variant}.json'
  if dest.exists():continue
  d=json.loads(path.read_text());g=geometry(design,variant);sv,sf=H.join(g.values());C,rot,D=H.camera_pose(variant);entries,data=evidence(variant);raw=[e for e in entries if e['category']];dress,audit=dressed(variant,entries,data);dressed_boxes=[e for e in dress if e['category']];allboxes=raw+dressed_boxes;los=np.array([e['lo'] for e in allboxes]);his=np.array([e['hi'] for e in allboxes]);sets={'as_modelled':(0,raw),'dressed_filtered':(len(raw),dressed_boxes)};rows={mode:{} for mode in sets};fragcats={'Pi','Pi_connectors','HAT','cooler','camera','ribbon'}
  outpath=R/'trajectories'/f'{design}_{variant}_audited.csv'
  with (R/'trajectories'/f'{design}_{variant}.csv').open() as inf,outpath.open('w',newline='') as outf:
   ww=csv.writer(outf);ww.writerow(['direction','impactor','u_mm','v_mm','mode','gap_mm','object','category','pass','fragile_only_gap_mm','fragile_only_object','fragile_only_pass'])
   for rec in csv.DictReader(inf):
    if rec['mode']!='as_modelled':continue
    n=np.array({'front':[1,0,0],'rear':[-1,0,0],'left':[0,1,0],'right':[0,-1,0],'roof':[0,0,1],'front_left_45':[1,1,0],'front_right_45':[1,-1,0],'roof_left_45':[0,1,1],'roof_right_45':[0,-1,1]}[rec['direction']],float);n/=np.linalg.norm(n);di=-n;seed=np.array([0,0,1.]) if abs(n[2])<.9 else np.array([0,1.,0]);e1=np.cross(n,seed);e1/=np.linalg.norm(e1);e2=np.cross(n,e1);typ=rec['impactor'];line=np.zeros((1,3)) if typ=='sphere_40' else np.linspace(-30,30,21)[:,None]*(e1 if typ.endswith('_u') else e2);r=20 if typ=='sphere_40' else 7.5;err=0 if typ=='sphere_40' else 1.5;a=np.array([float(rec['start_'+s]) for s in ['x','y','z']]);T=float(rec['travel_mm']);req=float(rec['required_mm']);gap=np.full(len(allboxes),np.inf)
    for off in line:
     dist,_=H.segment_boxes(a+off,di,T,los,his);gap=np.minimum(gap,dist-r-err)
    for mode,(start,bb) in sets.items():
     cc=gap[start:start+len(bb)];ix=int(cc.argmin());frag=np.array([i for i,e in enumerate(bb) if e['category'] in fragcats]);fi=int(frag[cc[frag].argmin()]);key=rec['direction']+'/'+typ
     row=rows[mode].setdefault(key,{'direction':rec['direction'],'impactor':typ,'tested':0,'failed':0,'fragile_failed':0,'camera_failed':0,'category_fail_counts':{},'min_gap_mm':1e10,'worst_object':None})
     row['tested']+=1;row['failed']+=int(cc[ix]<req);row['fragile_failed']+=int(cc[fi]<req)
     for cat in sorted({e['category'] for e in bb}):
      cmin=min(cc[i] for i,e in enumerate(bb) if e['category']==cat);row['category_fail_counts'][cat]=row['category_fail_counts'].get(cat,0)+int(cmin<req)
     row['camera_failed']=row['category_fail_counts'].get('camera',0)
     if cc[ix]<row['min_gap_mm']:row['min_gap_mm']=float(cc[ix]);row['worst_object']=bb[ix]['name']
     ww.writerow([rec['direction'],typ,rec['u_mm'],rec['v_mm'],mode,float(cc[ix]),bb[ix]['name'],bb[ix]['category'],int(cc[ix]>=req),float(cc[fi]),bb[fi]['name'],int(cc[fi]>=req)])
  res={'design':design,'variant':variant,'dressed_filter_audit':audit,'exact_fov':exact_fov(sv,sf,C,rot),'sets':{}}
  for mode,rr in rows.items():
   vals=list(rr.values());res['sets'][mode]={'tested':sum(r['tested'] for r in vals),'failed':sum(r['failed'] for r in vals),'fragile_failed':sum(r['fragile_failed'] for r in vals),'camera_failed':sum(r['camera_failed'] for r in vals),'rows':vals}
  res['original_raw_failures_reproduced']=res['sets']['as_modelled']['failed']==d['finite']['as_modelled']['failed'];save(dest,res);print('SUPPLEMENT',design,variant,res['exact_fov'],[(k,v['failed'],v['fragile_failed'],v['camera_failed']) for k,v in res['sets'].items()],flush=True)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
