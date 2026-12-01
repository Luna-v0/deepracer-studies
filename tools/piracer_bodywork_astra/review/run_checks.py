import sys,os,time,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *

def sweep(tree,sv,boxes,dress,C,out):
 sets={'as_modelled':boxes,'dressed_filtered':[e for e in dress if e['category']]};allboxes=sum(sets.values(),[]);los=np.array([e['lo'] for e in allboxes]);his=np.array([e['hi'] for e in allboxes]);centers=np.array([(np.array(e['lo'])+e['hi'])/2 for e in boxes]);rows={k:[] for k in sets};dirs={'front':[1,0,0],'rear':[-1,0,0],'left':[0,1,0],'right':[0,-1,0],'roof':[0,0,1],'front_left_45':[1,1,0],'front_right_45':[1,-1,0],'roof_left_45':[0,1,1],'roof_right_45':[0,-1,1]}
 out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('w',newline='') as ff:
  writer=csv.writer(ff);writer.writerow(['direction','impactor','u_mm','v_mm','contact','travel_mm','mode','gap_mm','required_mm','object','category','pass','start_x','start_y','start_z'])
  for label,nn in dirs.items():
   n=np.array(nn,dtype=float);n/=np.linalg.norm(n);d=-n;seed=np.array([0,0,1.]) if abs(n[2])<.9 else np.array([0,1.,0]);e1=np.cross(n,seed);e1/=np.linalg.norm(e1);e2=np.cross(n,e1);corner=np.vstack([H.box_corners(e['lo'],e['hi']) for e in boxes]);uv=np.stack([corner@e1,corner@e2],1)
   targets={tuple(np.round(p,3)) for p in np.stack([centers@e1,centers@e2],1)};targets.add((float(C@e1),float(C@e2)))
   for u in np.arange(uv[:,0].min(),uv[:,0].max()+.01,18):
    for v in np.arange(uv[:,1].min(),uv[:,1].max()+.01,18):targets.add((float(u),float(v)))
   for typ,r,eline in [('sphere_40',20,None),('edge_15_axis_u',7.5,e1),('edge_15_axis_v',7.5,e2)]:
    line=np.zeros((1,3)) if eline is None else np.linspace(-30,30,21)[:,None]*eline;error=0 if eline is None else 1.5;req=10 if n[2]>0 else 5
    rr={k:{'direction':label,'impactor':typ,'required_mm':req,'trajectories':len(targets),'counts':{'pass':0,'fail':0,'no_shell_contact':0},'min_by_category_mm':{},'worst':None} for k in sets}
    for u,v in sorted(targets):
     a=u*e1+v*e2+n*((sv@n).max()+r+30);T,contact,hit=H.cast_shape(tree,a,d,r,line);T+=3;clear=np.full(len(allboxes),np.inf);when=np.zeros(len(allboxes))
     for off in line:
      dist,at=H.segment_boxes(a+off,d,T,los,his);better=dist-r-error<clear;clear[better]=dist[better]-r-error;when[better]=at[better]
     start=0
     for mode,bb in sets.items():
      cc=clear[start:start+len(bb)];m=int(cc.argmin());gap=float(cc[m]);row=rr[mode];row['counts']['pass' if gap>=req else 'fail']+=1;row['counts']['no_shell_contact']+=int(not hit)
      for e,gapcat in zip(bb,cc):row['min_by_category_mm'][e['category']]=min(row['min_by_category_mm'].get(e['category'],1e10),float(gapcat))
      rec={'min_gap_mm':gap,'object':bb[m]['name'],'category':bb[m]['category'],'start_mm':a.tolist(),'direction_inward':d.tolist(),'first_shell_contact_centre_mm':contact.tolist(),'closest_path_centre_mm':(a+d*when[start+m]).tolist(),'contact_found':hit,'radius_mm':r,'capsule_axis':None if eline is None else eline.tolist(),'capsule_length_mm':0 if eline is None else 60}
      if row['worst'] is None or gap<row['worst']['min_gap_mm']:row['worst']=rec
      writer.writerow([label,typ,u,v,int(hit),T,mode,gap,req,bb[m]['name'],bb[m]['category'],int(gap>=req),*a]);start+=len(bb)
    for mode,row in rr.items():row['pass']=row['counts']['fail']==0;rows[mode].append(row)
    print('SWEEP',label,typ,{k:r['counts']['fail'] for k,r in rr.items()},flush=True)
 return {k:{'rows':rs,'failed':sum(x['counts']['fail'] for x in rs),'tested':sum(x['trajectories'] for x in rs),'pass':all(x['pass'] for x in rs),'worst':min(rs,key=lambda x:x['worst']['min_gap_mm'])} for k,rs in rows.items()}

def main():
 args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else ['astra','fable']
 for design in args:
  for variant in ['astra','fable','roll4']:
   dest=R/'checks'/f'{design}_{variant}.json'
   if dest.exists():continue
   print('BEGIN',design,variant,flush=True);t=time.time();g=geometry(design,variant);sv,sf=H.join(g.values());tree=H.bvh(sv,sf);entries,data=evidence(variant);boxes=[e for e in entries if e['category']];dress,audit=dressed(variant,entries,data);C,rot,D=H.camera_pose(variant)
   result={'design':design,'variant':variant,'algorithm':H.Q,'deflection_mm':3,'dressed_note':'Fable-style point deletion sensitivity only. Same retained keep-outs for both designs. No reroute, continuity, bend radius, endpoint retention or feasibility established.','dressed_filter_audit':audit,'bounds_mm':[sv.min(0).tolist(),sv.max(0).tolist()]}
   result['clearances']=H.clearances(tree,entries,data);print('CLEAR',result['clearances']['groups'],flush=True)
   result['fov']=H.fov_check(sv,sf,C,rot);print('FOV',result['fov'],flush=True)
   result['walls']={mode:H.walls(sv,bb) for mode,bb in [('as_modelled',boxes),('dressed_filtered',[e for e in dress if e['category']])]}
   result['motion']=H.motion(tree,entries,data,D);print('MOTION',result['motion']['min_clearance_mm'],flush=True)
   save(dest.with_suffix('.partial.json'),result)
   result['finite']=sweep(tree,sv,boxes,dress,C,R/'trajectories'/f'{design}_{variant}.csv');result['elapsed_seconds']=time.time()-t;save(dest,result);print('DONE',design,variant,round(time.time()-t),flush=True)
main();sys.stdout.flush();sys.stderr.flush();os._exit(0)
