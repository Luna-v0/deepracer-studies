import sys,os,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
# Exact Astra ray occupancy/erosion estimator, both .2 and .4 mm grids.
rows={};variants={};cache={}
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else ['astra','fable']
for design in args:
 for variant in ['astra','fable','roll4']:
  if design=='astra':
   paths={n:A/'stl'/(n+'.stl') for n,g in H.GEOM.items() if g['kind']!='mount'};paths.update({n:A/'stl'/('mounts_'+variant)/(n+'.stl') for n in H.MOUNTS[variant]})
  else:paths={p.stem:p for p in ((R/'recovered_fable'/variant/'stl') if design=='fable' else R/'merged'/variant/'stl').glob('*.stl')}
  keys=[]
  for name,p in paths.items():
   key=design+'/'+variant+'/'+name;keys.append(key);digest=hashlib.sha256(p.read_bytes()).hexdigest();dest=R/'mass_parts'/(digest+'.json')
   if dest.exists():row=json.loads(dest.read_text())
   else:
    t=time.time();tri=readstl(p);top=topology(tri);vol=abs(top['signed_volume_mm3']);samples=[M.fraction(tri,h) for h in [.2,.4]];ratios=[1-.8*s['infill_core_fraction'] for s in samples];row={'path':str(p.relative_to(ROOT)),'sha256':digest,'topology':top,'process_samples':samples,'fraction':ratios[0],'PETG_g':vol/1000*1.27*ratios[0],'solid_PETG_g':vol/1000*1.27,'grid_disagreement_g':vol/1000*1.27*abs(ratios[0]-ratios[1]),'printing':print_audit(tri)};save(dest,row);print('MASS',key,row['PETG_g'],'seconds',round(time.time()-t),flush=True)
   rows[key]=row
  pp=sum(rows[k]['PETG_g'] for k in keys);variants[design+'/'+variant]={'parts':len(keys),'closed':all(rows[k]['topology']['closed_edges'] and rows[k]['topology']['inconsistent_winding_edges']==0 for k in keys),'volume_mm3':sum(abs(rows[k]['topology']['signed_volume_mm3']) for k in keys),'printed_PETG_g':pp,'hardware_g':11.44,'total_g':pp+11.44,'solid_total_g':sum(rows[k]['solid_PETG_g'] for k in keys)+11.44,'uncertainty_print_g':max(.05*pp,sum(rows[k]['grid_disagreement_g'] for k in keys)),'grid_disagreement_g':sum(rows[k]['grid_disagreement_g'] for k in keys),'bed_pass':all(max(rows[k]['topology']['size_mm'])<=180 for k in keys),'axis_wall_min_mm':min(rows[k]['printing']['stock']['axis_face_min_ray_thickness_mm'] for k in keys),'support_flag_parts':[k.split('/')[-1] for k in keys if rows[k]['printing']['unresolved_support_faces']]}
  save(R/('mass_'+design+'.json'),{'settings':M.S,'hardware_g':11.44,'variants':{k:v for k,v in variants.items() if k.startswith(design)},'parts':{k:v for k,v in rows.items() if k.startswith(design)}});print('MASS_VARIANT',design,variant,variants[design+'/'+variant],flush=True)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
