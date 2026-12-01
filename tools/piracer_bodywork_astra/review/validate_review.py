"""Final consistency and source-integrity checks; writes only review/integrity.json."""
from pathlib import Path
import json,csv,hashlib,struct,ast,re
R=Path(__file__).resolve().parent;root=R.parent
baseline=json.loads((R/'input_sha256.json').read_text());changed=[];missing=[]
for rel,expected in baseline.items():
 p=root/rel
 if not p.is_file():missing.append(rel)
 elif hashlib.sha256(p.read_bytes()).hexdigest()!=expected:changed.append(rel)
empty=[];assembly=[]
for folder in [root/'review_fable',root/'review_fable/variant_fable',root/'review_fable/variant_roll4']:
 for p in (folder/'stl').glob('*.stl'):
  raw=p.read_bytes();count=struct.unpack_from('<I',raw,80)[0]
  if count==0:empty.append(str(p.relative_to(root)))
 p=folder/'bodywork_on_car_mm.stl';raw=p.read_bytes();assembly.append({'path':str(p.relative_to(root)),'triangles':struct.unpack_from('<I',raw,80)[0],'bytes':len(raw)})
comparison=json.loads((R/'comparison.json').read_text())['records'];paired={};counts=[]
for row in comparison:
 design=row['design'];variant=row['car_variant'];label=design+'_'+variant;s=json.loads((R/'supplement'/(label+'.json')).read_text());raw=json.loads((R/'checks'/(label+'.json')).read_text());audit=R/'trajectories'/(label+'_audited.csv');targets=[];totals={m:{'n':0,'fail':0} for m in ['as_modelled','dressed_filtered']}
 with audit.open() as f:
  for a in csv.DictReader(f):
   mode=a['mode'];totals[mode]['n']+=1;totals[mode]['fail']+=not int(a['pass'])
   if mode=='as_modelled':targets.append([a[k] for k in ['direction','impactor','u_mm','v_mm']])
 for m in totals:
  assert totals[m]['n']==s['sets'][m]['tested'];assert totals[m]['fail']==s['sets'][m]['failed']
 assert s['original_raw_failures_reproduced'];assert totals['as_modelled']['fail']==raw['finite']['as_modelled']['failed']
 digest=hashlib.sha256(json.dumps(targets).encode()).hexdigest();paired.setdefault(variant,{})[design]=digest;counts.append({'case':label,'paths_per_mode':len(targets),'totals':totals,'target_sha256':digest})
assert all(x['astra']==x['fable'] for x in paired.values())
assert [x['failed_modelled'] for x in comparison if x['design']=='astra']==[760,517,774]
assert not changed and not missing
assert len(empty)==18 and all(a['triangles']==0 for a in assembly)
# Parse all authored Python without compiling .pyc or modifying source files.
syntax=[]
for p in R.glob('*.py'):ast.parse(p.read_text());syntax.append(p.name)
links=[]
for p in [R/'README.md',R/'REPORT.md',R/'PROTOCOL.md',R/'MERGE_SPEC.md']:
 for rel in re.findall(r'\]\(([^)]+)\)',p.read_text()):
  if not rel.startswith(('http:','https:','#')) and not (p.parent/rel).exists():links.append((p.name,rel))
# integrity.json itself is written immediately below.
links=[x for x in links if x[1]!='integrity.json'];assert not links,links
mass=json.loads((R/'mass_common.json').read_text());assert all(m['closed'] for k,m in mass['variants'].items() if k.startswith('astra/'));assert all(m['total_g']>120 for m in mass['variants'].values())
result={'status':'PASS','source_files_hashed':len(baseline),'source_changed':changed,'source_missing':missing,'empty_Fable_part_STLs':empty,'Fable_assembly_STLs':assembly,'paired_trajectory_targets_identical':True,'trajectory_counts':counts,'python_syntax_pass':syntax,'report_links_missing':links,'mass_and_original_Astra_reproduction':'PASS','scope':'Integrity applies to captured source package files; no source model was modified. No network, sudo, commits or pushes were used. All authored files are under review/.','limits':'Validation checks report consistency, hashes and geometry protocol bookkeeping. It does not certify physical crash protection, cable rerouting, nose topology repair or merged geometry.'}
(R/'integrity.json').write_text(json.dumps(result,indent=2));print('VALIDATION PASS;',len(baseline),'source files unchanged;',len(counts),'paired cases;',len(empty),'empty Fable part STLs confirmed; all report links and Python syntax pass.')
