"""Render report tables from final JSON. Geometry/counts CAD; mass/time estimates."""
import json,csv,re,hashlib
from pathlib import Path
O=Path(__file__).resolve().parent
C=json.load(open(O/'checks.json'));V=C['variants'];P=json.load(open(O/'parts.json'));M=json.load(open(O/'mass_print_estimate.json'));B=json.load(open(O/'bom.json'));A=json.load(open(O/'printing_audit.json'))
assert set(V)=={'astra','fable','roll4'} and 'overall_status' in C,'Run final checks first'
variants=['astra','fable','roll4']; yn=lambda b:'PASS' if b is True else ('FAIL' if b is False else 'UNKNOWN')
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(str(c) for c in r)+' |' for r in rows])
def totals(r):
 rows=r['finite_impactor_sweep']['rows'];return sum(s['counts']['fail'] for s in rows),sum(s['trajectories'] for s in rows)
summary=table(['CAD screen / result','astra','fable','roll4'],[
 ['Static protected-object noninterference']+[yn(V[v]['min_clearances']['pass']) for v in variants],
 ['Broad-wall sweep']+[yn(V[v]['flat_wall_sweep']['pass']) for v in variants],
 ['Finite-impactor failed / tested paths (CAD)']+[f'{totals(V[v])[0]} / {totals(V[v])[1]} — FAIL' for v in variants],
 ['FOV minimum extra angular margin (CAD degrees)']+[f"{V[v]['camera_FOV']['min_angular_margin_deg']:.2f}" for v in variants],
 ['Wheel/suspension conservative minimum (CAD mm; guessed motion)']+[f"{V[v]['steering_suspension']['min_clearance_mm']:.2f}" for v in variants],
 ['Bodywork lowest point (CAD mm)']+[f"{V[v]['ground_clearance']['bodywork_lowest_mm']:.2f}" for v in variants],
 ['Bed fit / closed print meshes']+[yn(V[v]['bed_fit']['pass']) for v in variants],
 ['Sampled shell lift (CAD; timing UNKNOWN)']+[yn(C['removal_audit']['variants'][v]['sampled_lift_pass']) for v in variants],
 ['SD-card extraction']+['UNKNOWN']*len(variants),
 ['Mass target']+['FAIL']*len(variants)])
groups=['Pi','Pi_connectors','HAT','cooler','camera','ribbon','battery','ESC','servo','wiring']
clear=table(['Protected group — minimum shell gap (CAD mm)','astra','fable','roll4'],[[g]+[f"{V[v]['min_clearances']['groups'][g]['min_clearance_lower_bound_mm']:.2f}" for v in variants] for g in groups])
mass=table(['Variant','PETG, perimeters/20% core, total g (estimate)','PLA, same process, total g (estimate)','PETG, 100% solid, total g (estimate)','Solid printed centroid x/y/z mm (CAD)'],[[v,f"{M['variants'][v]['total_PETG_20pct_g']:.2f} ± {M['variants'][v]['print_material_uncertainty_g']:.2f}",f"{M['variants'][v]['total_PLA_20pct_g']:.2f}",f"{M['variants'][v]['total_PETG_100pct_g']:.2f}",' / '.join(f'{x:.2f}' for x in M['variants'][v]['solid_printed_centroid_mm_CAD'])] for v in variants])
minwall=min(r['axis_face_min_ray_thickness_mm'] for r in A['stock_ray_checks']);openarea=A['roof_open_area_total_mm2'];gross=sum(r['gross_area_mm2'] for r in A['roof_vent_area']);minFOV=min(r['min_angular_margin_deg'] for r in C['disputed_range_screen']['FOV_lens_height_endpoints'])
extra=f"""All static clearances above are conservative CAD lower bounds to the **bodywork**, not distances to a contacting impactor. Individual objects and worst-object names are retained in the CSV/JSON. The source dimensions remain nominal CAD/photo_fit.

The smallest sampled flat-stock normal-ray thickness is **{minwall:.2f} mm (CAD)** against the **1.6 mm minimum (estimate requirement)**; loaded stock is **2.4 mm nominal (CAD)**, with chamfered edges. This does not establish loaded-joint strength. Roof projected free area is **{openarea:.0f} mm² / {100*openarea/gross:.2f}% (CAD)**. Cooler gap is in the table; airflow/temperature is unmeasured. All default and alternate clamp overhang screens pass, excluding numerical sliver facets below **0.0001 mm² (estimate algorithm threshold)**; slicing still needs inspection.

The lens-height endpoint screen's smallest extra angular margin is **{minFOV:.2f} degrees (CAD)** beyond the assumed frustum and its margin. Source-pose tyre sweeps use **27 mm width (photo_fit upper bound)**. The lift screen tests **81 poses (CAD count)** over **0–160 mm translation at 2 mm intervals (estimate sampling)**, with no surface intersections; intervals, hands and added fastener heads are not certified.

All mass totals include **{M['variants']['astra']['hardware_g_guess']:.2f} g nylon hardware (guess)**. Printed-material uncertainty is **±5% (estimate)** or the larger grid discrepancy; hardware uncertainty is additional. The largest voxel-grid disagreement is **{max(M['variants'][v]['grid_disagreement_g'] for v in variants):.2f} g (estimate)**. These estimates exclude brim/support/purge. The **120 g target (estimate)** fails in every variant. Centroids describe printed bodywork only; the total car CG and handling have not been measured.
"""
bom=table(['Item','Installed count (CAD)'],[['Perforated/solid panels',B['panels']],['Corner cleats',B['cleats']],['Lap splices',B['splices']],['Upper/lower clamp pieces',f"{B['upper_clamps']} + {B['lower_clamps']}"],['Printed parts total',sum(B[n] for n in ['panels','cleats','splices','upper_clamps','lower_clamps'])],['M3 × 10 mm nylon socket screws (CAD nominal)',B['M3x10_nylon_socket_screws']],['M3 × 12 mm nylon thumb screws (CAD nominal)',B['M3x12_nylon_thumb_screws']],['M3 × 16 mm nylon socket screws (CAD nominal)',B['M3x16_nylon_socket_screws']],['M3 nylon hex nuts',B['M3_nylon_hex_nuts']]])
readme=(O/'README.md').read_text()
for name,value in [('SUMMARY',summary+'\n\n'+clear+'\n\n'+mass+'\n\n'+extra),('BOM',bom)]:readme=re.sub(r'<!-- AUTO_'+name+r'_START -->.*?<!-- AUTO_'+name+r'_END -->','<!-- AUTO_'+name+'_START -->\n'+value+'\n<!-- AUTO_'+name+'_END -->',readme,flags=re.S)
(O/'README.md').write_text(readme)
# Each actual source object, not only the category minima.
with open(O/'CLEARANCES.csv','w',newline='') as f:
 writer=csv.writer(f);writer.writerow(['variant','source_object','category','provenance','lower_bound_mm','sampled_gap_mm','coverage_error_mm','surface_intersection','noninterference_pass'])
 for v in variants:
  for r in V[v]['min_clearances']['objects']:writer.writerow([v,r['object'],r['category'],'CAD',r['guaranteed_lower_bound_mm'],r['sampled_surface_gap_mm'],r['sampling_error_mm'],r['surface_intersection'],r['pass_noninterference']])
check=['# Final geometric check tables','All clearance/angle/count/size results in this file are **CAD**. Input pose dimensions are inherited **photo_fit/CAD**; motion is **guess**; deflection, FOV and probe choices are **estimate**. PASS means this stated screen passed. Overall full-brief result: **FAIL**.',summary,clear,'## Flat walls','Minimum clearance across every protected-object keep-out and the tested/bounded orientations, after deflection and angular bound; CAD mm.',table(['Variant','Front','Left','Rear','Right','Roof'],[[v]+[f"{r['worst']['gap_mm']:.2f}" for r in V[v]['flat_wall_sweep']['rows']] for v in variants]),'## Finite objects','Continuous approach along discrete paths; min over entire path through first shell contact plus deflection. Keep-outs are source object AABBs, so a negative result is conservative keep-out entry, not predicted damage. Capsule sampling bound already subtracted. Counts/clearances CAD; threshold assumptions estimate.']
for v in variants:
 check+=['### '+v,table(['Direction','Impactor','Required mm (estimate)','Minimum mm (CAD)','Failed / tested (CAD)','No shell contact (CAD)','Result'],[[r['direction'],r['impactor'],r['required_mm'],f"{r['worst']['min_gap_mm']:.2f}",f"{r['counts']['fail']} / {r['trajectories']}",r['counts']['no_shell_contact'],yn(r['pass'])] for r in V[v]['finite_impactor_sweep']['rows']])]
check+=['## Ports','Shell removed. A probe is the source port/battery AABB expanded by **2 mm (estimate)** and extended **120 mm (estimate)** along its approach. It tests new clamps only. After extra jaw removal, PASS still does not establish original-car/hand/plug-body access or removal time. Stations are clamp identifiers, not dimensions.']
for v in variants:
 check+=['### '+v,table(['Interface','Clamps retained','Extra jaw station(s) removed','Extra jaw screws (CAD count)','Added-bodywork corridor after removal'],[[r['name'],yn(r['pass']),', '.join(r.get('full_service_remove_clamp_stations',[])) or '—',r.get('full_service_extra_jaw_screws_count','—'),yn(r.get('full_service_added_bodywork_probe_pass'))] for r in V[v]['port_access']['rows']])]
check+=['## Printing / mass',mass,extra,'The source/body audit has no intersecting source/body triangle pairs (CAD). Its scope includes original brackets, plate, motor and fasteners; new purchased fastener heads/tips and preload are excluded. The removal audit separately includes the retained printed clamps. See README for inherited model failures, unverified independent disputed combinations, timing, SD, thermal and structural limits.']
(O/'CHECKS.md').write_text('\n\n'.join(check)+'\n')
orient={'xz':'Broad xz panel face down; splice bosses up','xy':'Broad xy face down; splice bosses up','yz':'Broad yz face down; clamp x axis vertical','custom_cleat':'Local seam axis vertical; L-profile on bed'}
rows=[]
for p in P:
 r=M['parts'][p['name']];tm=[x*r['material_fraction_estimate']*60 for x in p['time_h_estimate']]
 rows.append([p['name'],' × '.join(f'{x:.2f}' for x in p['size_print_mm']),({'panel':f"Broad {p['orientation']} face down",'splice':'Broad face down; nut bosses up','mount':'yz silhouette down; vehicle x axis vertical','cleat':'Local seam axis vertical; L-profile on bed'}[p['kind']]),f"{p['mass_petg_solid_g']:.2f}",f"{r['PETG_g']:.2f}",f'{tm[0]:.1f}–{tm[1]:.1f}',yn(p['bed_pass'])])
pr=['# Print manifest','All sizes and counts are **CAD**. Grams and times are **estimate**. Every STL is already oriented with its lowest point on the bed; preserve the orientation. Print one default set or replace its clamp pieces with one alternate set, not all sets.','Process estimate: **0.4 mm line/nozzle, 0.2 mm layers, four perimeters, four top and bottom layers, 20% core infill (estimate)**. Material density **1.27 g/cm³ PETG / 1.24 g/cm³ PLA (estimate)**. Time assumes **4–8 mm³/s extrusion and a 1.5× travel/start overhead (estimate)**; it is not slicer time. All parts fit **180 × 180 × 180 mm (estimate bed requirement)**. Review thin ribs, teardrop apex bridges, nut mouths and first-layer chamfers in the actual slicer.',table(['Default astra STL','Print X × Y × Z mm (CAD)','Orientation','PETG solid g (estimate)','PETG process g (estimate)','Minutes (estimate)','Bed'],rows)]
total=[sum(p['time_h_estimate'][i]*M['parts'][p['name']]['material_fraction_estimate'] for p in P) for i in [0,1]]
pr+=[f'Default printed material total: **{M["variants"]["astra"]["printed_PETG_20pct_g"]:.2f} g PETG (estimate)**. Whole-set print time **{total[0]:.1f}–{total[1]:.1f} h (estimate)**, excluding failed prints and material change/bed preparation. Hardware is separate. Nominal loaded stock **2.4 mm (CAD)**, measured-by-script flat-ray minimum **{minwall:.2f} mm (CAD)**, first-layer chamfer **0.2 mm (CAD)**. No physical wall measurement or layer-strength test has been made.']
for v in variants:
 rows=[]
 for n,r in A['variant_clamp_print_checks'][v].items():
  m=M['parts'][v+'/'+n];rows.append([n,' × '.join(f'{x:.2f}' for x in r['size_print_mm']),f"{m['exact_solid_volume_mm3_CAD']*1.27/1000:.2f}",f"{m['PETG_g']:.2f}",yn(r['bed_pass']),yn(r['support_screen_pass']),f"{r['wall_screen']['axis_face_min_ray_thickness_mm']:.2f}"])
 pr+=['## '+v+' replacement jaws','Print yz silhouette down; vehicle x axis vertical. Upper/lower filename and station suffix must match.',table(['STL','Print size mm (CAD)','Solid PETG g (estimate)','Process PETG g (estimate)','Bed','Support screen','Flat ray mm (CAD)'],rows)]
pr+=['## BOM',bom,'No new metal. Purchased nylon M3 hardware only; confirm nominal dimensions and protrusion physically. Support-free means the stated triangle screen passed, not that every slicer or filament will bridge reliably. Panels/cleats/clamps use the exported orientation to keep principal frame/jaw bending within extrusion planes; all cross-layer joint loads remain untested. Only the lower nose strip is suggested as an optional TPU experiment, with new deflection tests.']
(O/'PRINT.md').write_text('\n\n'.join(pr)+'\n')
# Artifact hashes for review/reproduction (do not hash runtime, backups or the hash file itself).
files=[]
for p in O.rglob('*'):
 if not p.is_file() or 'runtime' in p.parts or p.name=='release_sha256.json' or p.suffix in {'.blend1','.log'}:continue
 if p.suffix in {'.py','.sh','.md','.json','.npz','.csv','.stl','.glb','.blend','.png'}:files.append(p)
(O/'analysis/release_sha256.json').write_text(json.dumps({str(p.relative_to(O)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)},indent=2))
print('TABLES_WRITTEN',len(files),'CAD artifact count')
