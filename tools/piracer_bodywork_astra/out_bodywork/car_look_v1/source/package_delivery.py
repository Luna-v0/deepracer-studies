"""Assemble comparison documents from final CAD checks and existing renders. Offline."""
import json, csv, hashlib, textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
OUT=Path(__file__).resolve().parent.parent
IDS=['C3','C4','H3','H4']
RANK={'C3':1,'H4':2,'H3':3,'C4':4}
NAMES={'C3':'FORWARD','C4':'VECTOR','H3':'CLASSIC','H4':'GRAND'}
TYPES={'C3':'Cab-forward pickup','C4':'Supercar-wedge study','H3':'Retro coupe','H4':'Long-hood GT'}
DATA={c:json.loads((OUT/c/'checks.json').read_text()) for c in IDS}

for cid,d in DATA.items():
    d['manufacturing']['mounting']='Four M3 plate-clamp holes plus four M3 roof-splice holes; one underside splice joins all four shell quarters. Screw grip, washers, loaded roof stock and retention under impact remain unverified.'
    d['manufacturing']['access']='Undo four roof-splice screws and four plate-clamp screws with one M3 hex key, then lift quarters. USB-C, SD, GPIO and ribbon exposed; access tool paths and timed removal unverified.'
    d['manufacturing']['minimum_normal_wall_thickness_verified']=False
    d['manufacturing']['support_design_verified']=False
    d['mass']['uncertainty_note']='The 8 percent allowance is a planning assumption, not a measured/statistical bound. CAD solid upper estimate excludes support waste; no slicer result exists.'
    (OUT/cid/'checks.json').write_text(json.dumps(d,indent=2)+'\n')
    # This wrapper keeps the concept build entrypoint within its own deliverable folder.
    (OUT/cid/'build.py').write_text('''"""Run through workspace ./run_blender.sh; edit CONCEPTS in ../source/build_concepts.py."""
import sys, runpy
from pathlib import Path
source=Path(__file__).resolve().parent.parent/'source/build_concepts.py'
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else ['all']
sys.argv=[str(source),'--','''+repr(cid)+''',*args]
runpy.run_path(str(source),run_name='__main__')
''')
    with (OUT/cid/'sweep_summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['variant','sweep','shape','direction','edge_axis','required_mm','minimum_gap_mm','passed','trajectories','worst_object'])
        for var,v in d['variants'].items():
            for sweep in ['smoke_sweep','full_64_case_sweep']:
                if sweep not in v:continue
                for r in v[sweep]['rows']:
                    w.writerow([var,sweep,r['kind'],r['direction'],r.get('axis',''),r['required_mm'],r['minimum_gap_mm'],r['passed'],r['trajectories'],r.get('object',r.get('worst',{}).get('object',''))])

lines=['# Astra · PiRacer round 3 · car-look concepts','',
'[Open the comparison sheet](concepts_sheet.png). Development order: **C3, H4, H3, C4**. C3 is the first pick for further work; H4 shows the hood-visible alternative. **None satisfies the complete protection/fit/printing brief yet. These are reviewable concept packages, not approved print files.**','',
'## The four cars','',
'- **C3 / FORWARD:** a small cab-forward pickup with a flat camera nose and a short covered rear deck. The upright cab, exposed wheels, door/window shapes and separate tail give the clearest match to its intended type. The rear deck is covered, not a usable open cargo bed. The tall nose aperture and large side vents remain visually dominant. First pick because its proportions accept the unchanged high camera and preserve a clear image.','- **C4 / VECTOR:** an angular wedge with the camera inside the nose intake. It reads as a tall compact car/mini-van rather than a convincing low supercar. **Rejected as the supercar direction after visual review**, retained as the fourth documented study. A larger wheelbase or lower electronics would be needed for authentic supercar proportions; neither was changed. It also misses the wider-tyre clearance target.','- **H3 / CLASSIC:** a small closed retro coupe with a curved roof, round headlights and a visible hood. The curved roof and lamps distinguish it from the wedges, but the high central camera mouth and short wheelbase make it closer to a stylised micro-coupe than a classic low sports car. Third choice.','- **H4 / GRAND:** a compact GT with a pointed long hood, divided side windows and rectangular headlights. Its hood-to-cabin separation is more car-like than C4, though the tall electronics still dominate the proportions. Second choice; it uses nearly the whole permitted lower camera band.','',
'The shells have physical wheel arches, four shell quarters, two plate keepers and one roof splice. Window, lamp and trim colours are paint; ventilation slots are actual holes. The camera remains a visible black optical element in the central nose opening. The existing rear LED is visible through tail ventilation; its alignment with the painted lamp shapes is not validated.','',
'## Comparable results','',
'Mass below is the **solid-CAD upper material estimate on the required common settings**, including 11.44 g hardware, excluding supports. It is not a slicer or measured mass. All four exceed the 180 g soft limit even allowing the stated planning tolerance.','',
'| Concept | Family | PETG estimate g | Nominal camera result | Worst wheel gap, all variants mm | Intake / exhaust cm² |','|---|---|---:|---|---:|---:|']
for cid,d in DATA.items():
    c=d['variants']['astra']['camera'];cam=f"+{c['min_margin_deg']:.3f}° margin" if cid.startswith('C') else f"{c['bottom_intrusion_deg']:.3f}° bottom intrusion"
    lines.append(f"| [{cid}]({cid}/astra_{cid}_front34.png) | {cid[0]} | {d['mass']['total_PETG_g']:.2f} | {cam} | {min(v['wheel_arches']['min_conservative_mm'] for v in d['variants'].values()):.3f} | {d['vent_areas']['intake_cm2']:.2f} / {d['vent_areas']['exhaust_cm2']:.2f} |")
lines+=['','All have seven closed manifold parts, each within 180 × 180 × 180 mm in the supplied print orientation. A closed mesh and a bed-size pass do **not** establish printable wall thickness, support strategy, joint retention or crash strength.','',
'| Concept / variant | Fixed-shell camera | Wheel ≥5 mm | Fit screen | Failed smoke cases / 12 |','|---|---|---|---|---:|']
for cid,d in DATA.items():
    for variant,v in d['variants'].items():
        lines.append(f"| {cid} / {variant} | {'PASS' if v['camera']['passed'] else 'FAIL'} | {'PASS' if v['wheel_arches']['passed'] else 'FAIL'} | {'PASS' if v['keepout_fit']['passed'] else 'FAIL'} | {v['smoke_sweep']['failed_cases']} |")
lines+=['','All three source variants are checked against the **same nominal shell**, not silently refitted. The lower-camera variant and rolled-camera variant fail optics on every concept. They require a new aperture/body build from the measured camera pose. On roll4 the H3/H4 bottom intrusions are '+f"{DATA['H3']['variants']['roll4']['camera']['bottom_intrusion_deg']:.3f}° / {DATA['H4']['variants']['roll4']['camera']['bottom_intrusion_deg']:.3f}°"+'. C4 has only '+f"{DATA['C4']['variants']['fable']['wheel_arches']['min_conservative_mm']:.3f} mm"+' conservative arch clearance on the wider fable model.','',
'### Fit and protection failures','',
'The nominal Pi, HAT, cooler, camera and connector mesh surfaces have positive fit gaps, but the cable/ribbon checks prevent an overall fit pass. The full per-object evidence, triangle intersection flags and sampling bounds are in each `checks.json`. No wiring was hidden, deleted or moved to obtain a pass.','',
'| Nominal concept | Pi lower bound mm | Camera lower bound mm | Ribbon lower bound mm |','|---|---:|---:|---:|']
for cid,d in DATA.items():
    g=d['variants']['astra']['keepout_fit']['groups_min_lower_bound_mm'];lines.append(f"| {cid} | {g['Pi']:.3f} | {g['camera']:.3f} | {g['ribbon']:.3f} |")
lines+=['','C3 nominal geometry intersects `PWM0_ESC_lead_1` and `CSI_white_16mm_ribbon`. Tail LED leads also fail the conservative sampled fit bound. The earlier plate-arm relocation removed one contact location but did not remove every ribbon conflict. These remaining intersections are real CAD defects to resolve before printing.','',
'**C3 full sweep:** 64 orientation/shape cases per variant, each finite-impactor case containing many component-centred trajectories. Ten horizontal directions and six roof/diagonal directions × wall, 40 mm sphere and two orientations of a 15 mm × 60 mm capsule edge = 64. Results:','',
'| Variant | Passed / 64 | Failed / 64 |','|---|---:|---:|']
for var,v in DATA['C3']['variants'].items():
    s=v['full_64_case_sweep'];lines.append(f"| {var} | {64-s['failed_cases']} | {s['failed_cases']} |")
lines+=['','The nominal C3 smoke failures include side-sphere paths through exposed wheel/steering regions, rear/roof spheres near tail-LED wiring, and a roof edge near steering wiring. `sweep_summary.csv` provides every case and its limiting object; `checks.json` retains trajectory counts, contact positions and category minima. The test takes no protection credit from tyres/chassis and compares finite impactors against source-object bounding boxes, so some failures are conservative. They are still failures, not waived passes. Flat-wall stand-off alone does not establish rollover protection against local objects. Zero shell deflection is assumed; impact energy, fastener strength and real material failure are unmodelled.','',
'### Camera view and masks','',
'The default exported optical origin is (228.839, 0, 133.145) mm, with approximately 15.969° downward pitch. The brief’s approximate 119 mm height describes the lower variant, not this default scene. The actual `camera_link` and model parameters drive the optical cut. No source component or camera pose was changed.','',
'C3/C4 preserve 120° × 80° with approximately 6° minimum angular surface margin (5° required). Each nominal ray grid has zero body hits. H3 uses 8.000° and H4 9.800° of the lower image field, with no sampled hits above the bottom 10°; upper and side edges retain the cut’s extra angular allowance. Exact values are sampled CAD results, not physical optical measurements. Angular surface sampling uses ≤1.5 mm triangle edges plus a 121 × 161 ray grid (1° horizontal, 0.5° vertical).','',
'Every POV is rendered at 1400 × 1000 with pixel aspect chosen to represent a 120° × 80° pinhole field; the PNG is a rescaled sensor rectangle. Only the illustrative source lens surfaces are hidden in POV to keep a virtual camera at its entrance pupil from filming its own lens. All bodywork remains. The empty grey scene is intentional: C shows no body, H shows the fixed matte lower hood band. There is no glossy window over the opening. H-family simulation/training images need the same calibrated hood mask; do not infer its pixel height as intrusion/80 because pinhole projection is nonlinear.','',
'### Ventilation and first-pick heat','',
'Every concept has the following sampled throat areas (both flanks included). Paint receives zero area credit.','',
'| Feature | Role | Free throat cm² |','|---|---|---:|']
for v in DATA['C3']['vent_areas']['features']:lines.append(f"| {v['feature']} | {v['role']} | {v['free_throat_cm2']:.2f} |")
lines+=['','Intake totals **59.76 cm²**, just below the 60 cm² target; exhaust is **66.48 cm²**, above it. The total **126.24 cm²** fails the earlier 232 cm² goal. Apertures use a 1 mm line-of-sight grid through local shell depth; the roof-splice obstruction is deducted. These are geometric throat estimates, not measured flow capacity.','',
'Only C3 has a [heat estimate](C3/heat.md) and [machine-readable assumptions](C3/heat.json). At assumed 25 °C ambient and 6.5 W total heat, the lumped model gives 8.6 °C stationary air rise and 3.5 °C at assumed 2 m/s. With an assumed 4 W SoC and 9 K/W cooler resistance, that corresponds to 69.6 °C / 64.5 °C SoC versus a 61 °C open-car comparator. The adverse sensitivity case extrapolates to 104.6 °C before any throttling response, demonstrating that cooling is not established. No fan, CFD, measurements or thermal pass is claimed.','',
'## Manufacturing and access assumptions','',
'Common mass basis: PETG 1.27 g/cm³; 0.4 mm nozzle/line width, 0.2 mm layers; four perimeters; four bottom and four top layers; 20% infill; +11.44 g hardware. Exact closed CAD volume is treated as solid for the upper estimate: thin skins/ribs mostly fill under these settings. Thick-junction infill savings are not credited. The 8% planning allowance is not a statistical confidence interval. Slicing is still required.','',
'The loft uses nominal 1.6 mm offsets, with 2.4 mm bulkhead/arm/splice stock. **Minimum wall thickness normal to sloping surfaces is not verified and the offsets can produce thinner sloped walls.** Loaded roof screw lands also need 2.4 mm stock verification/reinforcement. Thus the wall/load requirement is not a pass. The roof splice and M3 holes are modelled, but screw lengths, washers, clamp grip and joint stiffness are not released. The hardware mass is the common accounting allowance, not a verified bill of materials.','',
'Shell quarters are exported centre-split-face down; keepers and roof splice flat. Arch lips, slot roofs and clamp arms need supports; ≤55° overhang compliance and support geometry remain unverified. Support demand and wall thickness need a slicer review before any physical test. The four shell parts follow the centre hood/roof spine and door split. The four roof-splice and four plate-clamp screws are intended to use one M3 hex key, exposing USB-C, SD, GPIO and CSI after the quarters lift off; actual tool paths, SD extraction and removal time remain unverified. The housing is open underneath around the existing chassis and exposed wheels.','',
'## Files and reproduction','',
'Each concept folder contains `build.py`, `parameters.json` (the generated parameter snapshot), `concept.blend`, `assembly.glb` (real car plus shell), `bodywork.glb`, `bodywork_on_car_mm.stl`, seven `stl/*_print_mm.stl` files, `geometry_vehicle_mm.json`, `parts.json`, `checks.json`, `sweep_summary.csv`, and five required PNGs. C3/H4 additionally have exploded views; C4/H3 have section views exposing the actual Pi stack and chassis. GLBs use metres; STLs and geometry JSON use millimetres.','',
'Edit `CONCEPTS` and the shared dimensions in `source/build_concepts.py`; the per-concept entrypoint delegates to that shared parametric source. `parameters.json` is a snapshot, not a second editable source. Examples, from the workspace root:','',
'```sh\nDEVICE=CPU ./run_blender.sh out_bodywork/car_look_v1/C3/build.py -- all front34 side rear34 front pov exploded\nDEVICE=CPU ./run_blender.sh out_bodywork/car_look_v1/source/check_concepts.py -- C3 --full\npython out_bodywork/car_look_v1/source/heat_estimate.py\npython out_bodywork/car_look_v1/source/package_delivery.py\n```','',
'`rebuild.sh` covers all four concepts, their checks, the first-pick heat estimate and the sheet. It must be run from the workspace root. Review any newly rendered images again; automated file verification cannot replace the visual review. `source/refine_appearance.py` records the final material-only repair on the already checked geometry; the shared builder includes the same atlas and H3 normal treatment.','',
'Provenance: unchanged local merged v3 model and its astra/fable/roll4 variants; evaluated-mesh snapshots in `evidence/`; strict wheel motion rules from the allowed read-only `styled_v1` reference. That reference’s geometry file did not contain the promised complete keep-out set, so actual local model meshes were used. No other designer’s concept folder or `review_fable/` was read. Work was offline, Blender was headless CPU through the required launcher, and no commit/push was made. No dimensions were newly measured; real-car fit still needs the ruler readings referenced by the brief.','']
(OUT/'README.md').write_text('\n'.join(lines))

# Same-size source views, placed without per-concept zooming or cropping.
sheet=Image.new('RGB',(2800,1500),'#edf0f2');d=ImageDraw.Draw(sheet)
font=lambda size:ImageFont.load_default(size=size)
d.text((42,24),'ASTRA  /  PiRacer car-look studies',fill='#162934',font=font(42))
d.text((42,82),'Same camera scale and lighting  |  CAD concepts with unresolved fit/protection failures',fill='#46545c',font=font(25))
for i,cid in enumerate(IDS):
    x=20+i*695;data=DATA[cid];cam=data['variants']['astra']['camera']
    d.rounded_rectangle((x,130,x+675,1395),radius=14,fill='white')
    d.text((x+20,150),f"{cid}  {NAMES[cid]}",font=font(33),fill='#172a35')
    d.text((x+20,195),f"Family {cid[0]}  /  {TYPES[cid]}",font=font(24),fill='#46545c')
    d.text((x+20,232),f"Development rank {RANK[cid]}"+('  -  rejected supercar direction' if cid=='C4' else ''),font=font(21),fill='#9b4636' if cid=='C4' else '#156266')
    for view,y in [('front34',280),('side',760)]:
        im=Image.open(OUT/cid/f'astra_{cid}_{view}.png').convert('RGB').resize((651,465),Image.Resampling.LANCZOS)
        sheet.paste(im,(x+12,y))
    d.text((x+20,1240),f"{data['mass']['total_PETG_g']:.1f} g  PETG upper estimate",font=font(27),fill='#172a35')
    opt=f"Clear-view margin +{cam['min_margin_deg']:.3f} deg" if cid[0]=='C' else f"Bottom hood band {cam['bottom_intrusion_deg']:.3f} deg"
    d.text((x+20,1280),opt,font=font(25),fill='#172a35')
    wheel=min(v['wheel_arches']['min_conservative_mm'] for v in data['variants'].values())
    d.text((x+20,1320),f"Wheel gap >= {wheel:.3f} mm (3 variants)",font=font(24),fill='#9b4636' if wheel<5 else '#172a35')
    d.text((x+20,1355),'7 parts  |  59.76 / 66.48 cm2 inlet / outlet',font=font(22),fill='#46545c')
d.text((42,1422),'Nominal optics only; all alternate camera poses fail. All masses exceed 180 g. No concept is ready to print.',font=font(26),fill='#8a3d31')
d.text((42,1460),'First pick C3: full 64-case sweep per variant + heat estimate. See README.md and checks.json for failed cases and assumptions.',font=font(23),fill='#46545c')
sheet.save(OUT/'concepts_sheet.png')
print('Wrote README, comparison sheet, per-concept entrypoints and sweep CSVs.')
