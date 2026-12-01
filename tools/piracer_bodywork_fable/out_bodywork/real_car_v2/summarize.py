"""Print the key numbers of every real_car_v2 build (reads checks.json and mass_common.json). Usage: python3 summarize.py"""
import os, json
H = os.path.dirname(os.path.abspath(__file__))
for c in "AB":
    for sub in ("", "variant_fable", "variant_roll4", "thin_skin_study"):
        p = os.path.join(H, c, sub, "checks.json")
        if not os.path.exists(p):
            continue
        R = json.load(open(p)); ch = R.get("checks", {}); N = R["notes"]
        cam = ch["camera"]; S = ch["impactor_summary"]; st = ch["steering_suspension"]
        mc = os.path.join(H, c, sub, "mass_common.json")
        mct = json.load(open(mc))["_total"] if os.path.exists(mc) else {}
        print(f"== {c} {sub or 'astra'}: csg_failures {len(R['csg_failures'])} {[f[0] for f in R['csg_failures']]}")
        print(f"   roof {N['roof_ground_mm']:.1f} length {N['length_mm']:.1f}" + (f" bar {N['scoop_ground_mm']:.1f} hood_nose {N['hood_nose_ground_mm']:.1f} cowl {N['cowl_ground_mm']:.1f} hood_len {N['hood_length_mm']:.1f} rake {N['windshield_rake_deg']:.1f} sight {N['hood_sight_deg_below_horizontal']:.1f}" if c == 'A' else ""))
        print(f"   lens ground {cam['lens_ground_mm']:.1f} pitch {cam['pitch_deg']:.2f} | 120x80: inside {cam['pin120x80']['points_inside_view']} band {cam['pin120x80']['bottom_band_deg']} deg rows {cam['pin120x80']['bottom_band_fraction_of_rows']} upper {cam['pin120x80']['upper_half_points']} margins t/b/s {cam['pin120x80'].get('top_margin_deg')}/{cam['pin120x80'].get('bottom_margin_deg')}/{cam['pin120x80'].get('side_margin_deg')}")
        print(f"   cm2: band {cam['cm2_62x49']['bottom_band_deg']} rows {cam['cm2_62x49']['bottom_band_fraction_of_rows']} | pitch sens {[(k, v['bottom_band_deg'], v['rows'], v['points_inside']) for k, v in cam['pitch_sensitivity_120x80'].items()]}")
        print(f"   sweep failed {S['failed']}/{S['cases']} min {S['min_eff_mm']} failed_dirs {S['failed_dirs']} worst {S['worst']['kind']} {S['worst']['dir']} {S['worst']['fragile']}")
        print(f"   cable min over sweep {min(s['cable_raw_mm'] for s in ch['impactor_sweeps'] if s.get('cable_raw_mm') is not None)}")
        print(f"   tyre env {st['tyre_envelope_min_mm']} shocks {st['shocks_towers_min_mm']} | interference {ch['interference']} | fragile rigid static {ch['fragile_rigid_min_mm']} ribbon {ch['ribbon_min_mm']} | classes {dict((k, v['min_mm']) for k, v in ch['clearance_by_class'].items())}")
        print(f"   vents in {ch['vents']['intake_cm2']} out {ch['vents']['exhaust_cm2']} {[(v['name'], v['role'], v['area_cm2']) for v in ch['vents']['items']]}")
        print(f"   parts {[(k, v['size_mm'], v['mass_g_solid'], v['fits_180'], v['manifold']) for k, v in ch['parts'].items()]}")
        print(f"   mass solid {ch['mass']} common {mct} ground clearance {ch['ground_clearance_body_mm']}")
