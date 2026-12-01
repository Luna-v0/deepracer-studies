"""checks_table.md for styled_v1: the base table (../make_report.py, same format as merged_v1) + the styled extras: side-by-side with
merged_v1, the re-dressed-routes sweep set, the optical reconciliation, the strict motion screen, Astra's harness (second opinion),
heat numbers. Plain python: python3 report_styled.py"""
import json, os, sys, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)); UP = os.path.dirname(HERE)
sys.argv = [sys.argv[0], HERE]
spec = importlib.util.spec_from_file_location("make_report", os.path.join(UP, "make_report.py")); mr = importlib.util.module_from_spec(spec); spec.loader.exec_module(mr)
mr.main()
VAR = {"astra": HERE, "fable": os.path.join(HERE, "variant_fable"), "roll4": os.path.join(HERE, "variant_roll4")}
MER = {"astra": os.path.join(UP, "merged_v1"), "fable": os.path.join(UP, "merged_v1", "variant_fable"), "roll4": os.path.join(UP, "merged_v1", "variant_roll4")}


def load(p):
    p = os.path.join(p, "checks.json")
    return json.load(open(p)) if os.path.exists(p) else None


R = {v: load(d) for v, d in VAR.items()}; M = {v: load(d) for v, d in MER.items()}
vs = [v for v in VAR if R[v]]
f = mr.f
L = ["\n\n# styled_v1 extras\n"]


def common_mass(d):
    vl = os.path.join(d, "verify_exports.log")
    if not os.path.exists(vl):
        return {}
    out = {}
    for l in open(vl):
        if l.strip().startswith("COMMON-BASIS MASS"):
            k = l.split("MASS")[1].split(":")[0].strip(); out[k] = l.split("=")[-1].strip()
    return out


cm_s = common_mass(HERE); cm_m = common_mass(os.path.join(UP, "merged_v1"))
# ---- side by side with merged_v1
L.append("## Side by side: styled_v1 vs merged_v1 (same harness; merged_v1 as found in its folder; its roll-4 / m2 files carry the nose-split defect)\n")
L.append("| metric | " + " | ".join(f"styled {v}" for v in vs) + " | " + " | ".join(f"merged {v}" for v in vs) + " |\n|---|" + "---|" * (2 * len(vs)))


def row(name, fn_s, fn_m=None):
    fn_m = fn_m or fn_s
    cells = []
    for v in vs:
        try:
            cells.append(str(fn_s(R[v])))
        except Exception as e:
            cells.append("-")
    for v in vs:
        try:
            cells.append(str(fn_m(M[v])) if M[v] else "-")
        except Exception:
            cells.append("-")
    L.append(f"| {name} | " + " | ".join(cells) + " |")


def sw(r, s):
    S = r["checks"]["impactor_sets"][s]["summary"]; return f"{S['failed']} / {S['cases']} (min {S['min_eff_mm']})"


row("sweep failed / 64, dressed + crushed (pass criterion)", lambda r: sw(r, "dressed_bumpers_crushed"))
row("sweep failed / 64, ribbon dressed", lambda r: sw(r, "ribbon_dressed"))
row("sweep failed / 64, as modelled", lambda r: sw(r, "as_modelled"))
row("sweep failed / 64, re-dressed ROUTES (tubes, no deletion)", lambda r: sw(r, "redressed_routes_bumpers_crushed"), lambda r: "not run")
row("worst case (dressed + crushed)", lambda r: "{kind} {dir} {eff_mm} vs {req}".format(**r["checks"]["impactor_sets"]["dressed_bumpers_crushed"]["summary"]["worst"]))
row("FOV margin deg at the barrel front (>= 5)", lambda r: r["checks"]["fov"]["min_margin_deg"])
row("FOV margin deg at Astra's nominal origin (1 mm back)", lambda r: r["checks"]["fov_origins"].get("origin_1mm_back_astra_nominal"), lambda r: "-2.76 (Astra's exact audit)")
row("mouth h x w (mm)", lambda r: f"{r['notes']['mouth_height_mm']} x {r['notes']['mouth_width_mm']}")
row("ports usb / usb-c / hdmi / sd / gpio (free ray fraction)", lambda r: " / ".join(str(r["checks"]["port_access"][k]["free_fraction"]) for k in ("usb_ethernet_right", "usb_c_rear", "micro_hdmi_rear", "sd_card_left", "gpio_top")))
row("tyre envelope min mm (styled: 35 deg, +15/-10, +3.2 width; merged: 25 deg)", lambda r: r["checks"]["steering_suspension"]["tyre_envelope_min_mm"])
row("shocks + towers min mm", lambda r: r["checks"]["steering_suspension"]["shocks_towers_min_mm"])
row("body lowest z (vehicle)", lambda r: f"{r['checks']['ground_clearance']['body_min_z_mm']} ({r['checks']['ground_clearance']['part']})")
row("interference (hard/tyre/tub < 0.15 mm)", lambda r: r["checks"]["interference"] or "none")
row("vent area face cm2 total (intake / exhaust)", lambda r: f"{r['notes']['vent_area_total_cm2']} ({r['notes'].get('vent_intake_cm2','-')} / {r['notes'].get('vent_exhaust_cm2','-')})", lambda r: f"{r['notes']['vent_area_total_cm2']} (not split)")
row("vent throat cm2 total (intake / exhaust)", lambda r: f"{r['notes'].get('vent_throat_total_cm2')} ({r['notes'].get('vent_intake_throat_cm2')} / {r['notes'].get('vent_exhaust_throat_cm2')})", lambda r: "= face (straight slots)")
row("parts closed manifold (non-manifold edges per part)", lambda r: {k: p["nonmanifold_edges"] for k, p in r["parts"].items() if not p["manifold"]} or "all closed")
row("parts / fit 180", lambda r: f"{len(r['parts'])} / {all(p['fits_180'] for p in r['parts'].values())}")
row("mass solid-basis g (checks.json)", lambda r: r["checks"]["mass"]["total_g"])
row("mass COMMON basis g (+ 11.44 hw)", lambda r: cm_s.get(r["variant"], "-"), lambda r: cm_m.get(r["variant"], "-"))
row("CoG vehicle mm", lambda r: r["checks"]["mass"]["cog_vehicle_mm"])
L.append("\nmerged_v1 numbers come from its checks.json as found; its m1 table reported astra 64/1 (8.78), fable 64/1, common mass 152.8 / 146.9 g; the roll-4 "
         "and m2 files have the collapsed nose (REVIEW/LOG), so their sweep counts are not comparable.\n")
# ---- re-dressed routes
L.append("## Re-dressed cable routes (set `redressed_routes_bumpers_crushed`)\n")
L.append("The model's ribbon leg (y 64.5), the ESC lead on the plate strip, the three steering leads behind the stack (X -33.5) and the VIN pigtail (y 52.9) cross the shell. "
         "This set replaces them by explicit polylines (B frame, ESTIMATE; same endpoints) swept as tubes; nothing is deleted. Static clearance of each tube to the body and the sweep with the cable rule (cable gap - deflection >= 5) applied:\n")
for v in vs:
    rs = R[v]["checks"]["impactor_sets"].get("redressed_routes_bumpers_crushed")
    if not rs:
        continue
    L.append(f"- {v}: failed {rs['summary']['failed']} / {rs['summary']['cases']} (min eff {rs['summary']['min_eff_mm']}); cable-rule failures {rs['summary'].get('cable_rule_failed')} {rs['summary'].get('cable_rule_failed_dirs')}")
    L.append("  - route clearance to the body (mm): " + ", ".join(f"{k} {d['min_mm']} ({d['part']})" for k, d in rs["route_clearance_to_body"].items()))
r0 = R[vs[0]]["checks"]["impactor_sets"].get("redressed_routes_bumpers_crushed", {})
if r0:
    L.append("\nRoutes (astra, B mm): ")
    for k, d in r0["routes_B"].items():
        L.append(f"- {k} (r {d['r']}): {d['poly']} — {d['note']}")
# ---- optics
L.append("\n## Optical reconciliation (min angular margin of the body to the 120 x 80 view, deg; 5.0 = the brief's margin)\n")
keys = [k for k in R[vs[0]]["checks"]["fov_origins"] if k != "note"]
L.append("| origin / perturbation | " + " | ".join(vs) + " |\n|---|" + "---|" * len(vs))
for k in keys:
    L.append(f"| {k} | " + " | ".join(str(R[v]["checks"]["fov_origins"].get(k)) for v in vs) + " |")
L.append("\nLens-height endpoint screen (111 / 136 mm): " + " | ".join(f"{v}: z111 {R[v]['checks']['fov_lens_height_screen']['lens_z_111']['min_margin_deg']} deg, z136 {R[v]['checks']['fov_lens_height_screen']['lens_z_136']['min_margin_deg']} deg" for v in vs)
         + ". The mouth follows the modelled lens; the real lens height (QUESTIONS 8o) is a rebuild, not a tolerance.")
# ---- strict motion
L.append("\n## Strict motion screen (derived wall edges)\n")
L.append("| value | " + " | ".join(vs) + " |\n|---|" + "---|" * len(vs))
for k in ("strict_tyre_top_inboard", "shock_tower_top_mid", "MID_BOTTOM_Z", "NOSE_BOTTOM_Z"):
    L.append(f"| {k} (B) | " + " | ".join(f(R[v]["derived"]["strict_motion"].get(k)) for v in vs) + " |")
L.append("| arch_z / need_arch | " + " | ".join(f"{f(R[v]['design'].get('arch_z'))} / {R[v]['design'].get('need_arch')}" for v in vs) + " |")
L.append("| louvre rows (B Z) | " + " | ".join(str([[round(a, 1), round(b, 1)] for a, b in R[v]["notes"]["louvre_rows_B_Z"]]) for v in vs) + " |")
# ---- Astra harness
sj = os.path.join(HERE, "astra_harness", "summary.json")
L.append("\n## Second opinion: Astra's trajectory harness on styled_v1 (astra_harness/summary.json; Astra's own numbers for my first design in brackets)\n")
if os.path.exists(sj):
    A = json.load(open(sj))
    prev = {"astra": dict(mod=4310, dr=2661, cam=5, fov=-2.76, mot=0.0, tr=7431), "fable": dict(mod=3615, dr=2031, cam=3, fov=-2.77, mot=-1.94, tr=6390), "roll4": dict(mod=4747, dr=3073, cam=5, fov=-2.76, mot=0.0, tr=8202)}
    L.append("| metric | " + " | ".join(v for v in A) + " |\n|---|" + "---|" * len(A))
    L.append("| trajectories | " + " | ".join(f"{A[v]['trajectories']} [{prev[v]['tr']}]" for v in A) + " |")
    L.append("| failed paths, cables as modelled | " + " | ".join(f"{A[v]['failed_modelled']} [{prev[v]['mod']}]" for v in A) + " |")
    L.append("| failed paths, dressed filter | " + " | ".join(f"{A[v]['failed_dressed']} [{prev[v]['dr']}]" for v in A) + " |")
    L.append("| camera-only failed paths | " + " | ".join(f"{A[v]['camera_only_failed']} [{prev[v]['cam']}]" for v in A) + " |")
    L.append("| FOV extra margin deg (nominal origin) / pass | " + " | ".join(f"{round(A[v]['fov']['min_angular_margin_deg'], 2)} / {A[v]['fov']['pass']} [{prev[v]['fov']}]" for v in A) + " |")
    L.append("| conservative motion min mm / failed objects | " + " | ".join(f"{round(A[v]['motion_min_mm'], 2)} / {A[v]['motion_failed']} [{prev[v]['mot']}]" for v in A) + " |")
    L.append("| static keep-out groups min mm | " + " | ".join(str({k: round(g['min_clearance_lower_bound_mm'], 2) for k, g in A[v]['static_groups_min_mm'].items()}) for v in A) + " |")
    L.append("| broad walls pass (as modelled / dressed) | " + " | ".join(f"{A[v]['walls'].get('as_modelled')} / {A[v]['walls'].get('dressed_filtered')}" for v in A) + " |")
    L.append("\nAstra's harness credits only the added bodywork (tyres/chassis never stop a path), tests AABBs of every cable, and adds 3 mm deflection: its "
             "'failed paths' are not crash probabilities; the camera-only count and the direction of change vs my first design are the comparable numbers.")
else:
    L.append("not run yet (astra_harness/run_styled_checks.py)")
# ---- heat
hj = os.path.join(HERE, "heat.json")
if os.path.exists(hj):
    Hh = json.load(open(hj))
    L.append("\n## Heat (ESTIMATE; heat.md has the model and the measurement protocol)\n")
    L.append("| quantity | value |\n|---|---|")
    for k, v in Hh["results"].items():
        L.append(f"| {k} | {v} |")
    for k, v in Hh["vents"].items():
        L.append(f"| vents: {k} | {v} |")
with open(os.path.join(HERE, "checks_table.md"), "a") as fh:
    fh.write("\n".join(L) + "\n")
print("appended styled extras")
