"""Side-by-side table of both designs under Fable's protocol. python3 review/compare.py -> review/side_by_side.md"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "out_bodywork")
FABLE = {"astra": os.path.join(OUT, "checks.json"), "fable": os.path.join(OUT, "variant_fable", "checks.json"), "roll4": os.path.join(OUT, "variant_roll4", "checks.json")}
ASTRA = {v: os.path.join(HERE, f"astra_{v}", "checks.json") for v in ("astra", "fable", "roll4")}
SETS = ("as_modelled", "ribbon_dressed", "dressed_bumpers_crushed")


def load(p):
    try:
        return json.load(open(p))
    except Exception as e:
        return None


def fmt(x, nd=1):
    if x is None: return "n/a"
    if isinstance(x, bool): return "yes" if x else "no"
    if isinstance(x, float): return f"{x:.{nd}f}"
    return str(x)


def summarise(c):
    """c = checks dict (the 'checks' key)."""
    S = {}
    for s in SETS:
        if s in c["impactor_sets"]:
            sm = c["impactor_sets"][s]["summary"]
            S[s] = dict(failed=sm["failed"], cases=sm["cases"], min_eff=sm["min_eff_mm"], worst=sm["worst"], failed_dirs=sm["failed_dirs"])
    S["fov"] = c["fov"]
    S["steer"] = c["steering_suspension"]
    S["ground"] = c["ground_clearance"]
    S["ports"] = {k: v["free_fraction"] for k, v in c["port_access"].items()}
    S["clr"] = {k: v["min_mm"] for k, v in c["clearance_by_class"].items()}
    S["clr_objs"] = c["clearance_objects"]
    S["interf"] = c["interference"]
    S["print"] = c["print"]
    S["dressed"] = c.get("dressed_set", {})
    return S


def by_kind(c, setname):
    """min eff per impactor kind family for a set."""
    sw = c["impactor_sets"][setname]["sweeps"]
    fam = {}
    for s in sw:
        d = s["dir"]
        if s["kind"] == "wall":
            k = "wall_roof" if d.startswith("roof") else ("wall_side(60-90)" if any(d.startswith(f"yaw{a}_") for a in (60, 75, 90)) else "wall_front/rear(0-45)")
        elif s["kind"] == "sphere40":
            k = "sphere_roof" if d.startswith("roof") else ("sphere_front" if d.startswith("front") else ("sphere_rear" if d.startswith("rear") else "sphere_side"))
        else:
            k = "edge_roof" if d.startswith("roof") else ("edge_front" if d.startswith("front") else ("edge_rear" if d.startswith("rear") else "edge_side"))
        e = s["eff_mm"]
        if k not in fam or e < fam[k][0]:
            fam[k] = (e, s["req"], s["dir"], s["fragile"], s["contact"], s["pass_"])
    return fam


def main():
    rows = []
    data = {}
    for design, paths in (("fable", FABLE), ("astra", ASTRA)):
        for v, p in paths.items():
            j = load(p)
            data[(design, v)] = summarise(j["checks"]) if j else None
            data[("raw", design, v)] = j["checks"] if j else None
    cols = [(d, v) for d in ("fable", "astra") for v in ("astra", "fable", "roll4")]
    L = []
    L.append("# Both designs under Fable's check protocol (same harness, same model, same impactor set, same rules)\n")
    L.append("Columns: design / car variant. Rules: 64 impactor cases (flat walls yaw 0-90 both ends and sides, roof planes tilt 0-45, 40 mm sphere from 15 directions on a 4 mm grid, 15 mm edge in 12 orientations); pass = effective clearance >= 5 mm front/side/rear, >= 10 mm roof, after deflection (hull 1 mm, declared sacrificial bars 5 mm or geometrically crushed); FOV 120 x 80 + 5 deg; steering 25 deg lock, +15/-10 mm; cables as modelled vs dressed >= 11 mm inside each design's OWN hull.\n")
    L.append("Astra's part groups: BUMPER_LOWER = bumper_lower strip, BUMPER_UPPER = eyebrow strip, KEEPER_* = jaws, CAGE = rear module, NOSE = front module (see harness_on_astra.py).\n")
    hdr = "| check | " + " | ".join(f"{d} / {v}" for d, v in cols) + " |"
    L.append(hdr); L.append("|" + "---|" * (len(cols) + 1))
    def row(label, f):
        cells = []
        for d, v in cols:
            S = data[(d, v)]
            cells.append("n/a" if S is None else f(S, d, v))
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    for s in SETS:
        row(f"sweep {s}: failed / 64", lambda S, d, v, s=s: f"{S[s]['failed']} / {S[s]['cases']}" if s in S else "n/a")
        row(f"sweep {s}: min eff mm (worst case)", lambda S, d, v, s=s: f"{S[s]['min_eff']:.1f} ({S[s]['worst']['kind']} {S[s]['worst']['dir']} -> {S[s]['worst']['fragile'][:28]})" if s in S else "n/a")
    for fam in ("wall_front/rear(0-45)", "wall_side(60-90)", "wall_roof", "sphere_front", "sphere_rear", "sphere_side", "sphere_roof", "edge_front", "edge_rear", "edge_side", "edge_roof"):
        def f(S, d, v, fam=fam):
            c = data[("raw", d, v)]
            bk = by_kind(c, "dressed_bumpers_crushed")
            if fam not in bk: return "n/a"
            e, req, dr, fr, ct, ok = bk[fam]
            return f"{e:.1f} / req {req:.0f} {'ok' if ok else 'FAIL'} ({dr}: {fr[:22]})"
        row(f"min eff, dressed+crushed: {fam}", f)
    row("FOV min margin deg (req 5) / points inside", lambda S, d, v: f"{S['fov']['min_margin_deg']} / {S['fov']['points_inside_fov_plus_margin']}")
    row("steering+susp: tyre envelope to body mm", lambda S, d, v: f"{S['steer']['tyre_envelope_min_mm']:.1f} ({S['steer']['at'][0] if S['steer']['at'] else ''})")
    row("shocks/towers to body mm", lambda S, d, v: fmt(S['steer']['shocks_towers_min_mm']))
    row("body lowest point z mm (chassis ~19-22)", lambda S, d, v: f"{S['ground']['body_min_z_mm']:.1f} ({S['ground']['part']})")
    for k in ("usb_ethernet_right", "usb_c_rear", "micro_hdmi_rear", "audio_rear", "sd_card_left", "power_switch_left", "battery_connector", "gpio_top"):
        row(f"port access free fraction: {k}", lambda S, d, v, k=k: fmt(S['ports'].get(k), 2))
    for cls in ("fragile", "cable", "tub", "tyre", "hard"):
        row(f"static min clearance to body: {cls}", lambda S, d, v, cls=cls: fmt(S['clr'].get(cls), 1))
    row("interferences (hard/tyre/tub < 0.15 mm)", lambda S, d, v: str(len(S['interf'])) + (" " + ", ".join(k for k, _ in S['interf'][:4]) if S['interf'] else ""))
    row("cables outside own hull (dressed rule): ribbon pts / cable pts dropped", lambda S, d, v: f"{S['dressed'].get('ribbon_points_dropped')} / {S['dressed'].get('cable_points_dropped')}")
    row("wall thickness p20 mm (CAGE, NOSE)", lambda S, d, v: f"{fmt(S['print']['CAGE']['p20_thickness_mm'])}, {fmt(S['print']['NOSE']['p20_thickness_mm'])}")
    # per-case tables for the crushed set of both designs (astra variant), listing every failing case of either design
    L.append("\n## Every case that fails for either design (set dressed_bumpers_crushed, car variant astra)\n")
    L.append("| kind | dir | req | fable eff (fragile) | astra eff (fragile) |")
    L.append("|---|---|---|---|---|")
    cf = data[("raw", "fable", "astra")]; ca = data[("raw", "astra", "astra")]
    if cf and ca:
        sf = {(s["kind"], s["dir"]): s for s in cf["impactor_sets"]["dressed_bumpers_crushed"]["sweeps"]}
        sa = {(s["kind"], s["dir"]): s for s in ca["impactor_sets"]["dressed_bumpers_crushed"]["sweeps"]}
        for k in sf:
            a, b = sf[k], sa.get(k)
            if (not a["pass_"]) or (b and not b["pass_"]):
                L.append(f"| {k[0]} | {k[1]} | {a['req']:.0f} | {a['eff_mm']:.1f}{'' if a['pass_'] else ' FAIL'} ({a['fragile'][:24]}) | " + (f"{b['eff_mm']:.1f}{'' if b['pass_'] else ' FAIL'} ({b['fragile'][:24]})" if b else "n/a") + " |")
    L.append("\n## As-modelled failures (model cable routes), set as_modelled, car variant astra\n")
    for d in ("fable", "astra"):
        c = data[("raw", d, "astra")]
        if c:
            fl = c["impactor_sets"]["as_modelled"]["summary"]["failed_dirs"]
            L.append(f"- {d}: {len(fl)} failures: " + ", ".join(f"{k} {dr} {e:.1f}" for k, dr, e in fl))
    # mass
    mc = load(os.path.join(HERE, "mass_common.json"))
    if mc:
        L.append("\n## Mass on the common basis (Astra's voxel method, same settings, both STL sets; + 11.44 g hardware guess)\n")
        L.append("| design | printed PETG 4 perim / 20 % g | + hardware g | printed solid g | solid + hardware g | note |")
        L.append("|---|---|---|---|---|---|")
        t = mc["totals"]
        f = t["fable"]
        L.append(f"| fable (all 6 parts PETG) | {f['printed_PETG_20pct_g']:.1f} | **{f['total_PETG_20pct_plus_hw_g']:.1f}** | {f['printed_PETG_solid_g']:.1f} | {f['total_solid_plus_hw_g']:.1f} | own README basis (hull solid, bars TPU x 0.45, no hardware) = {f['fable_own_basis_g']:.1f}; bars TPU x 0.45 + hardware = {f['bars_TPU_45pct_plus_hw_g']:.1f} |")
        for v in ("astra", "fable", "roll4"):
            a = t[f"astra_{v}"]
            own = t.get("astra_own_report", {}).get(v, {}) if isinstance(t.get("astra_own_report"), dict) else {}
            L.append(f"| astra / {v} ({a['parts']} parts) | {a['printed_PETG_20pct_g']:.1f} | **{a['total_PETG_20pct_plus_hw_g']:.1f}** | {a['printed_PETG_solid_g']:.1f} | {a['total_solid_plus_hw_g']:.1f} | Astra's own report: {fmt(own.get('total_PETG_20pct_g'))} / solid {fmt(own.get('total_PETG_100pct_g'))} |")
        L.append("\nPer part (PETG 4 perimeters / 20 %):")
        L.append("| part | fable g | | part | astra g |")
        L.append("|---|---|---|---|---|")
        fp = sorted(mc["fable"].items(), key=lambda kv: -kv[1]["PETG_20pct_g"]); ap = sorted(((k, v) for k, v in mc["astra"].items() if "/" not in k and not k.startswith("clamp_")), key=lambda kv: -kv[1]["PETG_20pct_g"])
        for i in range(max(len(fp), len(ap))):
            a = f"{fp[i][0]} | {fp[i][1]['PETG_20pct_g']:.1f}" if i < len(fp) else " | "
            b = f"{ap[i][0]} | {ap[i][1]['PETG_20pct_g']:.1f}" if i < len(ap) else " | "
            L.append(f"| {a} | | {b} |")
    open(os.path.join(HERE, "side_by_side.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
