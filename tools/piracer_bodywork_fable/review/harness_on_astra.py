"""Run Fable's unchanged check harness (out_bodywork/bodywork_checks.py) on ASTRA's bodywork geometry.
Usage (workspace root):  ./run_blender.sh review/harness_on_astra.py -- --variant astra|fable|roll4 [--render]
Astra's package is read only: its parts come from analysis/bodywork_geometry.json (31 common parts, vehicle mm) and
analysis/mounts_variants.json (8 jaws per car variant). They are grouped into my six part names so the harness's rules apply unchanged:
  BUMPER_LOWER = bumper_lower, BUMPER_UPPER = eyebrow   (Astra's declared sacrificial nose strips -> bumper deflection rule)
  KEEPER_L / KEEPER_R = the plate-edge jaws              (keeper material/colour)
  CAGE = rear module (side_*_rear, roof_rear, tail_grille, rear/roof cleats behind x 104, splices), NOSE = front module.
The dressed-cable rule (cables assumed >= CABLE_DRESS_IN inside the hull) is applied to ASTRA's hull envelope (G built from its panels).
"""
import sys, os, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "out_bodywork")
ASTRA = os.path.join(os.path.dirname(ROOT), "piracer_bodywork_astra", "out_bodywork")
for p in (OUT,):
    if p not in sys.path:
        sys.path.insert(0, p)
import bpy
import numpy as np
from mathutils import Matrix, Vector
import build_bodywork as BB
import bodywork_params as P
import bodywork_csg as C
import bodywork_checks as K


def log(*a):
    print("[rev]", " ".join(str(x) for x in a), flush=True)


GROUPS = {
    "BUMPER_LOWER": lambda n: n == "bumper_lower",
    "BUMPER_UPPER": lambda n: n == "eyebrow",
    "KEEPER_L": lambda n: n.startswith("clamp_") and n.endswith("_L"),
    "KEEPER_R": lambda n: n.startswith("clamp_") and n.endswith("_R"),
    "NOSE": lambda n: n in ("side_L_front", "side_R_front", "roof_front") or n.startswith("front_cleat") or n in ("roof_cleat_-1_140", "roof_cleat_1_140", "roof_cleat_-1_232", "roof_cleat_1_232"),
}


def group_of(name):
    for g, f in GROUPS.items():
        if f(name):
            return g
    return "CAGE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="astra", choices=list(BB.VARIANT_BLEND))
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--renders", default="hero,sweep")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = ap.parse_args(argv)
    t0 = time.time()
    blend = os.path.join(ROOT, BB.VARIANT_BLEND[a.variant])
    bpy.ops.wm.open_mainfile(filepath=blend)
    outdir = os.path.join(HERE, "astra_" + a.variant)
    os.makedirs(outdir, exist_ok=True)
    m = BB.Model(P.SURFACE_SAMPLE_MM)
    BB._MODEL = m
    D = BB.derive_keepouts(m)
    Gf = BB.design(D)
    # ---- Astra parts -> B frame, grouped
    geom = json.load(open(os.path.join(ASTRA, "analysis", "bodywork_geometry.json")))
    mounts = json.load(open(os.path.join(ASTRA, "analysis", "mounts_variants.json")))[a.variant]
    allparts = {k: (np.array(v["vertices"], float), np.array(v["triangles"], int)) for k, v in geom.items() if v["kind"] != "mount"}
    allparts.update({k: (np.array(v["vertices"], float), np.array(v["triangles"], int)) for k, v in mounts.items()})
    col = bpy.data.collections.new("ASTRA_B_mm")
    bpy.context.scene.collection.children.link(col)
    grouped = {g: ([], []) for g in ("CAGE", "NOSE", "BUMPER_LOWER", "BUMPER_UPPER", "KEEPER_L", "KEEPER_R")}
    members = {g: [] for g in grouped}
    for name, (V, T) in allparts.items():
        g = group_of(name)
        vs, ts = grouped[g]
        off = sum(len(v) for v in vs)
        vs.append(m.to_B(V)); ts.append(T + off); members[g].append(name)
    parts = {}
    for g, (vs, ts) in grouped.items():
        V = np.vstack(vs); T = np.vstack(ts)
        o = C.mesh_object(g, [tuple(v) for v in V], [tuple(int(i) for i in t) for t in T], col)
        o.hide_render = True; o.hide_viewport = True
        parts[g] = o
        log(f"group {g}: {len(members[g])} parts, {len(V)} verts, bbox B {V.min(0).round(1).tolist()} .. {V.max(0).round(1).tolist()}")
    # ---- G for Astra's hull (only used by the dressed-cable rule and the bar-crush transform of the harness)
    sideL = np.vstack([m.to_B(allparts[n][0]) for n in ("side_L_rear", "side_L_front")])
    sideR = np.vstack([m.to_B(allparts[n][0]) for n in ("side_R_rear", "side_R_front")])
    roof = np.vstack([m.to_B(allparts[n][0]) for n in ("roof_rear", "roof_front")])
    tail = m.to_B(allparts["tail_grille"][0])
    strips = np.vstack([m.to_B(allparts[n][0]) for n in ("bumper_lower", "eyebrow")])
    G = dict(Gf)
    G["W"] = G["Wn"] = float(min(np.percentile(sideL[:, 1], 2), np.percentile(-sideR[:, 1], 2)))
    G["Z_roof_in"] = G["Z_nose_in"] = float(np.percentile(roof[:, 2], 2))
    G["X_rear_in"] = float(np.percentile(tail[:, 0], 98))
    G["X_ramp0"], G["X_ramp1"] = 0.0, 1.0
    G["X_front_out"] = float(strips[:, 0].min())
    G["astra_hull_note"] = "W/Z_roof_in/X_rear_in = Astra's panel inner faces in B (dressed-cable rule); X_front_out = strips' rear face (crush rule)"
    log("G (astra hull):", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in G.items()})
    colcar = bpy.data.collections.new("ASTRA_on_car")
    bpy.context.scene.collection.children.link(colcar)
    placed = BB.place_on_car(parts, m, colcar)
    R = K.run_all(m, D, G, parts, placed, outdir, P)
    R["astra_groups"] = members
    R["note"] = ("Fable's harness on Astra's geometry. Part names are groups (see astra_groups). The 'print' block's overhang numbers are "
                 "meaningless here (Astra prints each panel flat; the group got my CAGE/NOSE print rotation); thickness stats are valid. "
                 "The 'mass' block is the harness's solid-PETG rule with the strips at BUMPER_INFILL: use mass_common.json instead.")
    # volumes per group (solid) for the common mass basis
    vols = {}
    for g, o in parts.items():
        vols[g] = round(C.volume_mm3(o) / 1000, 3)
    R["group_volume_cm3"] = vols
    res = dict(variant=a.variant, design="astra", derived=D, design_G=G, checks=R, elapsed_s=round(time.time() - t0, 1))
    with open(os.path.join(outdir, "checks.json"), "w") as f:
        json.dump(res, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    log("checks written", os.path.join(outdir, "checks.json"), "in", round(time.time() - t0), "s")
    if a.render:
        K.renders(m, D, G, parts, placed, outdir, P, R, which=a.renders)
    log(f"done in {time.time()-t0:.0f} s")
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
