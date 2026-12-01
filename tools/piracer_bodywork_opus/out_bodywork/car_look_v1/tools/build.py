"""car_look_v1 driver (Opus). From the workspace root:
  ./run_blender.sh out_bodywork/car_look_v1/tools/build.py model/out/piracer_merged.blend -- --variant astra --concepts C1,H2 [--render] [--full64 C1] [--exploded C1,H2] [--no-checks]
variants: astra = model/out (build + exports + renders), fable = model/out_fable (parametric rebuild from that car's anchors, checks),
roll4 = model/out_roll4 (the astra print placed on the 4-deg rolled deck, checks).
Outputs per concept: out_bodywork/car_look_v1/<cid>/ (stl/, renders, checks_<variant>.json, <cid>_on_car_mm.stl, <cid>_on_car.glb)."""
import sys, os, json, time, math, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import bpy
from mathutils import Matrix, Vector
import carlib as L
import kit as K
import checks as CK
import concepts as CC
import render as RR

OUT = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(OUT))
VAR_DIR = {"astra": "model/out", "fable": "model/out_fable", "roll4": "model/out_roll4", "dbg": "model/out"}


def jdump(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else (bool(x) if isinstance(x, np.bool_) else str(x)))


def save_parts_npz(path, parts):
    d = {}
    for nm, o in parts.items():
        V, T = L.mesh_arrays(o)
        d[nm + "__V"] = V; d[nm + "__T"] = T
        mats = [m.name if m else "" for m in o.data.materials]
        d[nm + "__M"] = np.array([mats[o.data.polygons[t.polygon_index].material_index] if mats else "" for t in o.data.loop_triangles])
    np.savez_compressed(path, **d)


def parts_from_npz(path, col, M=None):
    z = np.load(path, allow_pickle=True)
    parts = {}
    for k in z.files:
        if not k.endswith("__V"):
            continue
        nm = k[:-3]
        V = z[k]; T = z[nm + "__T"]
        if M is not None:
            V = V @ M[:3, :3].T + M[:3, 3]
        o = L.mesh_obj(nm, V, T, col)
        if nm + "__M" in z.files and len(z[nm + "__M"]) == len(T):
            names = list(dict.fromkeys(z[nm + "__M"].tolist()))
            o.data.materials.clear()
            for n in names:
                o.data.materials.append(bpy.data.materials.get(n) or L.mat(n, (0.5, 0.5, 0.5)))
            idx = {n: i for i, n in enumerate(names)}
            for p, n in zip(o.data.polygons, z[nm + "__M"].tolist()):
                p.material_index = idx[n]
        parts[nm] = o
    return parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="astra")
    ap.add_argument("--concepts", default="all")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--renders", default="front34,side,rear34,front,pov")
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--no-checks", action="store_true")
    ap.add_argument("--full64", default="")
    ap.add_argument("--exploded", default="")
    ap.add_argument("--preview", action="store_true", help="low-res quick renders into _scratch/preview")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = ap.parse_args(argv)
    t0 = time.time()
    vdir = os.path.join(ROOT, VAR_DIR[a.variant])
    params = json.load(open(os.path.join(vdir, "piracer_params.yaml")))
    objs = L.extract_car(spacing=1.5)
    A = K.anchors(objs, params)
    L.log(f"variant {a.variant}: lens {np.round(A['lens'],1)} upright top {A['upright_top']:.1f} cable top {A['cable_top']:.1f} plate {A['plate_top']:.1f}")
    ids = list(CC.CONCEPTS) if a.concepts == "all" else a.concepts.split(",")
    full = set(a.full64.split(",")) if a.full64 else set()
    expl = set(a.exploded.split(",")) if a.exploded else set()
    for cid in ids:
        t1 = time.time()
        fn, meta = CC.CONCEPTS[cid]
        cdir = os.path.join(OUT, cid) if a.variant != "dbg" else os.path.join(OUT, "_scratch", "dbg", cid); os.makedirs(cdir, exist_ok=True)
        col = L.get_col("BODY_" + cid)
        L.FAILED.clear()
        if a.variant == "roll4":
            # the same print as astra, carried by the rolled deck: V_r4 = T_r4 . T_astra^-1 . V_astra
            pa = json.load(open(os.path.join(ROOT, VAR_DIR["astra"], "piracer_params.yaml")))
            Ta = K.deck_transform(pa); Tr = K.deck_transform(params)
            M = Tr @ np.linalg.inv(Ta)
            parts = parts_from_npz(os.path.join(cdir, "parts_astra_V.npz"), col, M)
            kit = None; info = json.load(open(os.path.join(cdir, "build_astra.json")))
        else:
            kit = K.Kit(A, cid, meta["family"], "BODY_" + cid, meta["rgb"])
            parts, info = fn(kit)
            kit.cleanup()
            info["clean"] = {}
            for nm, o in parts.items():
                bad, dv = L.clean(o)
                info["clean"][nm] = dict(non_manifold_edges_after_weld=bad, volume_change_mm3=round(dv, 3))
                if bad:
                    L.log(f"{cid} {nm}: {bad} non-manifold edges after the 0.03 mm weld")
            info.update(vents=kit.vents, notes=kit.notes, family=meta["family"], name=meta["name"], csg_failures=list(L.FAILED))
            jdump(os.path.join(cdir, f"build_{a.variant}.json"), info)
            save_parts_npz(os.path.join(cdir, f"parts_{a.variant}_V.npz"), parts)
        orient = {nm: np.array(info["print_orient"][nm]) for nm in parts}
        prow, plastic_g, total_g = CK.part_report(parts, orient)
        res = dict(concept=cid, name=meta["name"], family=meta["family"], variant=a.variant, parts=prow, plastic_g=plastic_g,
                   mass_common_basis_g=total_g, mass_note="PETG 1.27 g/cm3; every wall <= 3.2 mm prints solid with 4 perimeters / 4+4 skins, so mass = volume x 1.27 + 11.44 g hardware; mounts (4 plate keepers) not modelled, ESTIMATE +6 g",
                   lens=A["lens"], vents=info.get("vents"), notes=info.get("notes"))
        if not a.no_checks:
            Sb, lab, pnames = CK.body_samples(parts)
            res["camera"] = CK.camera_check(Sb, A, meta["family"])
            res["camera_from_barrel_front"] = CK.camera_check(Sb, A, meta["family"], apex=A["barrel_apex"])
            res["arches"] = CK.arch_check(Sb, A, objs)
            res["static"] = CK.static_check(Sb, objs)
            stopP, _, _ = CK.cls_cloud(objs, ("hard", "tyre", "tub", "mount", "fragile"))
            frag, flab, fnames = CK.cls_cloud(objs, ("fragile",))
            stop = np.vstack([Sb, stopP])
            res["sweep_smoke"] = CK.run_sweep(CK.SMOKE, stop, frag, fnames, flab)
            if cid in full:
                res["sweep_full64"] = CK.run_sweep(CK.full64(), stop, frag, fnames, flab)
            L.log(cid, a.variant, "camera", res["camera"], "arches", {k: v for k, v in res["arches"].items() if k != "at"},
                  "sweep", res["sweep_smoke"]["failed"], "/", res["sweep_smoke"]["cases"], res["sweep_smoke"]["worst"])
        # exports
        if a.variant in ("astra", "fable"):
            sdir = os.path.join(cdir, "stl" if a.variant == "astra" else "stl_fable"); os.makedirs(sdir, exist_ok=True)
            allV = []; allT = []; off = 0
            for nm, o in parts.items():
                V, T = L.mesh_arrays(o)
                allV.append(V); allT.append(T + off); off += len(V)
                R = orient[nm]
                P = V @ R.T; P = P - P.min(0)
                L.write_stl(os.path.join(sdir, f"{cid}_{nm}.stl"), P, T)
            L.write_stl(os.path.join(cdir, f"{cid}_on_car_mm{'' if a.variant == 'astra' else '_' + a.variant}.stl"), np.vstack(allV), np.vstack(allT))
        res["elapsed_s"] = round(time.time() - t1, 1)
        res["csg_failures"] = list(L.FAILED)
        jdump(os.path.join(cdir, f"checks_{a.variant}.json"), res)
        if a.variant == "astra" and (a.render or a.preview or cid in expl):
            placed = RR.place(parts, kit, info)
            RR.export_glb(placed, os.path.join(cdir, f"{cid}_on_car.glb"))
            if a.render or a.preview:
                RR.render_set(cid, cdir, placed, A, meta, a.renders.split(","), samples=a.samples, preview=a.preview)
            if cid in expl:
                RR.render_exploded(cid, cdir, placed, info, samples=a.samples)
            RR.unplace(placed)
        for o in list(col.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        L.log(f"{cid} {a.variant} done in {time.time()-t1:.0f} s")
    L.log(f"all done in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
