"""Re-render saved concept parts (parts_astra_V.npz) without rebuilding. From the workspace root:
  ./run_blender.sh out_bodywork/car_look_v1/tools/rerender.py model/out/piracer_merged.blend -- --concepts C1 [--views front34,side] [--preview] [--exploded] [--samples 48]"""
import sys, os, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import bpy
import carlib as L, kit as K, concepts as CC, render as RR
import build as B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concepts", default="all"); ap.add_argument("--views", default="front34,side,rear34,front,pov")
    ap.add_argument("--preview", action="store_true"); ap.add_argument("--exploded", action="store_true"); ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--glb", action="store_true")
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    params = json.load(open(os.path.join(B.ROOT, "model/out/piracer_params.yaml")))
    objs = L.extract_car(spacing=6.0)
    A = K.anchors(objs, params)
    ids = list(CC.CONCEPTS) if a.concepts == "all" else a.concepts.split(",")
    for cid in ids:
        fn, meta = CC.CONCEPTS[cid]
        cdir = os.path.join(B.OUT, cid)
        kit = K.Kit(A, cid, meta["family"], "BODY_" + cid, meta["rgb"])      # creates the materials
        col = L.get_col("BODY_" + cid)
        parts = B.parts_from_npz(os.path.join(cdir, "parts_astra_V.npz"), col)
        info = json.load(open(os.path.join(cdir, "build_astra.json")))
        placed = RR.place(parts, kit, info)
        if a.glb:
            RR.export_glb(placed, os.path.join(cdir, f"{cid}_on_car.glb"))
        if a.views:
            RR.render_set(cid, cdir, placed, A, meta, a.views.split(","), samples=a.samples, preview=a.preview)
        if a.exploded:
            RR.render_exploded(cid, cdir, placed, info, samples=a.samples)
        RR.unplace(placed)
        for o in list(col.objects):
            bpy.data.objects.remove(o, do_unlink=True)


if __name__ == "__main__":
    main()
