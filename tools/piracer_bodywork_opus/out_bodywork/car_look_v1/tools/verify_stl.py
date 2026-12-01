"""Read every exported STL back as a FILE and check it: non-empty, watertight (every welded edge used by exactly two triangles with
opposite orientation), positive volume, size vs the 180 mm bed (print STLs), volume vs the build. Plain python3 + numpy.
  python3 tools/verify_stl.py [concept ...]      (from out_bodywork/car_look_v1)"""
import os, sys, json, struct
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.dirname(HERE)


def read_stl(path):
    with open(path, "rb") as f:
        data = f.read()
    n = struct.unpack("<I", data[80:84])[0]
    assert len(data) == 84 + 50 * n, f"size mismatch {path}"
    rec = np.frombuffer(data[84:], dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("x", "<u2")], count=n)
    return rec["v"].astype(np.float64)


def check(path, bed=True):
    tri = read_stl(path)
    if len(tri) == 0:
        return dict(file=os.path.basename(path), triangles=0, ok=False, why="empty")
    P = tri.reshape(-1, 3)
    key = np.round(P / 1e-3).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    F = inv.reshape(-1, 3)
    degenerate = int(((F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])).sum())
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    und = np.sort(E, axis=1)
    _, cnt = np.unique(und, axis=0, return_counts=True)
    bad = int((cnt != 2).sum())
    # orientation: each directed edge once
    _, dcnt = np.unique(E, axis=0, return_counts=True)
    flips = int((dcnt > 1).sum())
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    vol = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)
    dims = (P.max(0) - P.min(0))
    r = dict(file=os.path.basename(path), triangles=int(len(tri)), non_manifold_edges=bad, orientation_conflicts=flips, degenerate=degenerate,
             volume_cm3=round(vol / 1000, 2), dims_mm=[round(float(d), 1) for d in dims])
    r["watertight"] = bad == 0 and flips == 0
    r["fits_180"] = bool((dims <= 180.0 + 1e-6).all()) if bed else None
    r["on_bed"] = bool(abs(P[:, 2].min()) < 1e-3) if bed else None
    r["ok"] = bool(r["watertight"] and vol > 0 and (not bed or (r["fits_180"] and r["on_bed"])))
    return r


def main():
    ids = sys.argv[1:] or sorted(d for d in os.listdir(OUT) if os.path.isdir(os.path.join(OUT, d)) and d[0] in "CH" and len(d) <= 3)
    summary = {}
    allok = True
    for cid in ids:
        cdir = os.path.join(OUT, cid)
        rows = []
        built = {}
        cj = os.path.join(cdir, "checks_astra.json")
        if os.path.exists(cj):
            built = {k: v["volume_cm3"] for k, v in json.load(open(cj))["parts"].items()}
        for sub, bed in (("stl", True), ("stl_fable", True)):
            sd = os.path.join(cdir, sub)
            if not os.path.isdir(sd):
                continue
            for fn in sorted(os.listdir(sd)):
                if fn.endswith(".stl"):
                    r = check(os.path.join(sd, fn), bed)
                    pn = fn[len(cid) + 1:-4]
                    if sub == "stl" and pn in built:
                        r["build_volume_cm3"] = built[pn]; r["volume_match"] = abs(r["volume_cm3"] - built[pn]) < 0.05 + 0.002 * built[pn]
                        r["ok"] = r["ok"] and r["volume_match"]
                    r["set"] = sub
                    rows.append(r)
        for fn in sorted(os.listdir(cdir)):
            if fn.endswith(".stl") and "on_car" in fn:
                r = check(os.path.join(cdir, fn), bed=False); r["set"] = "on_car"; rows.append(r)
        ok = all(r["ok"] for r in rows) and len(rows) > 0
        allok &= ok
        summary[cid] = dict(ok=ok, files=rows)
        for r in rows:
            print(f"{cid:3s} {r['set']:9s} {r['file']:32s} tris {r['triangles']:6d} watertight {r['watertight']!s:5s} vol {r['volume_cm3']:8.2f} cm3 dims {r['dims_mm']} "
                  f"fits {r.get('fits_180')} bed {r.get('on_bed')} vmatch {r.get('volume_match')} -> {'OK' if r['ok'] else 'FAIL'}")
    json.dump(summary, open(os.path.join(OUT, "verify_stl.json"), "w"), indent=1)
    n = sum(len(v["files"]) for v in summary.values())
    print(f"VERIFY_STL: {len(summary)} concepts, {n} files, all ok = {allok}")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
