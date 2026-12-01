"""Verify the exported STLs without Blender: size, triangles, watertightness, volume, bbox vs the 180 mm bed, mass, agreement with checks.json.
Usage: python3 verify_exports.py  (writes verify_exports.log next to it)."""
import os, sys, json, struct
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = sys.argv[1] if len(sys.argv) > 1 else HERE      # pass out_bodywork/merged_v1 to verify that package
VARIANTS = {"astra": ROOT, "fable": os.path.join(ROOT, "variant_fable"), "roll4": os.path.join(ROOT, "variant_roll4")}
DENS = {"PETG": 1.27, "TPU": 1.21}
BED = 180.0
out = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)


def read_stl(path):
    data = open(path, "rb").read()
    if len(data) < 84:
        return None, "file shorter than a binary STL header (84 bytes)"
    n = struct.unpack("<I", data[80:84])[0]
    if len(data) != 84 + 50 * n:
        return None, f"size {len(data)} != 84 + 50 * {n}"
    rec = np.frombuffer(data[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return rec["v"].astype(np.float64), None


def analyse(P):
    """P: (n,3,3) triangles. Returns dict with bbox, volume, watertight test (every edge used exactly twice, opposite directions)."""
    n = len(P)
    bb0, bb1 = P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)
    vol = np.einsum("ij,ij->i", P[:, 0], np.cross(P[:, 1], P[:, 2])).sum() / 6.0
    # weld vertices on a 1e-3 mm grid, count directed edges
    V = P.reshape(-1, 3)
    key = np.round(V / 1e-3).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1).reshape(n, 3)
    e = np.concatenate([inv[:, [0, 1]], inv[:, [1, 2]], inv[:, [2, 0]]])
    directed = set(map(tuple, e))
    und = {}
    for a, b in map(tuple, e):
        k = (min(a, b), max(a, b)); und[k] = und.get(k, 0) + 1
    bad_count = sum(1 for k, c in und.items() if c != 2)
    bad_orient = sum(1 for (a, b) in directed if (b, a) not in directed)
    degenerate = int((np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) < 1e-9).sum())
    return dict(triangles=n, bbox_min=bb0.round(2).tolist(), bbox_max=bb1.round(2).tolist(), size=(bb1 - bb0).round(2).tolist(),
                volume_cm3=round(vol / 1000, 3), edges_not_shared_twice=bad_count, edges_without_opposite=bad_orient, degenerate=degenerate,
                watertight=(bad_count == 0 and bad_orient == 0))


# ---- common-basis print mass (the cross-review's method: 0.4 line, 4 perimeters, 0.2 layers, 4+4 skins, 20 % infill, PETG 1.27,
# + 11.44 g hardware), re-implemented in numpy: voxel raster by ray parity at 0.4 mm, core = voxels > 1.6 mm from the surface laterally
# and > 0.8 mm vertically, material fraction = 1 - 0.8 * core fraction. Agrees with review/mass_common.json to ~0.5 g per part.
HARDWARE_G = 11.44
COMMON = dict(line=0.4, perimeters=4, layer=0.2, skins=4, infill=0.20, step=0.4)


def voxelise(P, h):
    V = P.reshape(-1, 3); lo = V.min(0); hi = V.max(0)
    xs = np.arange(lo[0] + h / 2, hi[0], h); ys = np.arange(lo[1] + h / 2, hi[1], h); zs = np.arange(lo[2] + h / 2, hi[2], h)
    occ = np.zeros((len(xs), len(ys), len(zs)), bool)
    A, B, Cc = P[:, 0], P[:, 1], P[:, 2]
    # vertical rays through each (x,y): 2D point-in-triangle on the xy projection, z at the hit
    e1 = B - A; e2 = Cc - A
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    keep = np.abs(det) > 1e-12
    A, e1, e2, det = A[keep], e1[keep], e2[keep], det[keep]
    tri_bb0 = np.minimum(np.minimum(P[keep, 0, :2], P[keep, 1, :2]), P[keep, 2, :2]); tri_bb1 = np.maximum(np.maximum(P[keep, 0, :2], P[keep, 1, :2]), P[keep, 2, :2])
    for ix, x in enumerate(xs):
        sel = (tri_bb0[:, 0] <= x) & (tri_bb1[:, 0] >= x)
        if not sel.any():
            continue
        a_, e1_, e2_, det_ = A[sel], e1[sel], e2[sel], det[sel]
        bb0y, bb1y = tri_bb0[sel, 1], tri_bb1[sel, 1]
        for iy, y in enumerate(ys):
            m = (bb0y <= y) & (bb1y >= y)
            if not m.any():
                continue
            dx = x - a_[m, 0]; dy = y - a_[m, 1]
            u = (dx * e2_[m, 1] - dy * e2_[m, 0]) / det_[m]
            w = (e1_[m, 0] * dy - e1_[m, 1] * dx) / det_[m]
            inside = (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1 + 1e-9)
            if not inside.any():
                continue
            z = a_[m, 2][inside] + u[inside] * e1_[m, 2][inside] + w[inside] * e2_[m, 2][inside]
            z = np.sort(z)
            # merge near-duplicate hits (shared edges) by parity of distinct values
            zu = z[np.concatenate([[True], np.diff(z) > 1e-6])]
            if len(zu) % 2:
                continue
            for z0, z1 in zip(zu[::2], zu[1::2]):
                occ[ix, iy] |= (zs >= z0) & (zs <= z1)
    return occ


def shift_and(dst, src, d):
    dx, dy, dz = d
    out = np.ones_like(src)
    sl_src = []; sl_dst = []
    for dd, n in zip(d, src.shape):
        if abs(dd) >= n:
            return np.zeros_like(src)
        if dd >= 0:
            sl_src.append(slice(dd, n)); sl_dst.append(slice(0, n - dd))
        else:
            sl_src.append(slice(0, n + dd)); sl_dst.append(slice(-dd, n))
    out[:] = False
    out[tuple(sl_dst)] = src[tuple(sl_src)]
    return dst & out


def common_mass(P, density=1.27):
    h = COMMON["step"]
    occ = voxelise(P, h)
    core = occ.copy()
    r = COMMON["line"] * COMMON["perimeters"]; n = int(np.ceil(r / h))
    for dx in range(-n, n + 1):
        for dy in range(-n, n + 1):
            if np.hypot(dx, dy) * h <= r + 1e-6:
                core = shift_and(core, occ, (dx, dy, 0))
    nz = int(np.ceil(COMMON["skins"] * COMMON["layer"] / h))
    for dz in range(-nz, nz + 1):
        core = shift_and(core, occ, (0, 0, dz))
    cnt = int(occ.sum()); cc = int(core.sum())
    frac = 1 - (1 - COMMON["infill"]) * (cc / cnt if cnt else 0)
    return frac


def orientation(P):
    """Bed-contact area (faces within 0.05 mm of z = 0 with normal -z) and the largest axis-aligned face area, to judge the print orientation."""
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); area = 0.5 * np.linalg.norm(n, axis=1); nn = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    zc = P[:, :, 2].max(1)
    bed = area[(nn[:, 2] < -0.99) & (zc < 0.05)].sum()
    fp = (P[:, :, 0].max() - P[:, :, 0].min()) * (P[:, :, 1].max() - P[:, :, 1].min())
    dirs = {"-z": nn[:, 2] < -0.99, "+z": nn[:, 2] > 0.99, "-x": nn[:, 0] < -0.99, "+x": nn[:, 0] > 0.99, "-y": nn[:, 1] < -0.99, "+y": nn[:, 1] > 0.99}
    per = {k: round(float(area[m].sum()), 0) for k, m in dirs.items()}
    return dict(bed_area_mm2=round(float(bed), 0), footprint_mm2=round(float(fp), 0), bed_fraction=round(float(bed / fp), 3), axis_face_areas=per,
                lowest_z=round(float(P[:, :, 2].min()), 3))


ok_all = True
common_total = 0.0
for v, d in VARIANTS.items():
    cj = os.path.join(d, "checks.json")
    if not os.path.exists(cj):
        say(f"== {v}: no checks.json"); continue
    R = json.load(open(cj))
    say(f"== {v} ({d})")
    for nm, info in R["parts"].items():
        path = os.path.join(d, "stl", nm + ".stl")
        size = os.path.getsize(path) if os.path.exists(path) else -1
        P, err = read_stl(path) if size > 0 else (None, "missing")
        if P is None or len(P) == 0:
            say(f"  {nm}: FAIL {err or 'zero triangles'} ({size} bytes)"); ok_all = False; continue
        A = analyse(P)
        mat = "TPU" if info["material"].startswith("TPU") else "PETG"
        fill = info.get("infill_factor", 1.0)
        mass = A["volume_cm3"] * DENS[mat] * fill
        fits = all(s <= BED for s in A["size"])
        dv = abs(A["volume_cm3"] - info["volume_cm3"]); dm = abs(mass - info["mass_g"])
        agree = dv < 0.05 and dm < 0.15 and all(abs(a - b) < 0.2 for a, b in zip(A["size"], info["size_mm"]))
        O = orientation(P)
        orient_ok = O["bed_fraction"] >= 0.08 and abs(O["lowest_z"]) < 0.01
        frac = common_mass(P)
        cm = A["volume_cm3"] * 1.27 * frac
        common_total += cm
        flag = "OK" if (A["watertight"] and fits and agree and orient_ok) else "CHECK"
        if not (fits and agree and A["watertight"] and orient_ok):
            ok_all = False
        say(f"  {nm}: {size} bytes, {A['triangles']} tris, size {A['size']} mm (fits 180: {fits}), volume {A['volume_cm3']} cm3 "
            f"(checks.json {info['volume_cm3']}), mass {mass:.1f} g at {mat} {DENS[mat]} x {fill} (checks.json {info['mass_g']}); "
            f"COMMON BASIS {cm:.1f} g (PETG, 4 perimeters, 4+4 skins, 20 % infill: material fraction {frac:.3f}); "
            f"watertight {A['watertight']} (edges not shared twice {A['edges_not_shared_twice']}, unpaired directed {A['edges_without_opposite']}, "
            f"degenerate {A['degenerate']}); orientation: bed contact {O['bed_area_mm2']} mm2 = {O['bed_fraction']} of the footprint, "
            f"lowest z {O['lowest_z']}, axis-face areas {O['axis_face_areas']} -> {flag}")
    say(f"  COMMON-BASIS MASS {v}: printed {common_total:.1f} g + hardware {HARDWARE_G} g = {common_total + HARDWARE_G:.1f} g")
    common_total = 0.0
    path = os.path.join(d, "bodywork_on_car_mm.stl")
    size = os.path.getsize(path) if os.path.exists(path) else -1
    P, err = read_stl(path) if size > 0 else (None, "missing")
    if P is None or len(P) == 0:
        say(f"  on-car STL: FAIL {err or 'zero triangles'}"); ok_all = False
    else:
        bb0, bb1 = P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)
        say(f"  bodywork_on_car_mm.stl: {size} bytes, {len(P)} tris, bbox {bb0.round(1).tolist()} -> {bb1.round(1).tolist()} mm (vehicle frame; "
            f"expect x ~-35..255, |y| <= 86, z 0..~170)")
    for g in ("bodywork_only.glb", "bodywork_assembly.glb"):
        gp = os.path.join(d, g)
        say(f"  {g}: {os.path.getsize(gp) if os.path.exists(gp) else 'missing'} bytes")
say("RESULT:", "all parts present, watertight-or-flagged, within 180 mm and agreeing with checks.json" if ok_all else "PROBLEMS FOUND (see FAIL/CHECK lines)")
open(os.path.join(ROOT, "verify_exports.log"), "w").write("\n".join(out) + "\n")
