"""Print the README tables (markdown) from the checks JSONs. python3 tools/print_tables.py [ids...]"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.dirname(HERE)


def ld(c, v):
    p = os.path.join(OUT, c, f"checks_{v}.json")
    return json.load(open(p)) if os.path.exists(p) else None


import numpy as np


def underside_gap(c, z=76.0, plate_half=53.75, x0=20.0, x1=129.0, step=1.0):
    """ESTIMATE: free area at height z between the plate edge and the body's inner side wall, both sides, over the plate's length
    (the open underside is the low intake path). From the saved meshes, by slicing triangles with the plane z."""
    p = os.path.join(OUT, c, "parts_astra_V.npz")
    if not os.path.exists(p):
        return None
    zf = np.load(p, allow_pickle=True)
    segs = []
    for k in zf.files:
        if k.endswith("__V") and "BUMPER" not in k:
            V = zf[k]; T = zf[k[:-3] + "__T"]
            tri = V[T]; d = tri[:, :, 2] - z
            cross = (d.min(1) < 0) & (d.max(1) > 0)
            for t, dd in zip(tri[cross], d[cross]):
                pts = []
                for i, j in ((0, 1), (1, 2), (2, 0)):
                    if dd[i] * dd[j] < 0:
                        s = dd[i] / (dd[i] - dd[j]); pts.append(t[i] + s * (t[j] - t[i]))
                if len(pts) == 2:
                    segs.append(pts)
    S = np.array(segs)
    area = 0.0
    for x in np.arange(x0, x1, step):
        for sgn in (1, -1):
            m = (np.minimum(S[:, 0, 0], S[:, 1, 0]) <= x) & (np.maximum(S[:, 0, 0], S[:, 1, 0]) >= x)
            ys = []
            for a, b in S[m]:
                if abs(b[0] - a[0]) < 1e-9:
                    continue
                y = a[1] + (x - a[0]) / (b[0] - a[0]) * (b[1] - a[1])
                if sgn * y > plate_half:
                    ys.append(sgn * y)
            if ys:
                area += (min(ys) - plate_half) * step
    return round(area / 100, 1)


ids = sys.argv[1:] or ["C1", "C2", "C3", "H1", "H2", "H3"]
print("| id | family | mass g (plastic + 11.44) | parts | camera (astra) | camera from barrel front | arch: strict tyre / swept susp. mm (astra, roll4, fable) | smoke sweep passed (astra, roll4, fable) | worst case (astra) | intake / exhaust cm2 |")
print("|---|---|---|---|---|---|---|---|---|---|")
for c in ids:
    a = ld(c, "astra")
    if not a:
        continue
    cam = a["camera"]; cb = a["camera_from_barrel_front"]
    ct = (f"band {cam['hood_band_deg']} deg, clear above {cam['margin_outside_band_deg']}" if a["family"] == "H" else f"margin {cam['min_margin_deg_all']} deg")
    cbt = (f"band {cb['hood_band_deg']}, {cb['margin_outside_band_deg']}" if a["family"] == "H" else f"{cb['min_margin_deg_all']}")
    ar = []; sw = []
    for v in ("astra", "roll4", "fable"):
        r = ld(c, v)
        if r and "arches" in r:
            ar.append(f"{r['arches']['strict_tyre_min_mm']}/{r['arches']['suspension_swept_min_mm']}")
            s = r["sweep_smoke"]; sw.append(f"{s['cases'] - s['failed']}/{s['cases']}")
        else:
            ar.append("-"); sw.append("-")
    vi = a.get("vents") or {}
    ia = sum(v[0] for v in vi.values() if v[1] == "intake") / 100; ea = sum(v[0] for v in vi.values() if v[1] == "exhaust") / 100
    print(f"| {c} | {a['family']} | {a['mass_common_basis_g']} ({a['plastic_g']}) | {len(a['parts'])} | {ct} | {cbt} | {', '.join(ar)} | {', '.join(sw)} | {a['sweep_smoke']['worst']} | {ia:.1f} / {ea:.1f} |")
print()
print("| id | part | mass g | print dims mm | fits 180 | closed | overhang > 55 deg cm2 |")
print("|---|---|---|---|---|---|---|")
for c in ids:
    a = ld(c, "astra")
    if not a:
        continue
    for nm, p in a["parts"].items():
        print(f"| {c} | {nm} | {p['mass_g']} | {' x '.join(str(v) for v in p['print_dims_mm'])} | {p['fits_180']} | {p['manifold']} | {p.get('overhang_gt55_cm2', '-')} |")
print()
print("| id | static min clearance mm: fragile / cables / PiMount / hard / tyre (astra) | failed sweep cases (any variant) |")
print("|---|---|---|")
for c in ids:
    a = ld(c, "astra")
    if not a:
        continue
    s = a["static"]
    fails = []
    for v in ("astra", "roll4", "fable"):
        r = ld(c, v)
        if r and "sweep_smoke" in r:
            fails += [f"{v}: {x}" for x in r["sweep_smoke"]["failed_cases"]]
            if "sweep_full64" in r:
                fails += [f"{v} (64): {x}" for x in r["sweep_full64"]["failed_cases"]]
    print(f"| {c} | {s['fragile']['min_mm']} ({s['fragile']['object']}) / {s['cable']['min_mm']} / {s['mount']['min_mm']} / {s['hard']['min_mm']} / {s['tyre']['min_mm']} | {'; '.join(fails) or 'none'} |")
for c in ids:
    a = ld(c, "astra")
    if a:
        print(c, "vents:", {k: (round(v[0] / 100, 1), v[1]) for k, v in (a.get("vents") or {}).items()}, "| underside gap at z 76 (ESTIMATE, low intake):", underside_gap(c), "cm2")
        for v in ("astra", "roll4", "fable"):
            r = ld(c, v)
            if r and "sweep_full64" in r:
                s = r["sweep_full64"]; print(c, v, "full64:", s["cases"] - s["failed"], "/", s["cases"], s["worst"])
