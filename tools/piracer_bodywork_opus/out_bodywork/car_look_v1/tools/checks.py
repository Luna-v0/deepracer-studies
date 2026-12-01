"""Light checks for a concept body on one car variant (Blender side, numpy + mathutils KD-trees). mm, V frame.
keep-outs (static clearances by class), camera cone (C: min margin; H: hood band + margin outside the band), strict tyre envelope and
swept suspension parts at the arches, impactor sweep (smoke set or the 64-case set), part sizes, mass on the common basis."""
import math
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
import carlib as L
import kit as K

PETG = 1.27e-3          # g/mm3
HARDWARE_G = 11.44      # common basis
DEFLECTION = 1.0        # mm, assumed hull deflection credited against the clearance (ESTIMATE, as styled_v1's 1 mm hull)
BED = 180.0


def kd(P):
    t = KDTree(len(P))
    for i, p in enumerate(P):
        t.insert(p.tolist(), i)
    t.balance()
    return t


def nearest_min(tree, Q, names=None, lbl=None):
    best = (np.inf, None, None)
    for q in Q:
        co, i, d = tree.find(q.tolist())
        if d < best[0]:
            best = (d, i, q)
    out = dict(min_mm=round(float(best[0]), 2), at=[round(float(v), 1) for v in best[2]] if best[2] is not None else None)
    if names is not None and best[1] is not None:
        out["object"] = names[lbl[best[1]]]
    return out


def body_samples(parts, spacing=1.2, seed=5):
    rng = np.random.default_rng(seed)
    S = []; lab = []
    for i, (nm, o) in enumerate(parts.items()):
        V, T = L.mesh_arrays(o)
        s = L.sample_tris(V, T, spacing, rng)
        S.append(s); lab.append(np.full(len(s), i))
    return np.vstack(S), np.concatenate(lab), list(parts.keys())


def cls_cloud(objs, classes, exclude=()):
    P = []; lab = []; names = []
    for n, o in objs.items():
        if o["cls"] in classes and not n.startswith(exclude):
            P.append(o["S"]); lab.append(np.full(len(o["S"]), len(names))); names.append(n)
    return np.vstack(P), np.concatenate(lab), names


# ------------------------------------------------------------------------------------------------------------- camera
def camera_check(Sb, A, family, apex=None):
    d, r, u = L.cam_frame(A)
    apex = np.array(apex if apex is not None else A["lens"])
    q = Sb - apex; a = q @ d; rr = q @ r; uu = q @ u
    ah = a > 0.5
    hh = np.degrees(np.arctan2(np.abs(rr[ah]), a[ah])); vv = np.degrees(np.arctan2(uu[ah], a[ah]))
    out = {}
    m_all = np.maximum(hh - K.FOV_H / 2, np.abs(vv) - K.FOV_V / 2)
    out["min_margin_deg_all"] = round(float(m_all.min()), 2) if len(m_all) else None
    if family == "H":
        inimg = (hh <= K.FOV_H / 2) & (np.abs(vv) <= K.FOV_V / 2)
        band = float((vv[inimg] + K.FOV_V / 2).max()) if inimg.any() else 0.0
        out["hood_band_deg"] = round(max(0.0, band), 2)
        # band at the image centre column (|h| < 3 deg) and at the edges (55..60 deg)
        cen = inimg & (hh < 3); edg = inimg & (hh > 55)
        out["hood_band_centre_deg"] = round(float((vv[cen] + 40).max()), 2) if cen.any() else 0.0
        out["hood_band_edge_deg"] = round(float((vv[edg] + 40).max()), 2) if edg.any() else 0.0
        above = vv > -(K.FOV_V / 2 - K.H_BAND_DEG)
        m_out = np.maximum(hh[above] - K.FOV_H / 2, vv[above] - K.FOV_V / 2)
        out["margin_outside_band_deg"] = round(float(m_out.min()), 2) if above.any() else None
        out["pass"] = bool(out["hood_band_deg"] <= K.H_BAND_DEG + 1e-6 and (out["margin_outside_band_deg"] is None or out["margin_outside_band_deg"] >= K.FOV_MARGIN - 0.05))
    else:
        out["pass"] = bool(out["min_margin_deg_all"] is None or out["min_margin_deg_all"] >= K.FOV_MARGIN - 0.05)
    return out


# ------------------------------------------------------------------------------------------------------------- sweep
def basis(n):
    n = np.asarray(n, float); n = n / np.linalg.norm(n)
    seed = np.array([0, 0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(n, seed); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    return n, e1, e2


def sweep_case(kind, n, stop, frag, frag_tree, axis=None, R=20.0, r_edge=7.5, half_len=30.0, step=4.0, frag_names=None, frag_lab=None):
    n, e1, e2 = basis(n)
    h_stop = stop @ n
    if kind == "wall":
        contact = float(h_stop.max())
        hf = frag @ n
        i = int(hf.argmax())
        return dict(raw_mm=round(contact - float(hf[i]), 2), object=frag_names[frag_lab[i]] if frag_names else None)
    if kind == "sphere":
        a_, w_ = e1, e2; rad = R
    else:
        a_ = np.asarray(axis, float); a_ = a_ - (a_ @ n) * n; a_ /= np.linalg.norm(a_); w_ = np.cross(n, a_); rad = r_edge
    pa = stop @ a_; pw = stop @ w_
    t2 = KDTree(len(stop))
    for i in range(len(stop)):
        t2.insert((float(pa[i]), float(pw[i]), 0.0), i)
    t2.balance()
    fa = frag @ a_; fw = frag @ w_
    pad = rad + 6.0
    g_a = np.arange(fa.min() - pad, fa.max() + pad + 1e-6, step); g_w = np.arange(fw.min() - pad, fw.max() + pad + 1e-6, step)
    best = dict(raw_mm=np.inf)
    qrad = rad if kind == "sphere" else math.hypot(half_len, rad)
    for ga in g_a:
        for gw in g_w:
            hits = t2.find_range((float(ga), float(gw), 0.0), qrad)
            if not hits:
                continue
            idx = np.fromiter((h[1] for h in hits), int, len(hits))
            if kind == "sphere":
                rho2 = (pa[idx] - ga) ** 2 + (pw[idx] - gw) ** 2
                ok = rho2 < rad * rad
                if not ok.any():
                    continue
                hc = float((h_stop[idx][ok] + np.sqrt(rad * rad - rho2[ok])).max())
                c = ga * a_ + gw * w_ + hc * n
                co, j, dist = frag_tree.find(c.tolist())
                raw = dist - rad
                obj = frag_names[frag_lab[j]] if frag_names else None
            else:
                da = pa[idx] - ga; dw = pw[idx] - gw
                ok = (np.abs(da) <= half_len) & (np.abs(dw) < rad)
                if not ok.any():
                    continue
                hc = float((h_stop[idx][ok] + np.sqrt(rad * rad - dw[ok] ** 2)).max())
                c = ga * a_ + gw * w_ + hc * n
                near = frag_tree.find_range(c.tolist(), half_len + rad + 25.0)
                if not near:
                    raw = 99.0; obj = None
                else:
                    jj = np.fromiter((h[1] for h in near), int, len(near))
                    F = frag[jj] - c
                    s = np.clip(F @ a_, -half_len, half_len)
                    dd = np.linalg.norm(F - np.outer(s, a_), axis=1) - rad
                    k = int(dd.argmin()); raw = float(dd[k]); obj = frag_names[frag_lab[jj[k]]] if frag_names else None
            if raw < best["raw_mm"]:
                best = dict(raw_mm=round(raw, 2), object=obj, centre=[round(float(v), 1) for v in c])
    if best["raw_mm"] == np.inf:
        best = dict(raw_mm=None, object=None)
    return best


SMOKE = [
    ("wall", "front_0", (1, 0, 0), None), ("wall", "front_30", (math.cos(math.radians(30)), 0, math.sin(math.radians(30))), None),
    ("wall", "left", (0, 1, 0), None), ("wall", "right", (0, -1, 0), None), ("wall", "rear", (-1, 0, 0), None),
    ("sphere", "front", (1, 0, 0), None), ("sphere", "left", (0, 1, 0), None), ("sphere", "right", (0, -1, 0), None),
    ("sphere", "rear", (-1, 0, 0), None), ("sphere", "roof", (0, 0, 1), None),
    ("edge", "front_horizontal", (1, 0, 0), (0, 1, 0)), ("edge", "front_vertical", (1, 0, 0), (0, 0, 1)),
    ("edge", "roof_along_x", (0, 0, 1), (1, 0, 0)), ("edge", "roof_across", (0, 0, 1), (0, 1, 0)),
]


def full64():
    s45 = math.sqrt(0.5); c20, s20 = math.cos(math.radians(20)), math.sin(math.radians(20)); c30, s30 = math.cos(math.radians(30)), math.sin(math.radians(30))
    dirs = [("front", (1, 0, 0)), ("rear", (-1, 0, 0)), ("left", (0, 1, 0)), ("right", (0, -1, 0)), ("roof", (0, 0, 1)),
            ("front_left_45", (s45, s45, 0)), ("front_right_45", (s45, -s45, 0)), ("rear_left_45", (-s45, s45, 0)), ("rear_right_45", (-s45, -s45, 0)),
            ("roof_front_45", (s45, 0, s45)), ("roof_rear_45", (-s45, 0, s45)), ("roof_left_45", (0, s45, s45)), ("roof_right_45", (0, -s45, s45)),
            ("front_down20", (c20, 0, s20)), ("front_down30", (c30, 0, s30)), ("rear_down30", (-c30, 0, s30))]
    out = []
    for nm, n in dirs:
        nn = np.array(n, float); nn /= np.linalg.norm(nn)
        _, e1, e2 = basis(nn)
        out += [("wall", nm, n, None), ("sphere", nm, n, None), ("edge", nm + "_e1", n, tuple(e1)), ("edge", nm + "_e2", n, tuple(e2))]
    return out


def run_sweep(cases, stop, frag, frag_names, frag_lab):
    tree = kd(frag)
    rows = []
    for kind, nm, n, ax in cases:
        res = sweep_case(kind, n, stop, frag, tree, axis=ax, frag_names=frag_names, frag_lab=frag_lab)
        nz = np.asarray(n, float) / np.linalg.norm(n)
        req = 10.0 if nz[2] >= 0.7 else 5.0
        raw = res.get("raw_mm")
        eff = None if raw is None else round(raw - DEFLECTION, 2)
        rows.append(dict(kind=kind, dir=nm, n=[round(float(v), 3) for v in nz], req_mm=req, raw_mm=raw, eff_mm=eff,
                         passed=bool(eff is not None and eff >= req), object=res.get("object"), centre=res.get("centre")))
    failed = [r for r in rows if not r["passed"]]
    worst = min(rows, key=lambda r: (r["eff_mm"] if r["eff_mm"] is not None else 1e9) - r["req_mm"])
    return dict(cases=len(rows), failed=len(failed), failed_cases=[f"{r['kind']} {r['dir']} {r['eff_mm']}/{r['req_mm']} ({r['object']})" for r in failed],
                worst=f"{worst['kind']} {worst['dir']}: eff {worst['eff_mm']} vs {worst['req_mm']} ({worst['object']})", rows=rows,
                note=f"effective = raw clearance from the impactor (stopped by body or car) to the nearest fragile sample - {DEFLECTION} mm assumed hull deflection; roof-ish (n_z >= 0.7) needs 10, the rest 5")


# ------------------------------------------------------------------------------------------------------------- arches
def arch_check(Sb, A, objs):
    poses = K.tyre_poses(A)
    sdf, who = K.tyre_sdf(Sb, A, poses)
    i = int(sdf.argmin())
    out = dict(strict_tyre_min_mm=round(float(sdf[i]), 2), wheel=str(who[i]), at=[round(float(v), 1) for v in Sb[i]],
               screen=f"{K.LOCK_DEG:.0f} deg lock, +{K.BUMP:.0f}/-{K.DROOP:.0f} mm, tyres +{K.TYRE_WIDEN} mm per side, need >= {K.ARCH_MARGIN}")
    # suspension parts that move with the wheel (vertical travel; front hub parts also steered) as clouds
    mov = []
    for n, o in objs.items():
        if n.startswith(("Hub_carrier", "Arm_", "Upper_link", "Dogbone", "Shock_lower_clevis")) or "bottom_eye" in n:
            for dz in (-K.DROOP, 0.0, K.BUMP):
                mov.append(o["S"] + [0, 0, dz])
    M = np.vstack(mov)
    t = kd(Sb)
    best = np.inf; at = None
    for p in M[:: max(1, len(M) // 40000)]:
        co, j, dd = t.find(p.tolist())
        if dd < best:
            best, at = dd, p
    out["suspension_swept_min_mm"] = round(float(best), 2)
    out["pass"] = bool(out["strict_tyre_min_mm"] >= K.ARCH_MARGIN - 0.05 and best >= 3.0)
    return out


# ------------------------------------------------------------------------------------------------------------- static
def static_check(Sb, objs):
    t = kd(Sb)
    out = {}
    for cls, need in (("fragile", 5.0), ("cable", 3.0), ("mount", 1.5), ("hard", 1.5), ("tub", 1.5), ("tyre", 5.0)):
        best = (np.inf, None, None)
        for n, o in objs.items():
            if o["cls"] != cls:
                continue
            S = o["S"]
            for p in S[:: max(1, len(S) // 3000)]:
                co, j, dd = t.find(p.tolist())
                if dd < best[0]:
                    best = (dd, n, p)
        out[cls] = dict(min_mm=round(float(best[0]), 2), object=best[1], need_mm=need, pass_=bool(best[0] >= need),
                        at=[round(float(v), 1) for v in best[2]] if best[2] is not None else None)
    return out


# ------------------------------------------------------------------------------------------------------------- parts
def part_report(parts, orient):
    rows = {}
    tot = 0.0
    for nm, o in parts.items():
        ok, bad, vol = L.is_manifold(o)
        V, T = L.mesh_arrays(o)
        R = orient.get(nm, np.eye(3))
        P = V @ np.asarray(R).T
        dims = (P.max(0) - P.min(0))
        g = vol * PETG
        tot += g
        a_, b_, c_ = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        nrm = np.cross(b_ - a_, c_ - a_); ar = 0.5 * np.linalg.norm(nrm, axis=1); nz = nrm[:, 2] / np.maximum(2 * ar, 1e-12)
        zmin = P[:, 2].min(); onbed = np.maximum(np.maximum(a_[:, 2], b_[:, 2]), c_[:, 2]) < zmin + 0.05
        over = (nz < -math.sin(math.radians(55.0))) & ~onbed
        rows[nm] = dict(manifold=ok, bad_edges=bad, volume_cm3=round(vol / 1000, 2), mass_g=round(g, 1),
                        print_dims_mm=[round(float(v), 1) for v in dims], fits_180=bool((dims <= BED).all()),
                        overhang_gt55_cm2=round(float(ar[over].sum()) / 100, 1), bed_contact_cm2=round(float(ar[onbed & (nz < -0.99)].sum()) / 100, 1))
    return rows, round(tot, 1), round(tot + HARDWARE_G, 1)
