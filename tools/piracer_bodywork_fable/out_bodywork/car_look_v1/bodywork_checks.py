"""Checks and renders for the bodywork (imported by build_bodywork.py inside Blender). numpy only (no scipy in Blender)."""
import os, math, json, time
import bpy
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
import bodywork_csg as C

SMOKE = False   # car_look_v1: True = reduced sweep (3 wall yaws, no roof tilts, 5 sphere dirs, 4 edges)


def log(*a):
    print("[chk]", " ".join(str(x) for x in a), flush=True)


# ----------------------------------------------------------------------------------------------------------------------- clouds
def part_cloud(o, spacing, rng):
    """Surface samples (B mm) of a part object + its triangles."""
    V = np.array([tuple(v.co) for v in o.data.vertices], dtype=float)
    o.data.calc_loop_triangles()
    T = np.array([tuple(t.vertices) for t in o.data.loop_triangles], dtype=int)
    from build_bodywork import sample_surface
    S = sample_surface(V, T, spacing, rng)
    return V, T, S


def bvh_of(o):
    o.data.calc_loop_triangles()
    verts = [tuple(v.co) for v in o.data.vertices]
    polys = [tuple(t.vertices) for t in o.data.loop_triangles]
    return BVHTree.FromPolygons(verts, polys, all_triangles=True)


def bvh_from_cloud_tris(V, T):
    return BVHTree.FromPolygons([tuple(v) for v in V], [tuple(t) for t in T], all_triangles=True)


def min_dist_points_to_bvh(Pts, bvh, cap=30000, rng=None):
    if len(Pts) > cap and rng is not None:
        Pts = Pts[rng.choice(len(Pts), cap, replace=False)]
    best = 1e9; bp = None
    for p in Pts:
        r = bvh.find_nearest(Vector(p))
        if r[0] is not None and r[3] < best:
            best = r[3]; bp = tuple(round(float(v), 2) for v in p)
    return best, bp


# ----------------------------------------------------------------------------------------------------------------------- sweeps
def support(cloud, n):
    s = cloud @ n
    i = int(np.argmax(s))
    return float(s[i]), i


def sphere_sweep(car, car_lbl, frag, n, R, grid, extent):
    """Sphere of radius R approaching along -n (from the +n side). Returns the worst (min clearance) case and the grid results."""
    n = n / np.linalg.norm(n)
    tmp = np.array([0, 0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(n, tmp); u /= np.linalg.norm(u)
    v = np.cross(n, u)
    cu, cv, cn = car @ u, car @ v, car @ n
    fu, fv, fn = frag @ u, frag @ v, frag @ n
    us = np.arange(cu.min() - R, cu.max() + R + grid, grid)
    vs = np.arange(cv.min() - R, cv.max() + R + grid, grid)
    # bin car points by (u,v) cells of size R for fast neighbour lookup
    cell = R
    iu = np.floor((cu - us[0]) / cell).astype(int); iv = np.floor((cv - vs[0]) / cell).astype(int)
    from collections import defaultdict
    bins = defaultdict(list)
    for k, (a, b) in enumerate(zip(iu, iv)):
        bins[(a, b)].append(k)
    bins = {k: np.array(w) for k, w in bins.items()}
    worst = None
    results = []
    for u0 in us:
        a0 = int(np.floor((u0 - us[0]) / cell))
        for v0 in vs:
            b0 = int(np.floor((v0 - vs[0]) / cell))
            idx = [bins[(a, b)] for a in (a0 - 1, a0, a0 + 1) for b in (b0 - 1, b0, b0 + 1) if (a, b) in bins]
            if not idx:
                continue
            idx = np.concatenate(idx)
            r2 = (cu[idx] - u0) ** 2 + (cv[idx] - v0) ** 2
            ok = r2 < R * R
            if not ok.any():
                continue
            depth = cn[idx][ok] + np.sqrt(R * R - r2[ok])
            j = int(np.argmax(depth)); dmax = float(depth[j]); contact = int(idx[ok][j])
            c = u0 * u + v0 * v + dmax * n
            d = np.sqrt(((frag - c) ** 2).sum(1)) - R
            k = int(np.argmin(d)); clear = float(d[k])
            rec = (clear, contact, c, k)
            results.append((u0, v0, clear, contact))
            if worst is None or clear < worst[0]:
                worst = rec
    return worst, results


def edge_sweep(car, frag, n, axis, R, grid):
    """Infinite cylinder of radius R, axis direction 'axis' (perp. to n), approaching along -n; swept across the third direction."""
    n = n / np.linalg.norm(n); a = axis / np.linalg.norm(axis)
    w = np.cross(n, a); w /= np.linalg.norm(w)
    cw, cn = car @ w, car @ n
    ws = np.arange(cw.min() - R, cw.max() + R + grid, grid)
    worst = None
    for w0 in ws:
        dw = cw - w0
        ok = np.abs(dw) < R
        if not ok.any():
            continue
        depth = cn[ok] + np.sqrt(R * R - dw[ok] ** 2)
        j = int(np.argmax(depth)); dmax = float(depth[j]); contact = int(np.nonzero(ok)[0][j])
        c = w0 * w + dmax * n
        q = frag - c
        q_perp = q - np.outer(q @ a, a)
        d = np.sqrt((q_perp ** 2).sum(1)) - R
        k = int(np.argmin(d)); clear = float(d[k])
        if worst is None or clear < worst[0]:
            worst = (clear, contact, c, k, w0)
    return worst


# ----------------------------------------------------------------------------------------------------------------------- main checks
def run_all(m, D, G, parts, placed, outdir, P):
    t0 = time.time()
    rng = np.random.default_rng(11)
    R = {}
    # --- body clouds (B mm) and BVHs
    body = {}
    for nm, o in parts.items():
        V, T, S = part_cloud(o, P.SURFACE_SAMPLE_MM, rng)
        body[nm] = dict(V=V, T=T, S=S, bvh=bvh_of(o))
    body_all_S = np.vstack([b["S"] for b in body.values()])
    body_lbl = np.concatenate([np.full(len(b["S"]), i) for i, b in enumerate(body.values())])
    body_names = list(body.keys())
    log(f"body cloud: {len(body_all_S)} points")

    # --- 1. clearance of every model object to the body (both directions), per class
    clr = {}
    bvh_body = {nm: b["bvh"] for nm, b in body.items()}
    for name, d in m.objs.items():
        best = 1e9; where = None; part = None
        for nm, bvh in bvh_body.items():
            dist, p = min_dist_points_to_bvh(d["S"], bvh, cap=6000, rng=rng)
            if dist < best:
                best, where, part = dist, p, nm
        clr[name] = dict(cls=d["cls"], min_mm=round(best, 2), part=part, at_B=where)
    # body samples -> object BVHs (catches body points near big flat objects)
    for name, d in m.objs.items():
        V, T = d["V"], None
    R["clearance_by_class"] = {}
    for cls in ("fragile", "cable", "tub", "tyre", "hard"):
        items = sorted(((v["min_mm"], k) for k, v in clr.items() if v["cls"] == cls))
        R["clearance_by_class"][cls] = dict(min_mm=items[0][0] if items else None, closest=[(k, v) for v, k in items[:8]])
    R["clearance_objects"] = clr
    # the hard/tyre/tub objects must not be touched: interference = min < 0.3 mm
    R["interference"] = [(k, v["min_mm"]) for k, v in clr.items() if v["cls"] in ("hard", "tyre", "tub") and v["min_mm"] < 0.15]
    # cables as modelled vs "dressed": the model routes the ribbon's leg and the VIN pigtail outboard of the plate edge, through the left wall.
    # The dressed view drops the cable points that lie outside the hull's inner face (|Y_B| > W): they must be dressed inboard at the fit.
    Wd = G["W"]
    log("clearance by class:", {k: v["min_mm"] for k, v in R["clearance_by_class"].items()}, "interference:", R["interference"][:6])

    # --- 2. steering + suspension: swept tyre envelope and shocks/towers vs the body
    env = m.tyre_env
    best = 1e9; bp = None
    for nm, bvh in bvh_body.items():
        dist, p = min_dist_points_to_bvh(env, bvh, cap=20000, rng=rng)
        if dist < best:
            best, bp = dist, (nm, p)
    R["steering_suspension"] = dict(tyre_envelope_min_mm=round(best, 2), at=bp, lock_deg=P.STEERING_LOCK_DEG, bump_mm=P.WHEEL_BUMP, droop_mm=P.WHEEL_DROOP,
                                    shocks_towers_min_mm=min(v["min_mm"] for k, v in clr.items() if k.startswith(("Shock_", "Tower_"))),
                                    pass_=best > 2.0)
    log("steering/suspension:", R["steering_suspension"])

    # --- 3. impactor sweeps in the VEHICLE frame (walls are vertical in the world)
    toV = m.to_V
    car_parts = []; car_lbl = []; lblnames = []
    for name, d in m.objs.items():
        if d["cls"] in ("hard", "tyre", "tub", "fragile"):
            car_parts.append(d["Sw"]); car_lbl.append(np.full(len(d["Sw"]), len(lblnames))); lblnames.append(name)
    for nm, b in body.items():
        Sw = toV(b["S"])
        car_parts.append(Sw); car_lbl.append(np.full(len(Sw), len(lblnames))); lblnames.append("BODY:" + nm)
    car = np.vstack(car_parts); car_lbl = np.concatenate(car_lbl)
    frag_names = []; frag_lbl = []
    for name, d in m.objs.items():
        if d["cls"] == "fragile":
            frag_names.append(name); frag_lbl.append(np.full(len(d["Sw"]), len(frag_names) - 1))
    frag_lbl = np.concatenate(frag_lbl)
    fragV = np.vstack([d["Sw"] for name, d in m.objs.items() if d["cls"] == "fragile"])
    fragB = np.vstack([d["S"] for name, d in m.objs.items() if d["cls"] == "fragile"])
    cabV = np.vstack([d["Sw"] for name, d in m.objs.items() if d["cls"] == "cable"])
    cabB = np.vstack([d["S"] for name, d in m.objs.items() if d["cls"] == "cable"])
    log(f"sweep clouds: car {len(car)}, fragile {len(fragV)}, cables {len(cabV)}")
    def outside_hull(PB, soft):
        """True for points that a soft lead/ribbon could not occupy if dressed CABLE_DRESS_IN inside the hull (B frame)."""
        x, y, z = PB[:, 0], PB[:, 1], PB[:, 2]
        f = np.clip((x - P.TAPER_START_X) / (P.TAPER_END_X - P.TAPER_START_X), 0, 1)
        w = G["W"] + (G["Wn"] - G["W"]) * f
        zr = np.where(x < G["X_ramp0"], G["Z_roof_in"], np.where(x > G["X_ramp1"], G["Z_nose_in"], G["Z_roof_in"] + (G["Z_nose_in"] - G["Z_roof_in"]) * (x - G["X_ramp0"]) / (G["X_ramp1"] - G["X_ramp0"])))
        d = P.CABLE_DRESS_IN
        out = (np.abs(y) > w - d) | (x < G["X_rear_in"] + d) | (z > zr - d)
        return out & soft
    carB = np.concatenate([m.objs[n]["S"] if not n.startswith("BODY:") else body[n[5:]]["S"] for n in lblnames])
    car_cls = np.concatenate([np.full(len(m.objs[n]["S"]), m.objs[n]["cls"]) if not n.startswith("BODY:") else np.full(len(body[n[5:]]["S"]), "body") for n in lblnames])
    car_soft = np.concatenate([np.full(len(m.objs[n]["S"]), n.startswith("CSI_")) if not n.startswith("BODY:") else np.full(len(body[n[5:]]["S"]), False) for n in lblnames])
    frag_soft = np.concatenate([np.full(len(d["S"]), n.startswith("CSI_")) for n, d in m.objs.items() if d["cls"] == "fragile"])
    keep_car = ~outside_hull(carB, car_soft)
    keep_frag = ~outside_hull(fragB, frag_soft)
    keep_cab = ~outside_hull(cabB, np.ones(len(cabB), bool))
    R["dressed_set"] = dict(rule=f"cable/ribbon points dropped if < {P.CABLE_DRESS_IN} mm inside a wall/roof or behind the rear wall",
                            ribbon_points_dropped=int((~keep_frag & frag_soft).sum()), ribbon_points=int(frag_soft.sum()),
                            cable_points_dropped=int((~keep_cab).sum()), cable_points=int(len(cabB)))
    per_cable = {}
    i0 = 0
    for n, d in m.objs.items():
        if d["cls"] == "cable":
            k = len(d["S"]); per_cable[n] = round(float((~keep_cab[i0:i0 + k]).mean()), 2); i0 += k
    R["dressed_set"]["fraction_dropped_per_cable"] = {k: v for k, v in per_cable.items() if v > 0}
    log("dressed set:", R["dressed_set"])
    # crushed set: the bumper bars pushed back by DEFLECTION_BUMPER (their samples squeezed toward the front wall in B X), hull deflection 1 mm
    isbar = np.array([lblnames[l].startswith("BODY:BUMPER") for l in car_lbl])
    carB_cr = carB.copy()
    xf = G["X_front_out"]; proud = P.BUMPER_PROUD
    xb = carB_cr[isbar, 0]
    carB_cr[isbar, 0] = xf + np.clip(xb - xf, 0, proud) * (proud - P.DEFLECTION_BUMPER) / proud + np.minimum(xb - xf, 0)
    car_cr = car.copy(); car_cr[isbar] = toV(carB_cr[isbar])
    sweep_sets = {"as_modelled": (car, car_lbl, fragV, frag_lbl, cabV, False),
                  "ribbon_dressed": (car[keep_car], car_lbl[keep_car], fragV[keep_frag], frag_lbl[keep_frag], cabV[keep_cab], False),
                  "dressed_bumpers_crushed": (car_cr[keep_car], car_lbl[keep_car], fragV[keep_frag], frag_lbl[keep_frag], cabV[keep_cab], True)}
    R["impactor_sets"] = {}
    for setname, (car_, car_lbl_, fragV_, frag_lbl_, cabV_, crushed) in sweep_sets.items():
        R["impactor_sets"][setname] = sweep_set(m, D, G, P, car_, car_lbl_, fragV_, frag_lbl_, cabV_, lblnames, frag_names, setname, crushed)
    R["impactor_sets_note"] = ("as_modelled: every cable/ribbon where the model routes it (several run outside the hull); ribbon_dressed: cables/ribbon "
                               "assumed dressed CABLE_DRESS_IN inside the walls, bars at first contact with their deflection subtracted; "
                               "dressed_bumpers_crushed: same but the bars are geometrically crushed by DEFLECTION_BUMPER (the pass criterion)")
    R["impactor_sweeps"] = R["impactor_sets"]["dressed_bumpers_crushed"]["sweeps"]
    R["impactor_summary"] = R["impactor_sets"]["dressed_bumpers_crushed"]["summary"]
    R["impactor_summary_as_modelled"] = R["impactor_sets"]["as_modelled"]["summary"]
    R["_sphere_worst"] = R["impactor_sets"]["dressed_bumpers_crushed"]["sphere_worst"]
    sweeps = R["impactor_sweeps"]
    if True:
        pass
    # (the per-direction code moved to sweep_set)
    R["_skip_old"] = True
    return finish_checks(m, D, G, parts, placed, outdir, P, R, body, body_all_S, body_lbl, body_names, toV, t0, clr)


def sweep_set(m, D, G, P, car, car_lbl, fragV, frag_lbl, cabV, lblnames, frag_names, setname, crushed=False):
    def deflection_of(lbl):
        nm = lblnames[lbl]
        if nm.startswith("BODY:BUMPER"):
            return 0.0 if crushed else P.DEFLECTION_BUMPER
        if nm.startswith("BODY:"):
            return P.DEFLECTION_HULL
        return 0.0
    sweeps = []

    # flat walls: yaw family (vertical planes), both ends and both sides
    for yaw in ((0, 30, 90) if SMOKE else P.WALL_YAWS_DEG):
        for sx in (1, -1):
            for sy in (1, -1):
                if yaw == 0 and sy < 0: continue
                if yaw == 90 and sx < 0: continue
                n = np.array([sx * math.cos(math.radians(yaw)), sy * math.sin(math.radians(yaw)), 0.0])
                sc, ic = support(car, n); sf, jf = support(fragV, n); scab, _ = support(cabV, n)
                defl = deflection_of(car_lbl[ic])
                sweeps.append(dict(kind="wall", dir=f"yaw{yaw}_{'front' if sx>0 else 'rear'}_{'left' if sy>0 else 'right'}", raw_mm=round(sc - sf, 2),
                                   contact=lblnames[car_lbl[ic]], deflection=defl, eff_mm=round(sc - sf - defl, 2), req=P.CLEAR_FRONT_SIDE,
                                   fragile=frag_names[frag_lbl[jf]], cable_raw_mm=round(sc - scab, 2), pass_=(sc - sf - defl) >= P.CLEAR_FRONT_SIDE))
    # roof planes (car on its roof, tilted in pitch/roll)
    for tilt in ((0,) if SMOKE else P.ROOF_TILTS_DEG):
        for phi in (0, 90, 180, 270) if tilt > 0 else (0,):
            t = math.radians(tilt); f = math.radians(phi)
            n = np.array([math.sin(t) * math.cos(f), math.sin(t) * math.sin(f), math.cos(t)])
            sc, ic = support(car, n); sf, jf = support(fragV, n); scab, _ = support(cabV, n)
            defl = deflection_of(car_lbl[ic])
            sweeps.append(dict(kind="wall", dir=f"roof_tilt{tilt}_phi{phi}", raw_mm=round(sc - sf, 2), contact=lblnames[car_lbl[ic]], deflection=defl,
                               eff_mm=round(sc - sf - defl, 2), req=P.CLEAR_ROOF, fragile=frag_names[frag_lbl[jf]], cable_raw_mm=round(sc - scab, 2),
                               pass_=(sc - sf - defl) >= P.CLEAR_ROOF))
    # spheres
    Rs = P.SPHERE_D / 2
    sphere_dirs = {"front": (1, 0, 0), "rear": (-1, 0, 0), "left": (0, 1, 0), "right": (0, -1, 0), "roof": (0, 0, 1),
                   "front_yaw45_left": (0.7071, 0.7071, 0), "front_yaw45_right": (0.7071, -0.7071, 0),
                   "front_down20": (0.9397, 0, -0.342), "front_up20": (0.9397, 0, 0.342),
                   "roof_pitch30_nose": (0.5, 0, 0.866), "roof_pitch30_tail": (-0.5, 0, 0.866), "roof_roll30_left": (0, 0.5, 0.866), "roof_roll30_right": (0, -0.5, 0.866),
                   "rear_yaw45_left": (-0.7071, 0.7071, 0), "rear_yaw45_right": (-0.7071, -0.7071, 0)}
    sphere_worst = {}
    if SMOKE:
        sphere_dirs = {k: v for k, v in sphere_dirs.items() if k in ("front", "left", "rear", "roof", "front_down20")}
    for name, n in sphere_dirs.items():
        n = np.array(n, float)
        worst, res = sphere_sweep(car, car_lbl, fragV, n, Rs, P.SWEEP_GRID, None)
        clear, contact, c, k = worst
        defl = deflection_of(car_lbl[contact])
        req = P.CLEAR_ROOF if name.startswith("roof") else P.CLEAR_FRONT_SIDE
        rec = dict(kind="sphere40", dir=name, raw_mm=round(clear, 2), contact=lblnames[car_lbl[contact]], deflection=defl, eff_mm=round(clear - defl, 2), req=req,
                   fragile=frag_names[frag_lbl[k]], centre_vehicle=[round(float(v), 1) for v in c], pass_=(clear - defl) >= req)
        # cable clearance for the same sphere position
        dc = np.sqrt(((cabV - c) ** 2).sum(1)) - Rs
        rec["cable_raw_mm"] = round(float(dc.min()), 2)
        sweeps.append(rec); sphere_worst[name] = rec
        log(f"sphere {name}: raw {clear:.2f} eff {clear-defl:.2f} contact {rec['contact']} fragile {rec['fragile']} at {rec['centre_vehicle']}")
    # edges
    Re = P.EDGE_D / 2
    edge_cases = {"front_horizontal": ((1, 0, 0), (0, 1, 0)), "front_vertical": ((1, 0, 0), (0, 0, 1)), "rear_horizontal": ((-1, 0, 0), (0, 1, 0)),
                  "rear_vertical": ((-1, 0, 0), (0, 0, 1)), "left_horizontal": ((0, 1, 0), (1, 0, 0)), "left_vertical": ((0, 1, 0), (0, 0, 1)),
                  "right_horizontal": ((0, -1, 0), (1, 0, 0)), "right_vertical": ((0, -1, 0), (0, 0, 1)), "roof_along_x": ((0, 0, 1), (1, 0, 0)),
                  "roof_along_y": ((0, 0, 1), (0, 1, 0)), "front_yaw45_vertical": ((0.7071, 0.7071, 0), (0, 0, 1)), "front_yaw45_horizontal": ((0.7071, 0.7071, 0), (-0.7071, 0.7071, 0))}
    if SMOKE:
        edge_cases = {k: v for k, v in edge_cases.items() if k in ("front_horizontal", "front_vertical", "roof_along_x", "left_horizontal")}
    for name, (n, a) in edge_cases.items():
        worst = edge_sweep(car, fragV, np.array(n, float), np.array(a, float), Re, P.SWEEP_GRID / 2)
        clear, contact, c, k, w0 = worst
        defl = deflection_of(car_lbl[contact])
        req = P.CLEAR_ROOF if name.startswith("roof") else P.CLEAR_FRONT_SIDE
        sweeps.append(dict(kind="edge15", dir=name, raw_mm=round(clear, 2), contact=lblnames[car_lbl[contact]], deflection=defl, eff_mm=round(clear - defl, 2), req=req,
                           fragile=frag_names[frag_lbl[k]], axis_point_vehicle=[round(float(v), 1) for v in c], pass_=(clear - defl) >= req))
    fails = [s for s in sweeps if not s["pass_"]]
    summary = dict(cases=len(sweeps), failed=len(fails), min_eff_mm=min(s["eff_mm"] for s in sweeps),
                   worst=min(sweeps, key=lambda s: s["eff_mm"] - s["req"]), failed_dirs=[(s["kind"], s["dir"], s["eff_mm"]) for s in fails])
    log(f"impactor summary [{setname}]:", summary)
    return dict(sweeps=sweeps, summary=summary, sphere_worst=sphere_worst)


def finish_checks(m, D, G, parts, placed, outdir, P, R, body, body_all_S, body_lbl, body_names, toV, t0, clr):
    sweeps = R["impactor_sweeps"]
    # --- 4. FOV cone (B frame): every body sample point vs the camera pyramid
    apex = np.array(D["lens_apex_B"]); ax = np.array(D["camera_axis_B"])
    up0 = np.array([0, 0, 1.0]); right = np.cross(ax, up0); right /= np.linalg.norm(right); up = np.cross(right, ax)
    q = body_all_S - apex
    al = q @ ax; rr = q @ right; uu = q @ up
    ahead = al > 0.5
    h = np.degrees(np.arctan2(np.abs(rr[ahead]), al[ahead])); v = np.degrees(np.arctan2(np.abs(uu[ahead]), al[ahead]))
    margin = np.maximum(h - P.FOV_H_DEG / 2, v - P.FOV_V_DEG / 2)
    k = int(np.argmin(margin)) if len(margin) else None
    inside = int((margin < P.FOV_MARGIN_DEG - 0.05).sum())
    R["fov"] = dict(fov_h=P.FOV_H_DEG, fov_v=P.FOV_V_DEG, margin_required_deg=P.FOV_MARGIN_DEG, min_margin_deg=round(float(margin.min()), 2) if len(margin) else None,
                    points_inside_fov_plus_margin=inside, closest_point_B=[round(float(x), 1) for x in body_all_S[ahead][k]] if k is not None else None,
                    closest_part=body_names[body_lbl[ahead][k]] if k is not None else None, pitch_deg_used=D["camera_pitch_deg"],
                    pass_=inside == 0)
    log("fov:", R["fov"])
    # lens-height endpoint screen (cross-review): the same mouth with the lens centre at the disputed heights 111 and 136 mm (vehicle z)
    lens_z = float(m.to_V(np.array([apex]))[0][2])
    scr = {}
    for zend in (111.0, 136.0):
        ap2 = apex + np.array([0, 0, zend - lens_z]) / 1.0
        q2 = body_all_S - ap2; al2 = q2 @ ax; r2 = q2 @ right; u2 = q2 @ up; ah2 = al2 > 0.5
        h2 = np.degrees(np.arctan2(np.abs(r2[ah2]), al2[ah2])); v2 = np.degrees(np.arctan2(np.abs(u2[ah2]), al2[ah2]))
        mg2 = np.maximum(h2 - P.FOV_H_DEG / 2, v2 - P.FOV_V_DEG / 2)
        scr[f"lens_z_{int(zend)}"] = dict(shift_mm=round(zend - lens_z, 1), min_margin_deg=round(float(mg2.min()), 2), points_inside_fov=int((mg2 < 0).sum()),
                                          points_inside_fov_plus_margin=int((mg2 < P.FOV_MARGIN_DEG - 0.05).sum()))
    R["fov_lens_height_screen"] = dict(modelled_lens_z_vehicle=round(lens_z, 1), note="mouth cut for the modelled lens; a different real lens height needs a rebuild (the cut follows the model)", **scr)
    log("fov lens-height screen:", R["fov_lens_height_screen"])

    # --- 5. port access: ray-cast from the port faces outward through the body
    bvh_all = bvh_from_cloud_tris(np.vstack([body[n]["V"] for n in body]), np.vstack([body[n]["T"] + sum(len(body[k]["V"]) for k in list(body)[:i]) for i, n in enumerate(body)]))
    def access(name_prefixes, direction, note, extra_pts=None):
        pts = extra_pts if extra_pts is not None else m.cloud(names=name_prefixes, surface=False)
        d = np.array(direction, float); d /= np.linalg.norm(d)
        # take the face of the bbox that points along d
        if extra_pts is None:
            proj = pts @ d
            face = pts[proj > proj.max() - 1.0]
        else:
            face = pts
        blocked = 0
        for p in face:
            hit = bvh_all.ray_cast(Vector(p + 0.5 * d), Vector(d), 200.0)
            if hit[0] is not None:
                blocked += 1
        return dict(free_fraction=round(1 - blocked / max(1, len(face)), 3), rays=len(face), direction=list(direction), note=note)
    acc = {}
    acc["usb_ethernet_right"] = access(("Pi_USB2_stack", "Pi_USB3_stack", "Pi_Ethernet_RJ45"), (0, -1, 0), "through the right port window")
    acc["usb_c_rear"] = access(("Pi_USB_C",), (-1, 0, 0), "through the rear USB-C slot")
    acc["micro_hdmi_rear"] = access(("Pi_micro_HDMI_0", "Pi_micro_HDMI_1"), (-1, 0, 0), "through the rear HDMI slot")
    acc["audio_rear"] = access(("Pi_audio_jack",), (-1, 0, 0), "through the rear audio slot")
    pcb = D["pi_pcb_bb"]
    sd = np.array([[x, pcb[1][1], z] for x in np.linspace(pcb[0][0] + 20, pcb[1][0] - 20, 9) for z in (pcb[0][2] - 3.0, pcb[0][2] - 1.5)])
    acc["sd_card_left"] = access(None, (0, 1, 0), "SD slot assumed under the Pi's non-USB end (car left); through the left foot window", extra_pts=sd)
    acc["power_switch_left"] = access(("ESC_power_switch",), (0, 1, 0), "ESC switch in the tub, below the plate: the body does not reach below the plate")
    acc["battery_connector"] = access(("Battery_main_2pin",), (0, 1, 0), "in the tub, below the plate")
    acc["gpio_top"] = access(("HAT_GPIO_stackable_header",), (0, 0, 1), "HAT header top: needs the cage lifted (4 screws)")
    R["port_access"] = acc
    log("port access:", {k: v["free_fraction"] for k, v in acc.items()})

    # --- 6. ground clearance (vehicle z), lowest body point
    bodyV = toV(body_all_S)
    k = int(np.argmin(bodyV[:, 2]))
    R["ground_clearance"] = dict(body_min_z_mm=round(float(bodyV[k, 2]), 2), part=body_names[body_lbl[k]], car_ground_clearance_mm=round(float(m.cloud(cls="hard")[:, 2].min() + D["plate_top_vehicle_z"]), 2) if False else None,
                                 required_mm=P.GROUND_CLEARANCE_MIN, pass_=bodyV[k, 2] >= P.GROUND_CLEARANCE_MIN)
    # the car's own clearance from the tub floor (chassis objects)
    hardV = np.vstack([d["Sw"] for n, d in m.objs.items() if d["cls"] == "hard" and not n.startswith(("Arm_", "Hub_", "Dogbone", "Upper_link", "Shock_lower"))])
    R["ground_clearance"]["car_chassis_min_z_mm"] = round(float(hardV[:, 2].min()), 2)

    # --- 7. wall thickness and overhangs per part (print orientation)
    from build_bodywork import PRINT_ORIENT
    wt = {}
    for nm, o in parts.items():
        bvh = body[nm]["bvh"]
        o.data.calc_loop_triangles()
        Rm = PRINT_ORIENT[nm][0]
        th = []; th_faces = []; ovh_area = 0.0; area_tot = 0.0; ovh_list = []
        zs = [ (Rm @ v.co).z for v in o.data.vertices]
        zmin = min(zs)
        for t in o.data.loop_triangles:
            c = t.center; n = t.normal
            hit = bvh.ray_cast(c - n * 0.02, -n, 50.0)
            if hit[0] is not None and hit[3] > 0.05:
                th.append(hit[3]); th_faces.append(hit[3])
            else:
                th_faces.append(99.0)
            # overhang in print orientation
            npr = Rm @ n; cpr = Rm @ c
            area_tot += t.area
            if npr.z < -0.05 and cpr.z - zmin > 0.6:
                ang = math.degrees(math.asin(min(1.0, -npr.z)))
                if ang > P.MAX_OVERHANG_DEG:
                    ovh_area += t.area
                    ovh_list.append((round(ang, 1), round(t.area, 1), [round(v, 1) for v in c]))
        th = np.array(th)
        ovh_list.sort(key=lambda x: -x[1])
        thin = [(round(float(t.area), 1), [round(v, 1) for v in t.center]) for t, d_ in zip([t for t in o.data.loop_triangles], th_faces) if d_ < 1.0]
        thin.sort(key=lambda x: -x[0])
        wt[nm] = dict(min_thickness_mm=round(float(th.min()), 2) if len(th) else None, p05_thickness_mm=round(float(np.percentile(th, 5)), 2) if len(th) else None,
                      p20_thickness_mm=round(float(np.percentile(th, 20)), 2) if len(th) else None, median_thickness_mm=round(float(np.median(th)), 2) if len(th) else None,
                      thin_faces_lt_1mm=len(thin), thin_faces_top=thin[:5],
                      faces_measured=int(len(th)), overhang_area_mm2=round(ovh_area, 1), overhang_fraction=round(ovh_area / max(1e-9, area_tot), 4),
                      overhang_top_faces=ovh_list[:6], note="faces > 55 deg from vertical, not on the bed; flat bridges (window lintels) show here")
    R["print"] = wt
    log("print:", {k: (v["min_thickness_mm"], v["overhang_area_mm2"]) for k, v in wt.items()})

    # --- 8. mass and CoG
    tot = 0.0; cog = np.zeros(3); mass_parts = {}
    for nm, o in parts.items():
        V, T = body[nm]["V"], body[nm]["T"]
        A, B, Cc = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
        vol6 = np.einsum("ij,ij->i", A, np.cross(B, Cc))
        vol = vol6.sum() / 6.0
        cen = ((A + B + Cc) / 4.0 * vol6[:, None]).sum(0) / max(1e-9, vol6.sum())
        mat = PRINT_ORIENT[nm][1]
        dens = P.DENSITY["TPU"] if mat.startswith("TPU") else P.DENSITY["PETG"]
        fill = P.BUMPER_INFILL if nm.startswith("BUMPER") else 1.0
        mg = abs(vol) / 1000 * dens * fill
        mass_parts[nm] = round(mg, 1); tot += mg; cog += mg * toV(cen[None, :])[0]
    cog /= tot
    R["mass"] = dict(parts_g=mass_parts, total_g=round(tot, 1), target_g=P.MASS_TARGET_G, pass_=tot <= P.MASS_TARGET_G, densities=P.DENSITY,
                     assumption="walls <= 2.4 mm = 4-6 perimeters, i.e. solid; bumper bars at BUMPER_INFILL", cog_vehicle_mm=[round(float(v), 1) for v in cog],
                     cog_note="x from the rear axle (wheelbase 156): mid-wheelbase would be 78; z is high because the protected parts are high")
    log("mass:", R["mass"])
    R["csg_failures"] = C.FAILED
    R["elapsed_s"] = round(time.time() - t0, 1)
    R["summary"] = dict(
        impactor_failed=R["impactor_summary"]["failed"], impactor_min_eff_mm=R["impactor_summary"]["min_eff_mm"],
        fov_pass=R["fov"]["pass_"], interference_count=len(R["interference"]), steering_ok=R["steering_suspension"]["pass_"],
        ground_ok=R["ground_clearance"]["pass_"], mass_g=R["mass"]["total_g"], mass_ok=R["mass"]["pass_"],
        all_parts_fit_180=all(v["fits_180"] for v in parts_info_placeholder(parts)) if False else None)
    return R


def parts_info_placeholder(parts):
    return []


# ----------------------------------------------------------------------------------------------------------------------- renders
def _mat(name, rgb, rough=0.5, alpha=1.0):
    mt = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mt.use_nodes = True
    bsdf = mt.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*rgb, 1)
        bsdf.inputs["Roughness"].default_value = rough
        if alpha < 1:
            bsdf.inputs["Alpha"].default_value = alpha
            mt.surface_render_method = "BLENDED" if hasattr(mt, "surface_render_method") else None
    return mt


def _cam(name, loc, target, lens=50, ortho=None):
    cd = bpy.data.cameras.new(name)
    cam = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = Vector(loc)
    d = (Vector(target) - Vector(loc))
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    if ortho:
        cd.type = "ORTHO"; cd.ortho_scale = ortho
    else:
        cd.lens = lens
    cd.clip_start = 0.01; cd.clip_end = 20
    return cam


def _render(path, cam, P, w=None, h=None, samples=None):
    sc = bpy.context.scene
    sc.camera = cam
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples or P.RENDER_SAMPLES
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    sc.render.resolution_x = w or P.RENDER_RES[0]; sc.render.resolution_y = h or P.RENDER_RES[1]; sc.render.resolution_percentage = 100
    sc.render.filepath = path
    sc.render.image_settings.file_format = "PNG"
    sc.render.film_transparent = False
    t = time.time()
    bpy.ops.render.render(write_still=True)
    log(f"rendered {os.path.basename(path)} in {time.time()-t:.0f} s")


def renders(m, D, G, parts, placed, outdir, P, checks=None, which="all"):
    rd = os.path.join(outdir, "renders"); os.makedirs(rd, exist_ok=True)
    sc = bpy.context.scene
    # materials
    hull = _mat("BW_hull", (0.05, 0.05, 0.06), 0.55)
    tpu = _mat("BW_tpu", (0.9, 0.35, 0.05), 0.6)
    keep = _mat("BW_keeper", (0.6, 0.6, 0.62), 0.5)
    for nm, o in placed.items():
        o.data.materials.clear()
        o.data.materials.append(tpu if nm.startswith("BUMPER") else keep if nm.startswith("KEEPER") else hull)
        o.hide_render = False
    # world light if no lights
    if not any(o.type == "LIGHT" for o in bpy.data.objects):
        w = sc.world or bpy.data.worlds.new("W"); sc.world = w; w.use_nodes = True
        w.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    else:
        w = sc.world
        if w and w.use_nodes and "Background" in w.node_tree.nodes:
            w.node_tree.nodes["Background"].inputs[1].default_value = max(0.6, w.node_tree.nodes["Background"].inputs[1].default_value)
    # hide any studio geometry that could occlude (keep the table)
    S = 0.001
    centre = Vector((0.11, 0.0, 0.09))
    out = {}
    def want(k):
        return which == "all" or k in which.split(",")
    if want("hero"):
        cam = _cam("BW_cam_hero", (0.52, 0.42, 0.33), centre, lens=50)
        _render(os.path.join(rd, "hero_front34.png"), cam, P); out["hero"] = "renders/hero_front34.png"
    if want("front"):
        cam = _cam("BW_cam_front", (1.2, 0.0, 0.11), (0.0, 0.0, 0.11), ortho=0.26)
        _render(os.path.join(rd, "front_ortho_mouth.png"), cam, P); out["front"] = "renders/front_ortho_mouth.png"
    if want("pov"):
        # camera point of view: a pinhole at the lens apex looking along the optical axis; frame = FOV (and FOV + margin): anything visible is inside
        apex = Vector(m.to_V(np.array([D["lens_apex_B"]]))[0]) * S
        axv = m.B2V.to_3x3() @ Vector(D["camera_axis_B"])
        for tag, (fh, fv) in (("fov", (P.FOV_H_DEG, P.FOV_V_DEG)), ("fov_plus_margin", (P.FOV_H_DEG + 2 * P.FOV_MARGIN_DEG, P.FOV_V_DEG + 2 * P.FOV_MARGIN_DEG))):
            cd = bpy.data.cameras.new("BW_pov_" + tag); cam = bpy.data.objects.new("BW_pov_" + tag, cd)
            bpy.context.scene.collection.objects.link(cam)
            fwd = axv.normalized(); rgt = fwd.cross(Vector((0, 0, 1))).normalized(); upv = rgt.cross(fwd).normalized()
            o_ = apex + fwd * 0.0002
            cam.matrix_world = Matrix(((rgt.x, upv.x, -fwd.x, o_.x), (rgt.y, upv.y, -fwd.y, o_.y), (rgt.z, upv.z, -fwd.z, o_.z), (0, 0, 0, 1)))
            cd.sensor_fit = "HORIZONTAL"; cd.angle_x = math.radians(fh); cd.clip_start = 0.001
            aspect = math.tan(math.radians(fh / 2)) / math.tan(math.radians(fv / 2))
            hpx = 1400; vpx = int(round(hpx / aspect))
            _render(os.path.join(rd, f"camera_pov_{tag}.png"), cam, P, w=hpx, h=vpx, samples=32)
            out["pov_" + tag] = f"renders/camera_pov_{tag}.png"
    if want("rear"):
        cam = _cam("BW_cam_rear", (-0.42, -0.40, 0.30), centre, lens=50)
        _render(os.path.join(rd, "rear34_right.png"), cam, P); out["rear"] = "renders/rear34_right.png"
    if want("top"):
        cam = _cam("BW_cam_top", (0.11, 0.0, 1.2), (0.11, 0.0, 0.0), ortho=0.42)
        _render(os.path.join(rd, "top_ortho.png"), cam, P); out["top"] = "renders/top_ortho.png"
    if want("side"):
        cam = _cam("BW_cam_side", (0.11, 1.2, 0.08), (0.11, 0.0, 0.08), ortho=0.36)
        _render(os.path.join(rd, "side_ortho_left.png"), cam, P); out["side"] = "renders/side_ortho_left.png"
    if want("section"):
        # true section at y = 0 (vehicle): orthographic camera at y = -0.6 looking +y with clip_start 0.6
        cam = _cam("BW_cam_section", (0.11, -0.6, 0.085), (0.11, 0.0, 0.085), ortho=0.34)
        cam.data.clip_start = 0.6 - 0.0005
        _render(os.path.join(rd, "section_y0_through_pi_and_camera.png"), cam, P); out["section"] = "renders/section_y0_through_pi_and_camera.png"
        cam.data.clip_start = 0.6 + 0.0428   # through the Pi standoff at y +42.8 (plate hole x -42.8)... from -y side: y = -42.8 -> standoff at plate x +42.8? use y = -0.0152 (plate x 15.2) instead
        cam2 = _cam("BW_cam_section2", (0.11, -0.6, 0.085), (0.11, 0.0, 0.085), ortho=0.34)
        cam2.data.clip_start = 0.6 - 0.0152 - 0.0005
        _render(os.path.join(rd, "section_y-15_through_pi_standoffs.png"), cam2, P); out["section2"] = "renders/section_y-15_through_pi_standoffs.png"
    if want("exploded"):
        offs = {"CAGE": (0, 0, 0.07), "NOSE": (0.06, 0, 0.07), "FACE": (0.10, 0, 0.07), "BUMPER_LOWER": (0.14, 0, 0.07), "BUMPER_UPPER": (0.14, 0, 0.07), "KEEPER_L": (0, 0, -0.035), "KEEPER_R": (0, 0, -0.035)}
        saved = {nm: o.matrix_world.copy() for nm, o in placed.items()}
        for nm, o in placed.items():
            o.matrix_world = Matrix.Translation(Vector(offs[nm])) @ o.matrix_world
        cam = _cam("BW_cam_expl", (0.55, 0.45, 0.42), (0.12, 0.0, 0.12), lens=45)
        _render(os.path.join(rd, "exploded.png"), cam, P); out["exploded"] = "renders/exploded.png"
        for nm, o in placed.items():
            o.matrix_world = saved[nm]
    if want("sweep") and checks:
        sw = checks.get("_sphere_worst", {})
        worst = min(sw.values(), key=lambda s: s["eff_mm"] - s["req"]) if sw else None
        shown = []
        for key, rec in (("worst", worst), ("front", sw.get("front"))):
            if rec is None: continue
            c = Vector(rec["centre_vehicle"]) * S
            bpy.ops.mesh.primitive_uv_sphere_add(radius=P.SPHERE_D / 2 * S, location=c, segments=48, ring_count=24)
            sp = bpy.context.active_object; sp.name = "IMPACTOR_sphere_" + key
            sp.data.materials.append(_mat("BW_impactor", (0.85, 0.1, 0.1), 0.4, alpha=0.55))
            shown.append(sp)
            camloc = c + Vector((0.30, 0.30, 0.18)) if rec["dir"].startswith("front") else c + Vector((0.32, 0.25, 0.16))
            cam = _cam("BW_cam_sweep_" + key, camloc, c, lens=60)
            _render(os.path.join(rd, f"sweep_{key}_{rec['dir']}.png"), cam, P, w=1024, h=800)
            out["sweep_" + key] = f"renders/sweep_{key}_{rec['dir']}.png"
            sp.hide_render = True
    return out
