"""Re-dressed cable routes sweep set, copied verbatim from styled_v1/build_styled.py (Fable) for the car-look top concept."""
import math
import numpy as np
import bodywork_checks as K
# ----------------------------------------------------------------------------------------------------------------------- re-dressed cable routes
def redressed_routes(m, D, G):
    """Explicit re-dressed routes (B frame, mm; ESTIMATE) for the cables the model runs through the shell. Each: polyline + radius.
    Endpoints are the model's; the middle is dressed 11 mm inside the roof/rear wall and >= 6 mm inside the flanks."""
    W = G["W"]
    routes = {}
    pi = D["pi_pcb_bb"]; hat = D["stack_bb"]
    # CSI ribbon: out of the Pi CSI connector (model start), under the HAT to the left, fold down flat on the plate's left strip inside the
    # wall (centre y 44, z 0.6), forward to the plate's front edge, diagonal to the bracket centreline over the shelf, then the model's own
    # last leg (x >= 95) up to the camera FFC connector.
    rib = m.objs["CSI_white_16mm_ribbon"]["V"]
    near = rib[(rib[:, 0] < 10) & (np.abs(rib[:, 1]) < 36)]
    p0 = near[np.argmin(near[:, 2])] if len(near) else rib[np.argmin(rib[:, 2])]
    rib_front = rib[(rib[:, 0] >= 125.0) & (np.abs(rib[:, 1]) <= 15.0)]
    # vertices with the ribbon-plane normal: x = standing across the car, z = flat, y = on edge along the car
    poly = [(tuple(p0), "x"), ((p0[0], p0[1], 20.5), "z"), ((p0[0], 45.5, 20.5), "z"), ((p0[0], 46.5, 18.0), "y"), ((p0[0] + 2, 46.5, 10.0), "y"),
            ((54.0, 46.5, 10.0), "y"), ((80.0, 32.0, 14.0), "y"), ((110.0, 10.0, 30.0), "y")]
    if len(rib_front):
        order = np.argsort(rib_front[:, 0])
        poly += [(tuple(p), "y") for p in rib_front[order][::max(1, len(rib_front) // 8)]]
    routes["CSI_white_16mm_ribbon"] = dict(poly=[p for p, n in poly], normals=[n for p, n in poly], width=16.0, r=0.3,
                                           note="16 x 0.2 ribbon as a strip: flat under the HAT to the Pi's left edge, fold down, then ON EDGE along the left plate strip at y 46.5 (z 2..18) inside the wall, diagonal inboard over the bracket to the model's own centreline climb")
    # ESC lead (PWM0): up through the front-left plate slot, then ON EDGE along the strip at y 47, rearward, climb behind the stack to the HAT plug
    for nm in ("PWM0_ESC_lead_0", "PWM0_ESC_lead_1"):
        if nm in m.objs:
            V = m.objs[nm]["V"]
            a = V[np.argmax(V[:, 0])]; b = V[np.argmax(V[:, 2])]
            routes[nm] = dict(poly=[tuple(a), (a[0], 35.0, -6.0), (a[0], 35.0, 1.6), (a[0], 48.7, 2.5), (-12.0, 48.7, 2.5), (-14.0, 44.0, 18.0), tuple(b)], r=1.3,
                              note="flat lead ON EDGE along the strip outboard of the ribbon (y 48.7, z 1.3..3.8); the model lays it flat under the foot flange")
    # steering leads (PWM1): up through the plate's rear-right slot, forward through the rear foot arch, run behind the stack at X -19 (11 mm ahead of the rear wall)
    for nm in ("PWM1_steering_lead_0", "PWM1_steering_lead_1", "PWM1_steering_lead_2"):
        if nm in m.objs:
            V = m.objs[nm]["V"]
            top = V[np.argmax(V[:, 2])]; ent = V[np.argmin(V[:, 0])]
            routes[nm] = dict(poly=[tuple(ent), (ent[0], -36.0, 3.7), (-40.0, -36.0, 3.7), (-27.0, -36.0, 3.7), (-19.0, -33.5, 8.0), (-19.0, -33.5, 24.0), (-19.0, -10.0, 34.0), tuple(top)], r=1.3,
                              note="run behind the stack moved from X -33.5 (inside the rear wall) to -19; enters through the rear foot arch")
    # VIN pigtail: inboard of y 48 (over the HAT's left edge) instead of y 52.9
    for nm in ("VIN_pigtail_red", "VIN_pigtail_black"):
        if nm in m.objs:
            V = m.objs[nm]["V"]
            a = V[np.argmin(V[:, 0])]; b = V[np.argmax(V[:, 0])]
            routes[nm] = dict(poly=[tuple(a), (a[0], 47.0, 36.0), (b[0] - 6, 47.0, 36.0), tuple(b)], r=1.1, note="forward run at y 47, 3 mm above the HAT")
    return routes


def tube_cloud(poly, r, spacing=2.0, rng=None, normals=None, width=None):
    """Point cloud of a tube along the polyline; with normals + width, a strip (5 parallel tubes across the width)."""
    if normals is not None and width:
        P_ = np.array(poly, float); nv = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}
        out = []
        for off in np.linspace(-width / 2, width / 2, 5):
            q = []
            for k in range(len(P_)):
                t = (P_[min(k + 1, len(P_) - 1)] - P_[max(k - 1, 0)]); t /= max(1e-9, np.linalg.norm(t))
                w = np.cross(t, nv[normals[k]]); w /= max(1e-9, np.linalg.norm(w))
                q.append(P_[k] + off * w)
            out.append(tube_cloud(q, r, spacing))
        return np.vstack(out)
    pts = []
    P_ = np.array(poly, float)
    for a, b in zip(P_[:-1], P_[1:]):
        L = np.linalg.norm(b - a)
        if L < 1e-6:
            continue
        d = (b - a) / L
        tmp = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
        u = np.cross(d, tmp); u /= np.linalg.norm(u); v = np.cross(d, u)
        n = max(2, int(L / spacing) + 1)
        for t in np.linspace(0, 1, n):
            c = a + t * (b - a)
            for ang in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                pts.append(c + r * (math.cos(ang) * u + math.sin(ang) * v))
    return np.array(pts)


def redressed_sweep(m, D, G, P_, parts, body, routes, lblnames_extra=None):
    """A fourth sweep set: as modelled, but the routed cables above replaced by their re-dressed tubes (no point deletion)."""
    import bodywork_checks as K
    rng = np.random.default_rng(5)
    toV = m.to_V
    sub = {nm: tube_cloud(r["poly"], r["r"], normals=r.get("normals"), width=r.get("width")) for nm, r in routes.items()}
    car_parts = []; car_lbl = []; lblnames = []
    for name, d in m.objs.items():
        if d["cls"] in ("hard", "tyre", "tub", "fragile"):
            Sw = toV(sub[name]) if name in sub else d["Sw"]
            car_parts.append(Sw); car_lbl.append(np.full(len(Sw), len(lblnames))); lblnames.append(name)
    for nm, b in body.items():
        Sw = toV(b["S"]); car_parts.append(Sw); car_lbl.append(np.full(len(Sw), len(lblnames))); lblnames.append("BODY:" + nm)
    car = np.vstack(car_parts); car_lbl = np.concatenate(car_lbl)
    frag_names = []; frag_lbl = []; fragV = []
    for name, d in m.objs.items():
        if d["cls"] == "fragile":
            Sw = toV(sub[name]) if name in sub else d["Sw"]
            frag_names.append(name); frag_lbl.append(np.full(len(Sw), len(frag_names) - 1)); fragV.append(Sw)
    frag_lbl = np.concatenate(frag_lbl); fragV = np.vstack(fragV)
    cabV = np.vstack([toV(sub[name]) if name in sub else d["Sw"] for name, d in m.objs.items() if d["cls"] == "cable"])
    # crush the bars as in the pass criterion
    isbar = np.array([lblnames[l].startswith("BODY:BUMPER") for l in car_lbl])
    carB = np.vstack([m.to_B(car[isbar])])
    xf = G["X_front_out"]; proud = P_.BUMPER_PROUD
    xb = carB[:, 0]
    carB[:, 0] = xf + np.clip(xb - xf, 0, proud) * (proud - P_.DEFLECTION_BUMPER) / proud + np.minimum(xb - xf, 0)
    car_cr = car.copy(); car_cr[isbar] = toV(carB)
    res = K.sweep_set(m, D, G, P_, car_cr, car_lbl, fragV, frag_lbl, cabV, lblnames, frag_names, "redressed_routes_bumpers_crushed", crushed=True)
    # static clearance of each re-dressed tube to the body (B)
    clr = {}
    for nm, cl in sub.items():
        best = 1e9; part = None
        for pn, b in body.items():
            dist, p = K.min_dist_points_to_bvh(cl, b["bvh"], cap=6000, rng=rng)
            if dist < best:
                best, part = dist, pn
        clr[nm] = dict(min_mm=round(best, 2), part=part, note=routes[nm]["note"])
    res["route_clearance_to_body"] = clr
    res["routes_B"] = {nm: dict(poly=[[round(float(v), 1) for v in p] for p in r["poly"]], r=r["r"], note=r["note"]) for nm, r in routes.items()}
    # cable pass criterion (Astra's point): cable_raw - deflection >= 5 for every case
    cab_fail = [(s["kind"], s["dir"], s["cable_raw_mm"]) for s in res["sweeps"] if "cable_raw_mm" in s and s["cable_raw_mm"] - s["deflection"] < P_.CLEAR_FRONT_SIDE]
    res["summary"]["cable_rule_failed"] = len(cab_fail); res["summary"]["cable_rule_failed_dirs"] = cab_fail[:12]
    return res


