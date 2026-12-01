"""Envelope exploration for the car-look concepts (Fable, 2026-11-04). Headless Blender, CPU.
Writes car_look_v1/envelopes.json: heightmaps (max Z in B per 4 mm cell) of the chassis classes and the strict tyre envelope,
side/front silhouettes and object bboxes, so the body sections can be designed against the real car.
Usage: ./run_blender.sh out_bodywork/car_look_v1/explore_envelopes.py -- --variant astra"""
import sys, os, json, math, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import bpy
import numpy as np
import bodywork_params as P
import build_bodywork as BB

ROOT = os.path.dirname(os.path.dirname(HERE))


def strict_env(m):
    P.STEERING_LOCK_DEG = 35.0; P.WHEEL_BUMP = 15.0; P.WHEEL_DROOP = 10.0; P.TYRE_WIDEN = 3.2
    env = []
    for side in ("FL", "FR"):
        T0 = m.objs[f"Tyre_{side}_rubber"]["V"]; yc = T0[:, 1].mean()
        T = np.vstack([T0, T0 + np.array([0, 3.2 * np.sign(yc), 0]), T0 - np.array([0, 3.2 * np.sign(yc), 0])])
        hub = m.objs["Hub_carrier_front_L" if side == "FL" else "Hub_carrier_front_R"]["V"].mean(0)
        for a in np.linspace(-35, 35, 15):
            ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
            R = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
            Tr = (T - hub) @ R.T + hub
            for dz in (-10.0, 0.0, 15.0):
                env.append(Tr + np.array([0, 0, dz]))
    for side in ("RL", "RR"):
        T0 = m.objs[f"Tyre_{side}_rubber"]["V"]; yc = T0[:, 1].mean()
        T = np.vstack([T0, T0 + np.array([0, 3.2 * np.sign(yc), 0]), T0 - np.array([0, 3.2 * np.sign(yc), 0])])
        for dz in (-10.0, 0.0, 15.0):
            env.append(T + np.array([0, 0, dz]))
    return np.vstack(env)


def heightmap(Pts, cell, x0, x1, y0, y1):
    nx = int((x1 - x0) / cell) + 1; ny = int((y1 - y0) / cell) + 1
    H = np.full((nx, ny), -999.0)
    ix = np.floor((Pts[:, 0] - x0) / cell).astype(int); iy = np.floor((Pts[:, 1] - y0) / cell).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    np.maximum.at(H, (ix[ok], iy[ok]), Pts[ok, 2])
    return H


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", default="astra")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = ap.parse_args(argv)
    blend = os.path.join(ROOT, BB.VARIANT_BLEND[a.variant])
    bpy.ops.wm.open_mainfile(filepath=blend)
    m = BB.Model(2.0)
    D = BB.derive_keepouts(m)
    env = strict_env(m)
    cell = 4.0; x0, x1, y0, y1 = -130.0, 190.0, -110.0, 110.0
    out = dict(variant=a.variant, cell=cell, x0=x0, x1=x1, y0=y0, y1=y1, derived={k: v for k, v in D.items()})
    cls_pts = {}
    for n, d in m.objs.items():
        cls_pts.setdefault(d["cls"], []).append(d["S"])
    for c, L in cls_pts.items():
        Pts = np.vstack(L)
        out["hmap_" + c] = heightmap(Pts, cell, x0, x1, y0, y1).round(1).tolist()
    out["hmap_tyre_env"] = heightmap(env, cell, x0, x1, y0, y1).round(1).tolist()
    # side silhouette of the strict tyre envelope and of the chassis (hard+tub), per X cell: max Z and min Z, per |Y| band
    bands = [(0, 30), (30, 45), (45, 60), (60, 70), (70, 80), (80, 90), (90, 100), (100, 120)]
    sil = {}
    hard = np.vstack([d["S"] for d in m.objs.values() if d["cls"] in ("hard", "tub")])
    for nm, Pts in (("tyre_env", env), ("hard_tub", hard)):
        sil[nm] = {}
        for b0, b1 in bands:
            sel = Pts[(np.abs(Pts[:, 1]) >= b0) & (np.abs(Pts[:, 1]) < b1)]
            xs = np.arange(x0, x1, cell); zmax = []; zmin = []
            for xx in xs:
                s = sel[(sel[:, 0] >= xx) & (sel[:, 0] < xx + cell)]
                zmax.append(round(float(s[:, 2].max()), 1) if len(s) else None); zmin.append(round(float(s[:, 2].min()), 1) if len(s) else None)
            sil[nm][f"{b0}-{b1}"] = dict(x=xs.tolist(), zmax=zmax, zmin=zmin)
    out["silhouettes"] = sil
    out["objects"] = {n: dict(cls=d["cls"], bb=[d["bb"][0].round(1).tolist(), d["bb"][1].round(1).tolist()]) for n, d in m.objs.items()}
    out["tyre_env_bb"] = [env.min(0).round(1).tolist(), env.max(0).round(1).tolist()]
    # tyre centres (static) and the tail LED marker
    for side in ("FL", "FR", "RL", "RR"):
        V = m.objs[f"Tyre_{side}_rubber"]["V"]
        out[f"tyre_{side}_centre_B"] = V.mean(0).round(1).tolist(); out[f"tyre_{side}_bb"] = [V.min(0).round(1).tolist(), V.max(0).round(1).tolist()]
    for o in bpy.data.objects:
        if "tail" in o.name.lower() and "led" in o.name.lower():
            p = np.array([tuple(o.matrix_world.translation)]) * 1000.0
            out["tail_led_" + o.name] = m.to_B(p)[0].round(1).tolist()
    out["B2V"] = m.B2V_np.round(4).tolist()
    with open(os.path.join(HERE, f"envelopes_{a.variant}.json"), "w") as f:
        json.dump(out, f)
    print("[explore] written", {k: (len(v) if isinstance(v, list) else v) for k, v in out.items() if not k.startswith("hmap") and k not in ("silhouettes", "objects", "derived")})


main()
