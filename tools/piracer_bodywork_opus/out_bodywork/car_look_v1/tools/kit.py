"""Anchors read from the car model + the body kit used by every concept (Blender side). mm, vehicle frame V (see carlib)."""
import math, json, os
import numpy as np
import bpy
from mathutils import Vector, Matrix
import carlib as L

# strict motion screen = styled_v1's (build_styled.py): 35 deg lock, +15 / -10 travel, tyres +3.2 mm per side, 5 mm arch margin
LOCK_DEG = 35.0
BUMP = 15.0
DROOP = 10.0
TYRE_WIDEN = 3.2
ARCH_MARGIN = 5.0
FOV_H, FOV_V, FOV_MARGIN = 120.0, 80.0, 5.0
H_BAND_DEG = 10.0            # Family H: the hood may fill at most this much of the bottom of the 80 deg image height


def deck_transform(params):
    """B (plate top centre, deck axes) -> V, from the variant's resolved yaml (same formula as styled_v1's harness frame())."""
    d = params["dimensions"]
    g = lambda k: float(d[k]["value"]) if isinstance(d[k], dict) else float(d[k])
    a = math.radians(g("deck_pitch_deg")); r = math.radians(g("deck_roll_deg"))
    Ry = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    rot = Ry @ Rx
    origin = rot @ np.array([0, 0, 8.0]) + np.array([g("rear_pin_x") + 62.9 + g("deck_offset_x"), 0, g("deck_bottom_z")])
    M = np.eye(4); M[:3, :3] = rot; M[:3, 3] = origin
    return M


def anchors(objs, params):
    A = {}
    cl = bpy.data.objects["camera_link"]
    Mw = cl.matrix_world
    A["lens"] = [float(c) * 1000 for c in Mw.translation]
    R = np.array(Mw.to_3x3())
    A["cam_d"] = (R[:, 0] / np.linalg.norm(R[:, 0])).tolist()           # camera_link: x = optical axis
    A["cam_r"] = (-R[:, 1] / np.linalg.norm(R[:, 1])).tolist()          # y left -> right = -y
    A["cam_u"] = (R[:, 2] / np.linalg.norm(R[:, 2])).tolist()
    A["cam_pitch_deg"] = math.degrees(math.asin(-A["cam_d"][2]))
    ob = lambda n: objs[n]
    A["barrel_front_x"] = float(ob("Camera_lens_barrel")["hi"][0])
    A["barrel_apex"] = [A["barrel_front_x"], A["lens"][1], A["lens"][2]]
    A["cam_board_top"] = float(ob("Camera_Module_2_nominal_PCB")["hi"][2])
    up = ob("PiMount_front_exact_STL")
    A["upright_top"] = float(up["hi"][2]); A["upright_front_x"] = float(up["hi"][0]); A["upright_half_w"] = float(up["hi"][1])
    A["plate_top"] = float(ob("PiMount_plate_exact_STL")["hi"][2])
    A["plate_x"] = [float(ob("PiMount_plate_exact_STL")["lo"][0]), float(ob("PiMount_plate_exact_STL")["hi"][0])]
    A["plate_half_w"] = float(ob("PiMount_plate_exact_STL")["hi"][1])
    frag = [o for n, o in objs.items() if o["cls"] == "fragile" and not n.startswith(("Camera_", "CSI_"))]
    A["stack_top"] = float(max(o["hi"][2] for o in frag))
    A["stack_x"] = [float(min(o["lo"][0] for o in frag)), float(max(o["hi"][0] for o in frag))]
    A["stack_half_w"] = float(max(max(abs(o["lo"][1]), abs(o["hi"][1])) for o in frag))
    cab = [o for o in objs.values() if o["cls"] == "cable"]
    A["cable_top"] = float(max(o["hi"][2] for o in cab))
    rib = ob("CSI_white_16mm_ribbon")
    A["ribbon_half_w"] = float(max(abs(rib["lo"][1]), abs(rib["hi"][1])))
    led = ob("Tail_LED_body_ESTIMATE")
    A["tail_led"] = [float(led["lo"][0]), 0.5 * float(led["lo"][1] + led["hi"][1]), 0.5 * float(led["lo"][2] + led["hi"][2])]
    rear_items = [o for n, o in objs.items() if (o["cls"] in ("fragile", "mount", "cable") or (o["cls"] == "hard" and o["hi"][2] > 55))]
    A["rear_x"] = float(min(o["lo"][0] for o in rear_items))
    A["front_x"] = float(max(o["hi"][0] for o in rear_items))
    # tyres
    T = {}
    for w in ("FL", "FR", "RL", "RR"):
        t = ob(f"Tyre_{w}_pin_spikes")
        c = 0.5 * (t["lo"] + t["hi"])
        T[w] = dict(c=c.tolist(), R=float(0.5 * (t["hi"][2] - t["lo"][2])), H=float(0.5 * (t["hi"][1] - t["lo"][1]) + TYRE_WIDEN))
        if w[0] == "F":
            hc = ob("Hub_carrier_front_" + ("L" if w == "FL" else "R"))
            T[w]["pivot"] = (0.5 * (hc["lo"] + hc["hi"])).tolist()
    A["tyres"] = T
    A["axle_f_x"] = 0.5 * (T["FL"]["c"][0] + T["FR"]["c"][0]); A["axle_r_x"] = 0.5 * (T["RL"]["c"][0] + T["RR"]["c"][0])
    A["axle_z"] = T["FL"]["c"][2]; A["tyre_R"] = T["FL"]["R"]
    A["deck_B2V"] = deck_transform(params).tolist()
    return A


def tyre_poses(A):
    """List of (wheel, centre, axis) for the strict screen."""
    poses = []
    for w, t in A["tyres"].items():
        c0 = np.array(t["c"])
        if w[0] == "F":
            pv = np.array(t["pivot"])
            for a in np.linspace(-LOCK_DEG, LOCK_DEG, 15):
                ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
                Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
                c = (c0 - pv) @ Rz.T + pv; ax = Rz @ np.array([0, 1.0, 0])
                for dz in (-DROOP, 0.0, BUMP):
                    poses.append((w, c + [0, 0, dz], ax))
        else:
            for dz in (-DROOP, 0.0, BUMP):
                poses.append((w, c0 + [0, 0, dz], np.array([0, 1.0, 0])))
    return poses


def tyre_sdf(P, A, poses=None):
    """Min signed distance of points P (N,3) to the swept strict tyre envelope (cylinders), and the worst wheel."""
    poses = poses or tyre_poses(A)
    best = np.full(len(P), np.inf); who = np.empty(len(P), object)
    for w, c, ax in poses:
        R = A["tyres"][w]["R"]; H = A["tyres"][w]["H"]
        q = P - c; al = q @ ax; rad = np.linalg.norm(q - np.outer(al, ax), axis=1)
        dr = rad - R; dh = np.abs(al) - H
        out = np.sqrt(np.maximum(dr, 0) ** 2 + np.maximum(dh, 0) ** 2) + np.minimum(np.maximum(dr, dh), 0)
        m = out < best; best[m] = out[m]; who[m] = w
    return best, who


def envelope_xz(A, front=True, n=24):
    """(x, z) silhouette points of the swept tyre envelope (front or rear pair), all |y|."""
    pts = []
    for w, c, ax in tyre_poses(A):
        if (w[0] == "F") != front:
            continue
        R = A["tyres"][w]["R"]; H = A["tyres"][w]["H"]
        # two rim circles of the cylinder
        e1 = np.cross(ax, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.array([0, 0, 1.0])
        for s in (-H, H):
            for t in np.linspace(0, 2 * math.pi, n, endpoint=False):
                p = c + s * ax + R * (math.cos(t) * e1 + math.sin(t) * e2)
                pts.append((p[0], p[2], abs(p[1])))
    return np.array(pts)


def arch_needs(A):
    """Per axle: x range and top z of the envelope + margin, and the inner |y| of the envelope - margin (wheel-well depth)."""
    out = {}
    for key, front in (("F", True), ("R", False)):
        E = envelope_xz(A, front)
        out[key] = dict(x0=float(E[:, 0].min() - ARCH_MARGIN), x1=float(E[:, 0].max() + ARCH_MARGIN),
                        ztop=float(E[:, 1].max() + ARCH_MARGIN), yin=float(E[:, 2].min() - ARCH_MARGIN), pts=E)
    return out


# ================================================================================================================== the kit
class Kit:
    """Builds one concept's body in V (mm). Concepts call: solid/shell -> sill -> arches -> reliefs -> vents -> lights -> camera -> split."""

    def __init__(self, A, cid, family, colname, body_rgb, accent_rgb=(0.035, 0.035, 0.038)):
        self.A = A; self.cid = cid; self.family = family
        self.col = L.get_col(colname)
        lin = tuple(L.srgb2lin(c) for c in body_rgb)
        self.m_body = L.mat(f"{cid}_body", lin, 0.34, coat=0.15)
        self.m_inner = L.mat(f"{cid}_inner", tuple(0.5 * L.srgb2lin(c) for c in body_rgb), 0.6)
        self.m_accent = L.mat("acc_black", (0.010, 0.010, 0.012), 0.72, spec=0.25)
        self.m_glass = L.mat("acc_glass", (0.008, 0.011, 0.018), 0.30, spec=0.35)
        self.m_vent = L.mat("acc_vent", (0.008, 0.008, 0.009), 0.85, spec=0.2)
        self.m_lamp = L.mat("acc_lamp", (0.92, 0.92, 0.88), 0.15, emit=0.15)
        self.m_amber = L.mat("acc_amber", (0.95, 0.45, 0.05), 0.25, emit=0.2)
        self.m_tail = L.mat("acc_tail", (0.75, 0.03, 0.03), 0.2, emit=0.35)
        self.m_chrome = L.mat("acc_chrome", (0.8, 0.8, 0.82), 0.12, metal=1.0)
        self.vents = {}            # name -> (area mm2, "intake"/"exhaust", note)
        self.notes = {}
        self.arch = arch_needs(A)
        self.outer_specs = []      # (spec, mat) of the outer volume (for relief/bezel clipping)
        self.t_relief = 0.3        # glass panels key this far into the wall
        self.t_glass = 0.3         # and stand this far proud

    # ------------------------------------------------------------------ lofts
    def loft_spec(self, name, spec, off=0.0, mat=None, step=None):
        s = dict(spec)
        x0, x1 = float(s["x0"]), float(s["x1"])
        top = L.as_fn(s["top"]); wb = L.as_fn(s["wb"])
        wt = L.as_fn(s["wt"]) if "wt" in s else (lambda x, wb=wb, tb=float(s.get("tumble", 0.0)): wb(x) - tb)
        rt = L.as_fn(s.get("rt", 3.0)); rb = float(s.get("rb", 0.6)); zb = float(s.get("zb", -10.0))
        yc_f = L.as_fn(s.get("yc", 0.0))
        if off > 0:
            ox0 = (x0 - 6.0) if s.get("open0") else x0 + off * s.get("end0", 1.0)
            ox1 = (x1 + 6.0) if s.get("open1") else x1 - off * s.get("end1", 1.0)
            top_e = L.erode(top, x0, x1, off); wb_e = L.erode(wb, x0, x1, off * 1.04); wt_e = L.erode(wt, x0, x1, off * 1.04)
            top_f, wb_f, wt_f = top_e, wb_e, wt_e
            rt_f = lambda x: np.maximum(rt(x) - off, 0.5)
            zb_f = zb - 8.0
            x0, x1 = ox0, ox1
        elif off < 0:
            g = -off
            top_f = L.dilate(top, x0, x1, g); wb_f = L.dilate(wb, x0, x1, g); wt_f = L.dilate(wt, x0, x1, g)
            rt_f = lambda x: rt(x) + g
            zb_f = zb - 1.0
            x0, x1 = x0 - g * 0.98, x1 + g * 0.98
        else:
            top_f, wb_f, wt_f, rt_f, zb_f = top, wb, wt, rt, zb
        stp = step or float(s.get("step", 2.0))
        fine = np.arange(x0, x1 + 1e-6, 0.25)
        tv = top_f(fine); wv = wb_f(fine)
        xs = [x0]; last = 0
        for i in range(1, len(fine)):
            if fine[i] - xs[-1] >= stp - 1e-9 or abs(tv[i] - tv[last]) > 1.2 or abs(wv[i] - wv[last]) > 1.2:
                xs.append(float(fine[i])); last = i
        if xs[-1] < x1 - 1e-6:
            xs.append(x1)
        st = []
        for x in xs:
            a = float(wb_f(x)); b = float(min(wt_f(x), a + 6)); zt = float(top_f(x))
            st.append((x, L.box_section(max(a, 0.6), max(b, 0.6), zb_f, max(zt, zb_f + 1.0), rb, float(rt_f(x)), yc=float(yc_f(x)))))
        return L.loft(name, st, self.col, mat or self.m_body)

    def shell(self, parts):
        """parts: list of (name, spec, wall t). Outer union minus inner union (each loft offset by its own t). Returns the shell."""
        outs = []; ins = []
        for nm, spec, t in parts:
            outs.append(self.loft_spec(nm + "_o", spec, 0.0, self.m_body))
            ins.append(self.loft_spec(nm + "_i", spec, t, self.m_inner))
            self.outer_specs.append((nm, spec))
        outer = L.union_all(self.cid + "_outer", outs)
        self.outer_keep = L.copy_obj(outer, self.cid + "_outer_keep")
        inner = L.union_all(self.cid + "_inner", ins)
        L.boolean(outer, inner, "DIFFERENCE")
        outer.name = self.cid + "_shell"
        L.log(self.cid, "shell", L.is_manifold(outer))
        return outer

    def add_solid(self, body, name, spec, t=None, mat=None, hollow=True):
        """Union an extra volume (flare, pod, scoop, rail): hollow (inner offset t, open below) or solid."""
        o = self.loft_spec(name + "_o", spec, 0.0, mat or self.m_body)
        keep = L.copy_obj(o, name + "_keep")
        L.boolean(self.outer_keep, keep, "UNION")
        self.outer_specs.append((name, spec))
        if hollow and t:
            i = self.loft_spec(name + "_i", spec, t, self.m_inner)
            L.boolean(o, i, "DIFFERENCE")
        L.boolean(body, o, "UNION")
        return body

    def add_obj(self, body, o, keep_outer=True):
        if keep_outer:
            L.boolean(self.outer_keep, L.copy_obj(o, o.name + "_k"), "UNION")
        L.boolean(body, o, "UNION")
        return body

    def carve_inside(self, body, spec_or_obj):
        """Remove a volume (e.g. a cavity extension) from the body."""
        o = spec_or_obj if not isinstance(spec_or_obj, dict) else self.loft_spec("carve", spec_or_obj, 0.0, self.m_inner)
        L.boolean(body, o, "DIFFERENCE")
        return body

    # ------------------------------------------------------------------ cuts
    def sill(self, body, line, mat=None):
        """Open the bottom: remove everything below the side-view line [(x, z), ...] (all y)."""
        xs = [p[0] for p in line]
        poly = [(xs[0] - 50, -200)] + [(xs[0] - 50, line[0][1])] + list(line) + [(xs[-1] + 50, line[-1][1]), (xs[-1] + 50, -200)]
        c = L.prism("sillcut", "y", poly, -300, 300, self.col, mat or self.m_inner)
        L.boolean(body, c, "DIFFERENCE")
        return body

    def arches(self, body, style="round", extra_top=0.0, n=2.4, front_ax=None, rear_ax=None, rear_open=False, mat=None):
        """Wheel arches: a styled (x, z) shape per axle that contains the strict envelope + margin, extruded from the
        envelope's inner |y| outward on both sides."""
        out = {}
        for key in ("F", "R"):
            need = self.arch[key]
            E = need["pts"]
            cx = self.A["axle_f_x"] if key == "F" else self.A["axle_r_x"]
            cz = self.A["axle_z"]
            P = E[:, :2]
            # inflate the envelope silhouette by the margin (+0.5 for the polygon chords), keep the upper half
            ang = np.linspace(0, 2 * math.pi, 24, endpoint=False)
            Pi = (P[:, None, :] + (ARCH_MARGIN + 0.5) * np.stack([np.cos(ang), np.sin(ang)], 1)[None]).reshape(-1, 2)
            Pi = Pi[Pi[:, 1] > cz]
            dxs = np.abs(Pi[:, 0] - cx); dzs = Pi[:, 1] - cz
            fixed_ax = front_ax if key == "F" else rear_ax
            best = None
            for ax in ([fixed_ax] if fixed_ax else np.arange(dxs.max() + 0.5, dxs.max() + 40, 0.5)):
                if dxs.max() >= ax:
                    continue
                azn = float((dzs / (1 - (dxs / ax) ** n) ** (1.0 / n)).max())
                azn = max(azn, need["ztop"] + extra_top - cz)
                cost = azn + 0.6 * ax
                if best is None or cost < best[0]:
                    best = (cost, ax, azn)
            _, ax, az = best
            ztop = cz + az
            poly = L.superellipse(cx, cz, ax, az, n, seg=72, z_floor=-60.0)
            if key == "R" and rear_open:
                poly = [(min(p[0], cx) if p[0] < cx else p[0], p[1]) for p in poly]
            yin = need["yin"]
            for s in (1, -1):
                c = L.prism(f"arch_{key}{s}", "y", poly, s * yin, s * 300, self.col, mat or self.m_inner)
                L.boolean(body, c, "DIFFERENCE")
            out[key] = dict(cx=round(cx, 1), ax=round(ax, 1), top=round(ztop, 1), yin=round(yin, 1), n=n)
        self.notes["arches"] = out
        return body

    def shrunk(self):
        """Outer volume offset inward by the relief depth (built once)."""
        if getattr(self, "_shrunk", None) is None:
            objs = [self.loft_spec(nm + "_s", spec, self.t_relief, self.m_inner) for nm, spec in self.outer_specs]
            self._shrunk = L.union_all(self.cid + "_shrunk", objs)
        return self._shrunk

    def grown(self):
        """Outer volume offset outward by the glass relief height (built once, glass material)."""
        if getattr(self, "_grown", None) is None:
            objs = [self.loft_spec(nm + "_g", spec, -self.t_glass, self.m_glass) for nm, spec in self.outer_specs]
            self._grown = L.union_all(self.cid + "_grown", objs)
        return self._grown

    def glass(self, body, axis, poly, a0, a1, mat=None, name="glass"):
        """A window as relief: a panel t_glass proud of the skin inside the prism (axis, poly, a0..a1), keyed 0.3 mm into the wall
        (union), so the 1.6 mm wall is never thinned. Prints as a colour-change layer / inlay, or paint."""
        c = L.prism(name, axis, poly, a0, a1, self.col, mat or self.m_glass)
        L.boolean(c, L.copy_obj(self.grown(), "gr_tmp"), "INTERSECT")
        L.boolean(c, L.copy_obj(self.shrunk(), "sh_tmp"), "DIFFERENCE")
        if len(c.data.polygons):
            lo, hi = L.bbox(c)
            L.log(f"glass {name}: {len(c.data.polygons)} faces, bbox {np.round(lo, 1).tolist()} .. {np.round(hi, 1).tolist()}")
        else:
            L.log(f"glass {name}: EMPTY")
        if len(c.data.polygons):
            for p in c.data.polygons:
                p.material_index = 0
            c.data.materials.clear(); c.data.materials.append(mat or self.m_glass)
            L.boolean(body, c, "UNION")
        else:
            bpy.data.objects.remove(c, do_unlink=True)
        return body

    def relief(self, body, axis, poly, a0, a1, mat, name="relief"):
        return self.glass(body, axis, poly, a0, a1, mat, name)

    def slots(self, body, name, axis, rects, a0, a1, kind, note="", mat=None):
        """Through-vents: rectangles (u0, u1, v0, v1) in the plane normal to axis, cut from a0 to a1. Area counted (throat)."""
        area = 0.0
        for i, (u0, u1, v0, v1) in enumerate(rects):
            c = L.prism(f"{name}_{i}", axis, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], a0, a1, self.col, mat or self.m_vent)
            L.boolean(body, c, "DIFFERENCE")
            area += (u1 - u0) * (v1 - v0)
        k = name
        prev = self.vents.get(k, (0.0, kind, note))
        self.vents[k] = (prev[0] + area, kind, note)
        return body

    def lens(self, body, name, axis, poly, a0, a1, mat):
        """A raised lamp lens / badge (union)."""
        c = L.prism(name, axis, poly, a0, a1, self.col, mat)
        L.boolean(body, c, "UNION")
        return body

    # ------------------------------------------------------------------ camera
    def cutter_angles(self):
        if self.family == "C":
            return FOV_H / 2 + FOV_MARGIN + 0.3, FOV_V / 2 + FOV_MARGIN + 0.3, FOV_V / 2 + FOV_MARGIN + 0.3
        return FOV_H / 2 + FOV_MARGIN + 0.3, FOV_V / 2 + FOV_MARGIN + 0.3, FOV_V / 2 - H_BAND_DEG + 0.3

    def camera(self, body, bezel_t=2.4, bezel_len=60.0, bezel_mat=None):
        """Bezel funnel (walls along the view pyramid, bezel_t thick, clipped inside the outer volume) + the mouth cut."""
        A = self.A
        Ac = dict(A);
        h, vu, vd = self.cutter_angles()
        x0 = A["barrel_front_x"] + 5.0
        x1 = A["lens"][0] + bezel_len
        fo = L.pyramid_solid("bezel_o", Ac, x0, x1, h, vu, vd, self.col, bezel_mat or self.m_accent, off=bezel_t, apex_back=0.5)
        fi = L.pyramid_solid("bezel_i", Ac, x0 - 1, x1 + 1, h, vu, vd, self.col, bezel_mat or self.m_accent, off=0.0, apex_back=0.5)
        L.boolean(fo, fi, "DIFFERENCE")
        L.boolean(fo, L.copy_obj(self.shrunk(), "ok_tmp"), "INTERSECT")      # ends 0.3 mm inside the skin: merges cleanly
        if len(fo.data.polygons):
            L.boolean(body, fo, "UNION")
        cut = L.pyramid_solid("mouth", Ac, A["lens"][0] - 0.6, A["lens"][0] + 400, h, vu, vd, self.col, bezel_mat or self.m_accent, off=0.0, apex_back=0.5)
        L.boolean(body, cut, "DIFFERENCE")
        self.notes["mouth_cutter_deg"] = dict(h=h, v_up=vu, v_down=vd, apex_back=0.5)
        return body

    # ------------------------------------------------------------------ parts
    def split(self, body, xs, gap=0.4, names=("REAR", "FRONT")):
        """Cut at the panel line x = xs (a 0.4 mm seam): returns {name: obj}."""
        big = 2000
        r = L.copy_obj(body, f"{self.cid}_{names[0]}")
        L.boolean(r, L.box("cr", -big, xs - gap / 2, -big, big, -big, big, self.col, self.m_body), "INTERSECT")
        f = body; f.name = f"{self.cid}_{names[1]}"
        L.boolean(f, L.box("cf", xs + gap / 2, big, -big, big, -big, big, self.col, self.m_body), "INTERSECT")
        return {names[0]: r, names[1]: f}

    def split_z(self, obj, zs, gap=0.4, names=("LOWER", "ROOF")):
        big = 2000
        u = L.copy_obj(obj, f"{self.cid}_{names[1]}")
        L.boolean(u, L.box("cu", -big, big, -big, big, zs + gap / 2, big, self.col, self.m_body), "INTERSECT")
        L.boolean(obj, L.box("cl", -big, big, -big, big, -big, zs - gap / 2, self.col, self.m_body), "INTERSECT")
        obj.name = f"{self.cid}_{names[0]}"
        return {names[0]: obj, names[1]: u}

    def split_above(self, obj, line, gap=0.4, name="ROOF"):
        """Cut off everything above the side-view line [(x, z)...] (all y) as a separate part (e.g. a two-tone roof panel)."""
        def region(dz):
            xs = [p[0] for p in line]
            return [(xs[0] - 80, line[0][1] + dz)] + [(x, z + dz) for x, z in line] + [(xs[-1] + 80, line[-1][1] + dz), (xs[-1] + 80, 500), (xs[0] - 80, 500)]
        up = L.copy_obj(obj, f"{self.cid}_{name}")
        L.boolean(up, L.prism("ra", "y", region(gap / 2), -300, 300, self.col, self.m_body), "INTERSECT")
        L.boolean(obj, L.prism("rb", "y", region(-gap / 2), -300, 300, self.col, self.m_body), "DIFFERENCE")
        return up

    def bumper(self, name, spec, t=2.4, mat=None):
        """Separate accent part: hollow loft (open at the end flagged open0/open1)."""
        o = self.loft_spec(name + "_o", spec, 0.0, mat or self.m_accent)
        i = self.loft_spec(name + "_i", spec, t, mat or self.m_accent)
        L.boolean(o, i, "DIFFERENCE")
        o.name = f"{self.cid}_{name}"
        return o

    def cleanup(self):
        for nm in ("outer_keep", "_shrunk", "_grown"):
            o = getattr(self, nm, None)
            if o is not None and o.name in bpy.data.objects:
                bpy.data.objects.remove(o, do_unlink=True)
