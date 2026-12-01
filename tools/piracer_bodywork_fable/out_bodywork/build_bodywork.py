"""PiRacer protective bodywork, Fable design. Headless Blender 5.2, CPU.
Usage (from the workspace root):
  ./run_blender.sh out_bodywork/build_bodywork.py -- --variant astra|fable|roll4 [--no-render] [--no-checks]
Loads model/<variant>/piracer_merged.blend (read-only), derives the keep-outs from its objects, builds the bodywork in the body frame B
(plate top centre, X fwd, Y left, Z up, mm), places it on the car, exports STLs (print orientation), GLB, the on-car STL, runs the
checks and the renders. Every constant lives in bodywork_params.py (tagged); everything derived from the model is tagged DERIVED in checks.json.
"""
import sys, os, json, math, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import bpy
import numpy as np
from mathutils import Vector, Matrix
import bodywork_params as P
import bodywork_csg as C

ROOT = os.path.dirname(HERE)
VARIANT_BLEND = {"astra": "model/out/piracer_merged.blend", "fable": "model/out_fable/piracer_merged.blend",
                 "roll4": "model/out_roll4/piracer_merged.blend"}
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print("[bw]", s, flush=True)
    LOG.append(s)


# ----------------------------------------------------------------------------------------------------------------------- model access
def obj_points_world_mm(o, dg):
    """Evaluated mesh vertices in world mm (numpy Nx3) and the triangle list (for surface sampling)."""
    oe = o.evaluated_get(dg)
    me = oe.to_mesh()
    if me is None or len(me.vertices) == 0:
        oe.to_mesh_clear()
        return None, None
    M = oe.matrix_world
    V = np.array([tuple(M @ v.co) for v in me.vertices], dtype=float) * 1000.0
    me.calc_loop_triangles()
    T = np.array([tuple(t.vertices) for t in me.loop_triangles], dtype=int) if len(me.loop_triangles) else np.zeros((0, 3), int)
    oe.to_mesh_clear()
    return V, T


def sample_surface(V, T, spacing, rng):
    """Vertices + random points on triangles at ~spacing (area / spacing^2 points per triangle)."""
    if T is None or len(T) == 0:
        return V
    A, B, Cc = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(B - A, Cc - A), axis=1)
    n = np.ceil(area / (spacing * spacing)).astype(int)
    n = np.clip(n, 0, 4000)
    tot = int(n.sum())
    if tot == 0:
        return V
    idx = np.repeat(np.arange(len(T)), n)
    r1 = np.sqrt(rng.random(tot)); r2 = rng.random(tot)
    pts = (1 - r1)[:, None] * A[idx] + (r1 * (1 - r2))[:, None] * B[idx] + (r1 * r2)[:, None] * Cc[idx]
    return np.vstack([V, pts])


FRAGILE_PREFIX = ("Pi_", "Raspberry_Pi", "HAT_", "Waveshare", "GPIO_pin", "Camera_", "CSI_", "Plug_JR", "Jumper_housing", "Balance_JST")
TUB_PREFIX = ("LiPo", "Battery_", "ESC_", "Steering_servo")
TYRE_PREFIX = ("Tyre_", "Rim_", "Axle_")
EXCLUDE_PREFIX = ("COLLISION_", "Studio", "Exploded", "Label", "Guide", "anchor_", "Fill_", "Key_", "Rim_strip")
EXCLUDE_COLL = ("90_COLLISION", "99_STUDIO", "Exploded_guides", "03_LINKS_ANCHORS_AND_ESTIMATES")


def classify(o):
    n = o.name
    cols = [c.name for c in o.users_collection]
    if o.type not in ("MESH", "CURVE"):
        return None
    if any(c in EXCLUDE_COLL for c in cols) or n.startswith(EXCLUDE_PREFIX):
        return None
    if "Wiring_documented_nets" in cols and o.type == "CURVE":
        return "cable"
    if n.startswith(FRAGILE_PREFIX) or "Jumper_housing" in n:
        return "fragile"
    if n.startswith(TUB_PREFIX):
        return "tub"
    if n.startswith(TYRE_PREFIX):
        return "tyre"
    return "hard"


class Model:
    """The car model as point clouds in B (mm) with per-object bboxes."""

    def __init__(self, spacing):
        self.dg = bpy.context.evaluated_depsgraph_get()
        self.rng = np.random.default_rng(7)
        self.objs = {}       # name -> dict(cls, V (B mm), S (surface samples B mm), bb)
        self.frame()
        for o in list(bpy.data.objects):
            cls = classify(o)
            if cls is None:
                continue
            V, T = obj_points_world_mm(o, self.dg)
            if V is None:
                continue
            S = sample_surface(V, T, spacing, self.rng)
            Vb = self.to_B(V); Sb = self.to_B(S)
            self.objs[o.name] = dict(cls=cls, V=Vb, S=Sb, Vw=V, Sw=S, bb=(Vb.min(0), Vb.max(0)), bbw=(V.min(0), V.max(0)))
        log(f"model: {len(self.objs)} objects; classes: " + ", ".join(f"{c}={sum(1 for v in self.objs.values() if v['cls']==c)}" for c in ("fragile", "cable", "tub", "tyre", "hard")))

    def frame(self):
        """Body frame = the model's fitted deck pose (build_merged.deck_matrix: R = Ry(-pitch) Rx(roll), t = (rear_pin_x + 62.9 +
        deck_offset_x, 0, deck_bottom_z)), origin at the plate's top-face centre (plate CAD (0,0,16) -> deck (0,0,8)). The five pose
        values are read from the variant's resolved model/<v>/piracer_params.yaml (DERIVED); the plate mesh is used as a cross-check."""
        ypath = os.path.join(os.path.dirname(bpy.data.filepath), "piracer_params.yaml")   # the resolved file is JSON-formatted
        dims = json.load(open(ypath))["dimensions"]
        vals = {k: float(dims[k]["value"]) for k in ("deck_pitch_deg", "deck_roll_deg", "rear_pin_x", "deck_offset_x", "deck_bottom_z")}
        self.deck_pose = vals
        a = math.radians(vals["deck_pitch_deg"]); r = math.radians(vals["deck_roll_deg"])
        Ry = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]])
        Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
        R = Ry @ Rx
        t = np.array([vals["rear_pin_x"] + 62.9 + vals["deck_offset_x"], 0.0, vals["deck_bottom_z"]])
        o = R @ np.array([0, 0, 8.0]) + t
        self.B2V_np = np.eye(4); self.B2V_np[:3, :3] = R; self.B2V_np[:3, 3] = o
        self.V2B_np = np.linalg.inv(self.B2V_np)
        self.B2V = Matrix(self.B2V_np.tolist()); self.V2B = Matrix(self.V2B_np.tolist())
        # cross-check against the plate mesh: its top-face centre and normal
        V, T = obj_points_world_mm(bpy.data.objects["PiMount_plate_exact_STL"], self.dg)
        Vb = self.to_B(V)
        top = Vb[Vb[:, 2] > Vb[:, 2].max() - 0.3]
        self.frame_check = dict(plate_top_mean_B=top.mean(0).round(3).tolist(), plate_bb_B=[Vb.min(0).round(2).tolist(), Vb.max(0).round(2).tolist()])
        log("body frame: deck pose", vals, "origin (vehicle mm):", o.round(2).tolist(), "check plate top in B:", self.frame_check)

    def to_B(self, Pw):
        R = self.V2B_np[:3, :3]; t = self.V2B_np[:3, 3]
        return Pw @ R.T + t

    def to_V(self, Pb):
        R = self.B2V_np[:3, :3]; t = self.B2V_np[:3, 3]
        return Pb @ R.T + t

    def cloud(self, cls=None, names=None, surface=True, pred=None):
        out = []
        for n, d in self.objs.items():
            if cls is not None and d["cls"] not in (cls if isinstance(cls, (tuple, list)) else (cls,)):
                continue
            if names is not None and not any(n.startswith(p) for p in names):
                continue
            if pred is not None and not pred(n, d):
                continue
            out.append(d["S"] if surface else d["V"])
        return np.vstack(out) if out else np.zeros((0, 3))

    def bb(self, prefixes):
        mins, maxs = [], []
        for n, d in self.objs.items():
            if any(n.startswith(p) for p in prefixes):
                mins.append(d["bb"][0]); maxs.append(d["bb"][1])
        if not mins:
            return None
        return np.min(np.array(mins), 0), np.max(np.array(maxs), 0)


# ----------------------------------------------------------------------------------------------------------------------- derive
def derive_keepouts(m):
    """Every geometric driver of the design, read from the model objects (tag DERIVED)."""
    D = {}
    plate = m.objs["PiMount_plate_exact_STL"]["bb"]
    D["plate_bb_B"] = [plate[0].round(2).tolist(), plate[1].round(2).tolist()]
    D["plate_half_w"] = float(plate[1][1])                   # should be 53.75 (CAD)
    D["plate_x"] = [float(plate[0][0]), float(plate[1][0])]
    # Pi/HAT stack rigid parts (fragile class, behind the taper start)
    stackpred = lambda n, d: d["cls"] == "fragile" and not n.startswith(("Camera_", "CSI_"))
    S = m.cloud(pred=stackpred)
    D["stack_bb"] = [S.min(0).round(2).tolist(), S.max(0).round(2).tolist()]
    D["stack_rigid_top"] = float(S[:, 2].max())
    D["stack_y"] = [float(S[:, 1].min()), float(S[:, 1].max())]
    D["stack_x"] = [float(S[:, 0].min()), float(S[:, 0].max())]
    # ports
    usb = m.bb(("Pi_USB2_stack", "Pi_USB3_stack", "Pi_Ethernet_RJ45"))
    D["side_ports_bb"] = [usb[0].round(2).tolist(), usb[1].round(2).tolist()]
    rear = m.bb(("Pi_USB_C", "Pi_micro_HDMI", "Pi_audio_jack"))
    D["rear_ports_bb"] = [rear[0].round(2).tolist(), rear[1].round(2).tolist()]
    D["rear_port_face_x"] = float(rear[0][0])
    D["usb_c_y"] = [float(v) for v in m.objs["Pi_USB_C"]["bb"][0][1:2]] + [float(m.objs["Pi_USB_C"]["bb"][1][1])]
    D["hdmi_y"] = [float(min(m.objs["Pi_micro_HDMI_0"]["bb"][0][1], m.objs["Pi_micro_HDMI_1"]["bb"][0][1])),
                   float(max(m.objs["Pi_micro_HDMI_0"]["bb"][1][1], m.objs["Pi_micro_HDMI_1"]["bb"][1][1]))]
    D["audio_y"] = [float(m.objs["Pi_audio_jack"]["bb"][0][1]), float(m.objs["Pi_audio_jack"]["bb"][1][1])]
    pcb = m.objs["Raspberry_Pi_4_PCB_85x56_transverse"]["bb"]
    D["pi_pcb_bb"] = [pcb[0].round(2).tolist(), pcb[1].round(2).tolist()]
    # cable loops above the stack
    Cc = m.cloud(cls="cable", pred=lambda n, d: True)
    inside = Cc[(Cc[:, 0] < P.TAPER_START_X) & (np.abs(Cc[:, 1]) < D["plate_half_w"] + 5)]
    D["cable_top_in_cage"] = float(inside[:, 2].max()) if len(inside) else D["stack_rigid_top"]
    D["cable_y_max_in_cage"] = float(inside[:, 1].max()) if len(inside) else 0.0
    # camera
    glass = m.objs["Camera_lens_glass"]; barrel = m.objs["Camera_lens_barrel"]; pcbc = m.objs["Camera_Module_2_nominal_PCB"]
    gc = glass["V"].mean(0); pc = pcbc["V"].mean(0)
    axis = gc - pc; axis /= np.linalg.norm(axis)
    D["camera_axis_B"] = axis.round(5).tolist()
    D["camera_pitch_deg"] = float(math.degrees(math.atan2(-axis[2], math.hypot(axis[0], axis[1]))))
    D["camera_yaw_deg"] = float(math.degrees(math.atan2(axis[1], axis[0])))
    proj = barrel["V"] @ axis
    apex = barrel["V"][np.argmax(proj)]
    # apex = centre of the barrel's front ring: take the mean of the 10% most-forward barrel points
    front = barrel["V"][proj > proj.max() - 0.6]
    apex = front.mean(0)
    D["lens_apex_B"] = apex.round(3).tolist()
    D["lens_front_x"] = float(barrel["bb"][1][0])
    cam = m.cloud(names=("Camera_",))
    D["camera_bb"] = [cam.min(0).round(2).tolist(), cam.max(0).round(2).tolist()]
    # front bracket upright (the part of the PiMount front CAD ahead of the camera board's rear face minus a bit)
    fr = m.objs["PiMount_front_exact_STL"]["S"]
    up = fr[fr[:, 0] > cam.min(0)[0] - 3.0]
    D["upright_bb"] = [up.min(0).round(2).tolist(), up.max(0).round(2).tolist()]
    D["upright_top"] = float(up[:, 2].max()); D["upright_half_w"] = float(max(-up[:, 1].min(), up[:, 1].max()))
    D["upright_x"] = [float(up[:, 0].min()), float(up[:, 0].max())]
    D["front_bracket_bb"] = [fr.min(0).round(2).tolist(), fr.max(0).round(2).tolist()]
    rb = m.objs["PiMount_back_exact_STL"]["bb"]
    D["rear_bracket_bb"] = [rb[0].round(2).tolist(), rb[1].round(2).tolist()]
    ad = m.objs["PiMount_adapter_exact_STL"]["bb"]
    D["adapter_bb"] = [ad[0].round(2).tolist(), ad[1].round(2).tolist()]
    # tyres: front tyre envelope under steering lock and bump (about the hub carrier's vertical axis), in B
    env = []
    for side in ("FL", "FR"):
        T = m.objs[f"Tyre_{side}_rubber"]["V"]
        hub = m.objs["Hub_carrier_front_L" if side == "FL" else "Hub_carrier_front_R"]["V"].mean(0)
        for a in np.linspace(-P.STEERING_LOCK_DEG, P.STEERING_LOCK_DEG, 11):
            ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
            R = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
            Tr = (T - hub) @ R.T + hub
            for dz in (-P.WHEEL_DROOP, 0.0, P.WHEEL_BUMP):
                env.append(Tr + np.array([0, 0, dz]))
    env = np.vstack(env)
    D["front_tyre_envelope_bb"] = [env.min(0).round(2).tolist(), env.max(0).round(2).tolist()]
    zone = env[np.abs(env[:, 1]) < D["plate_half_w"] + 12]
    D["tyre_envelope_top_inboard_of_|y|<66"] = float(zone[:, 2].max()) if len(zone) else None
    D["tyre_envelope_x_inboard"] = [float(zone[:, 0].min()), float(zone[:, 0].max())] if len(zone) else None
    m.tyre_env = env
    # shocks / towers top (B) under the mid-section
    sh = m.cloud(names=("Shock_", "Tower_"))
    D["shock_tower_top"] = float(sh[:, 2].max())
    # ground (vehicle z = 0) in B: the plate top height
    D["plate_top_vehicle_z"] = float(m.B2V_np[2, 3])
    D["ground_z_B_at_origin"] = -D["plate_top_vehicle_z"]
    return D


# ----------------------------------------------------------------------------------------------------------------------- geometry
def design(D):
    """Turn the derived numbers + params into the design dimensions (B)."""
    G = {}
    G["W"] = max(D["plate_half_w"] + P.FOOT_GAP, D["stack_y"][1] + P.STANDOFF_SIDE, -D["stack_y"][0] + P.STANDOFF_SIDE)   # inner half width (cage)
    G["W_out"] = G["W"] + P.WALL
    G["X_rear_in"] = D["rear_port_face_x"] - P.STANDOFF_REAR
    G["X_rear_out"] = G["X_rear_in"] - P.WALL_LOADED
    G["Z_roof_in"] = max(D["stack_rigid_top"] + P.STANDOFF_ROOF, D["cable_top_in_cage"] + P.CABLE_LOOP_CLEAR)
    G["Z_roof_out"] = G["Z_roof_in"] + P.WALL_ROOF
    G["Wn"] = D["upright_half_w"] + P.NOSE_WALL_GAP            # nose inner half width
    G["Wn_out"] = G["Wn"] + getattr(P, "WALL_NOSE", P.WALL)
    G["X_front_out"] = max(D["lens_front_x"] + P.FRONT_WALL_AHEAD_OF_LENS, D["upright_x"][1] + P.NOSE_WALL_GAP + P.WALL_LOADED)
    G["X_front_in"] = G["X_front_out"] - getattr(P, "FACE_WALL", P.WALL_LOADED)
    G["front_wall_ahead_of_lens_actual"] = G["X_front_out"] - D["lens_front_x"]
    G["profile"] = getattr(P, "PROFILE", "first")
    if G["profile"] == "merged":
        G["FACE_SPLIT"] = G["X_front_in"] - P.FACE_SPLIT_BACK
    G["Z_nose_in"] = D["upright_top"] + P.NOSE_ROOF_CLEAR
    G["Z_nose_out"] = G["Z_nose_in"] + P.WALL_ROOF
    G["X_ramp0"] = P.TAPER_END_X - P.ROOF_RAMP_X
    G["X_ramp1"] = P.TAPER_END_X
    G["Z_foot"] = P.SLIP + 0.1                                 # wall foot above the plate top
    # wheel arch (mid-section lower edge over the swept tyres)
    arch = D["tyre_envelope_top_inboard_of_|y|<66"]
    G["arch_z"] = (arch + P.WHEEL_ARCH_MARGIN) if arch is not None else -99
    G["arch_x"] = D["tyre_envelope_x_inboard"] or [0, 0]
    G["need_arch"] = G["arch_z"] > P.MID_BOTTOM_Z
    # mouth analytic
    G["mouth_d"] = P.FRONT_WALL_AHEAD_OF_LENS
    return G


def plan_polygon(G):
    """Outer plan outline, CCW, closed (full polygon)."""
    xr, xf, W, Wn = G["X_rear_out"], G["X_front_out"], G["W_out"], G["Wn_out"]
    half = [(xr, -W), (P.TAPER_START_X, -W), (P.TAPER_END_X, -Wn), (xf, -Wn), (xf, Wn), (P.TAPER_END_X, Wn), (P.TAPER_START_X, W), (xr, W)]
    return half


def plan_edge_thickness(G, t_wall, t_loaded, t_rear=None):
    # edges: 0 rear->taper (right wall), 1 taper (right), 2 nose right, 3 front, 4 nose left, 5 taper left, 6 left wall, 7 rear wall
    t_rear = t_loaded if t_rear is None else t_rear
    t_nose = getattr(P, "WALL_NOSE", t_wall); t_face = getattr(P, "FACE_WALL", t_loaded)
    return [t_wall, t_wall, t_nose, t_face, t_nose, t_wall, t_wall, t_rear]


def roof_profile(G, drop=0.0):
    """Closed XZ polygon under the roof line (lowered by 'drop'), CCW seen from -Y... we recalc normals anyway."""
    zc, zn = G["Z_roof_out"] - drop, G["Z_nose_out"] - drop
    x0, x1 = G["X_rear_out"] - 30, G["X_front_out"] + 40
    zlow = -200
    return [(x0, zlow), (x1, zlow), (x1, zn), (G["X_ramp1"], zn), (G["X_ramp0"], zc), (x0, zc)]


def fov_pyramid(D, length=260.0):
    """Solid pyramid from the lens apex: FOV + margin, in B."""
    apex = np.array(D["lens_apex_B"])
    ax = np.array(D["camera_axis_B"])
    up0 = np.array([0, 0, 1.0])
    right = np.cross(ax, up0); right /= np.linalg.norm(right)
    up = np.cross(right, ax); up /= np.linalg.norm(up)
    th = math.tan(math.radians(P.FOV_H_DEG / 2 + P.FOV_MARGIN_DEG))
    tv = math.tan(math.radians(P.FOV_V_DEG / 2 + P.FOV_MARGIN_DEG))
    corners = []
    for sy, sz in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        corners.append(tuple(apex + length * (ax + sy * th * right + sz * tv * up)))
    v = [tuple(apex)] + corners
    f = [(1, 2, 3, 4), (0, 2, 1), (0, 3, 2), (0, 4, 3), (0, 1, 4)]
    o = C.mesh_object("FOV_pyramid", v, f)
    C.recalc_normals(o)
    return o


def dbg(step, o):
    (x0, x1), (y0, y1), (z0, z1) = C.bbox(o)
    log(f"  step {step}: vol {C.volume_mm3(o)/1000:.2f} cm3 bbox x[{x0:.1f},{x1:.1f}] y[{y0:.1f},{y1:.1f}] z[{z0:.1f},{z1:.1f}] verts {len(o.data.vertices)} mods {len(o.modifiers)}")


def build_parts(D, G, col):
    """Build all parts in B (mm). Returns dict name -> object, plus notes."""
    notes = {}
    tW, tL, tR = P.WALL, P.WALL_LOADED, P.WALL_ROOF
    plan = plan_polygon(G)
    vent_area = {}
    # --- hull outer & void
    outer = C.prism_xy(plan, -60, G["Z_nose_out"] + 30, "outer", col)
    C.intersect(outer, C.prism_xz(roof_profile(G), -200, 200, "roofcut", col))
    void = C.prism_xy(C.offset_convex(plan, plan_edge_thickness(G, tW, tL, tR)), -80, G["Z_nose_out"] + 40, "void", col)
    C.intersect(void, C.prism_xz(roof_profile(G, tR), -200, 200, "roofcut_in", col))
    dbg("outer", outer); dbg("void", void)
    face_shell = None
    if G.get("FACE_SPLIT"):
        xs_ = G["FACE_SPLIT"]
        f_outer = C.copy_obj(outer, "face_outer"); f_void = C.copy_obj(void, "face_void")
        C.intersect(f_outer, C.box(xs_, G["X_front_out"] + 50, -300, 300, -300, 300, "fo", col))
        C.intersect(f_void, C.box(xs_ - 5, G["X_front_out"] + 60, -300, 300, -300, 300, "fv", col))
        face_shell = C.difference(f_outer, f_void); face_shell.name = "face_hull"
        C.intersect(outer, C.box(G["X_rear_out"] - 50, xs_, -300, 300, -300, 300, "no", col))
        C.intersect(void, C.box(G["X_rear_out"] - 60, xs_ + 5, -300, 300, -300, 300, "nv", col))
        dbg("face shell", face_shell)
    shell = C.difference(outer, void)
    shell.name = "hull"
    dbg("shell", shell)
    front = face_shell if face_shell is not None else shell       # the solid that carries the front wall
    # --- lower edges: cage zone sits on the plate (Z_foot), mid zone to MID_BOTTOM_Z, nose zone to NOSE_BOTTOM_Z, wheel arches
    W2 = G["W_out"] + 20
    cuts = [C.box(G["X_rear_out"] - 10, P.TAPER_START_X, -W2, W2, -100, G["Z_foot"], "cut_cage", col),
            C.box(P.TAPER_START_X, P.TAPER_END_X, -W2, W2, -100, P.MID_BOTTOM_Z, "cut_mid", col),
            C.box(P.TAPER_END_X, G["X_front_out"] + 30, -W2, W2, -100, P.NOSE_BOTTOM_Z, "cut_nose", col)]
    if G["need_arch"]:
        ax0, ax1 = G["arch_x"]
        for s in (1, -1):
            cuts.append(C.box(ax0 - 3, ax1 + 3, s * 44, s * W2, -100, G["arch_z"], "cut_arch", col))
        notes["wheel_arch"] = f"walls raised to Z {G['arch_z']:.1f} over X {ax0-3:.0f}..{ax1+3:.0f}, |Y|>44 (tyre envelope at lock/bump)"
    for cu in cuts:
        C.difference(shell, cu)
    if face_shell is not None:
        C.difference(face_shell, C.box(P.TAPER_END_X, G["X_front_out"] + 30, -W2, W2, -100, P.NOSE_BOTTOM_Z, "cut_nose_f", col))
    dbg("after bottom cuts", shell)
    # --- foot flanges (45-deg gusset onto the plate top) along both sides of the cage zone, plus the rear wall foot
    yin = G["W"]
    fl = []
    for s in (1, -1):
        poly = [(s * (yin - P.FLANGE_IN), G["Z_foot"]), (s * (yin + 0.6), G["Z_foot"]), (s * (yin + 0.6), G["Z_foot"] + tL + P.FLANGE_IN),
                (s * (yin - P.FLANGE_IN), G["Z_foot"] + tL)]
        if s < 0:
            poly = list(reversed(poly))
        fl.append(C.prism_yz(poly, G["X_rear_in"] - 0.5, D["plate_x"][1], "flange", col))
    C.union(shell, C.concat(fl, "flanges"))
    dbg("after flanges", shell)
    # --- keeper-screw bosses (columns outboard of the wall, from plate-bottom level to BOSS_H, 45-deg top)
    bosses = []
    inserts = []
    for side, (x0, x1) in P.KEEPER_X.items():
        s = 1 if side == "L" else -1
        xc = (x0 + x1) / 2
        for xs in (xc - P.KEEPER_SCREW_PITCH / 2, xc + P.KEEPER_SCREW_PITCH / 2):
            yo = G["W_out"]
            poly = [(s * (yo - 0.6), -P.PLATE_T + 0.2), (s * (yo + P.BOSS_OUT), -P.PLATE_T + 0.2), (s * (yo + P.BOSS_OUT), P.BOSS_H - P.BOSS_OUT - 0.6),
                    (s * (yo - 0.6), P.BOSS_H)]
            if s < 0:
                poly = list(reversed(poly))
            bosses.append(C.prism_yz(poly, xs - P.BOSS_W / 2, xs + P.BOSS_W / 2, "boss", col))
            ys = s * (yo + P.BOSS_OUT / 2 + 0.3)
            inserts.append(C.cylinder(xs, ys, -P.PLATE_T - 1, -P.PLATE_T + 0.2 + P.M3_INSERT_DEPTH, P.M3_INSERT_HOLE + P.PRINT_HOLE_COMP, "ins", collection=col))
            notes.setdefault("keeper_screws_B", []).append([round(xs, 2), round(ys, 2)])
    C.union(shell, C.concat(bosses, "bosses"))
    C.difference_each(shell, inserts, "inserts")
    dbg("after bosses", shell)
    # --- openings in the cage
    op = []
    # right wall port window (USB2/USB3/RJ45), with a 3 mm bar between USB3 and RJ45 (bridges 33 + 17 instead of 56)
    sp = D["side_ports_bb"]; mg = P.PORT_WINDOW_MARGIN
    rj = bpy_bb("Pi_Ethernet_RJ45"); u3 = bpy_bb("Pi_USB3_stack")
    xbar = (u3[1][0] + rj[0][0]) / 2
    yw0, yw1 = -G["W_out"] - 1, -G["W"] + 1
    op.append(C.box(sp[0][0] - mg, xbar - 1.5, yw0, yw1, sp[0][2] - mg, sp[1][2] + mg, "win_usb", col))
    op.append(C.box(xbar + 1.5, sp[1][0] + mg, yw0, yw1, sp[0][2] - mg, sp[1][2] + mg, "win_rj45", col))
    notes["port_window_right"] = dict(x=[round(sp[0][0] - mg, 1), round(sp[1][0] + mg, 1)], z=[round(sp[0][2] - mg, 1), round(sp[1][2] + mg, 1)], bar_x=round(xbar, 1))
    # rear wall slots: USB-C / micro-HDMI x2 / audio, separate slots (bridges <= 25 mm)
    rp = D["rear_ports_bb"]; z0 = rp[0][2] - mg; z1 = z0 + P.USB_C_SLOT_H
    xw0, xw1 = G["X_rear_out"] - 1, G["X_rear_in"] + 1
    for (ya, yb), nm in (((D["usb_c_y"][0] - mg, D["usb_c_y"][1] + mg), "usbc"), ((D["hdmi_y"][0] - mg, D["hdmi_y"][1] + mg), "hdmi"),
                         ((D["audio_y"][0] - mg, D["audio_y"][1] + mg), "audio")):
        op.append(C.box(xw0, xw1, ya, yb, z0, z1, "slot_" + nm, col))
    notes["rear_slots"] = dict(z=[round(z0, 1), round(z1, 1)], usbc_y=[round(D["usb_c_y"][0] - mg, 1), round(D["usb_c_y"][1] + mg, 1)])
    # rear foot arches: the leads that rise through the plate's rear slots (plate_slots rear_left/right, |Y| 31.5..38.5) and run forward
    for s_ in (1, -1):
        op.append(C.box(xw0, xw1, s_ * 28.0, s_ * 44.0, -5.0, G["Z_foot"] + 12.0, "arch_rear", col))
    vent_area["rear_cable_arches"] = 2 * 16.0 * 12.0
    # rear wall slot for the tail-LED jumpers
    jy0, jy1, jz0, jz1 = P.JUMPER_SLOT
    op.append(C.box(xw0, xw1, jy0, jy1, jz0, min(jz1, G["Z_roof_in"] - 3), "slot_jumpers", col))
    # left foot window: SD card end of the Pi + the ribbon's pass over the plate edge (a notch from the foot edge, no bridge)
    sx0, sx1, sh = P.SD_WINDOW
    op.append(C.box(sx0, sx1, G["W"] - P.FLANGE_IN - 1, G["W_out"] + 1, -10, G["Z_foot"] + sh, "win_sd", col))
    # vent slots: side walls (vertical slots, gable toward the foot = print top), roof (plain holes), rear wall
    def rows(z_from, z_to):
        out = []; z = z_from
        while z + 12 <= z_to:
            out.append((z, min(z + P.VENT_SLOT_L, z_to))); z += P.VENT_SLOT_L + P.VENT_BAR
        return out
    def cols(x_from, x_to):
        out = []; x = x_from
        while x + P.VENT_SLOT_W <= x_to:
            out.append((x, x + P.VENT_SLOT_W)); x += P.VENT_SLOT_W + P.VENT_BAR
        return out
    xs0, xs1 = G["X_rear_in"] + 4, P.TAPER_START_X - 6
    # left wall: above the foot window; right wall: above the port window
    for s, zfrom in ((1, G["Z_foot"] + sh + 4), (-1, sp[1][2] + mg + 4)):
        for (za, zb) in rows(zfrom, G["Z_roof_in"] - 4):
            for (xa, xb) in cols(xs0, xs1):
                y0, y1 = (G["W"] - 1, G["W_out"] + 1) if s > 0 else (-G["W_out"] - 1, -G["W"] + 1)
                op.append(C.gable_box(xa, xb, y0, y1, za, zb, "z", -1, P.VENT_SLOT_W / 2, "vent_side", col))
                vent_area["cage_side"] = vent_area.get("cage_side", 0) + (xb - xa) * (zb - za)
    # nose side walls (the straight part beside the upright, X TAPER_END..front): vertical slots, gable toward the rear (= print top)
    nz0, nz1 = P.NOSE_BOTTOM_Z + 5, G["Z_nose_in"] - 5
    for (za, zb) in rows(nz0, nz1):
        for (xa, xb) in cols(P.TAPER_END_X + 4, G["X_front_in"] - 8):
            for s in (1, -1):
                y0, y1 = (G["Wn"] - 1, G["Wn_out"] + 1) if s > 0 else (-G["Wn_out"] - 1, -G["Wn"] + 1)
                op.append(C.gable_box(xa, xb, y0, y1, za, zb, "x", -1, P.VENT_SLOT_W / 2, "vent_nose", col))
                vent_area["nose_side"] = vent_area.get("nose_side", 0) + (xb - xa) * (zb - za)
    # tapered mid-section walls (|Y| varies linearly with X): vertical slots; cage side gabled along Z, nose side along X (its print axis)
    if P.TAPER_VENT:
        def wy(x, outer):
            f = (x - P.TAPER_START_X) / (P.TAPER_END_X - P.TAPER_START_X)
            return (G["W_out"] + (G["Wn_out"] - G["W_out"]) * f) if outer else (G["W"] + (G["Wn"] - G["W"]) * f)
        for (xa, xb), gax in ([(c, "z") for c in cols(P.TAPER_START_X + 4, P.SPLIT_X - 14)] + [(c, "x") for c in cols(P.SPLIT_X + 4, P.TAPER_END_X - 4)]):
            for (za, zb) in rows(P.MID_BOTTOM_Z + 6, G["Z_roof_in"] - 4):
                for s_ in (1, -1):
                    yi, yo = wy(xb, False) - 1.5, wy(xa, True) + 1.5
                    y0, y1 = (yi, yo) if s_ > 0 else (-yo, -yi)
                    op.append(C.gable_box(xa, xb, y0, y1, za, zb, gax, -1, P.VENT_SLOT_W / 2, "vent_taper", col))
                    vent_area["taper_side"] = vent_area.get("taper_side", 0) + (xb - xa) * (zb - za)
    if P.NOSE_ROOF_VENT:
        ny = G["Wn"] - 5
        nyc = []; y = -ny
        while y + P.VENT_SLOT_W <= ny:
            nyc.append((y, y + P.VENT_SLOT_W)); y += P.VENT_SLOT_W + P.VENT_BAR
        x = P.SPLIT_X + 4
        while x + 12 <= G["X_front_in"] - 10:          # stop 4 mm short of the bumper bosses' rear plane (coplanar faces broke the mesh)
            xb_ = min(x + P.VENT_SLOT_L, G["X_front_in"] - 10)
            for (ya, yb) in nyc:
                op.append(C.box(x, xb_, ya, yb, G["Z_roof_in"] - 1, G["Z_nose_out"] + P.ROOF_RIB_H + 2, "vent_noseroof", col))
                vent_area["nose_roof"] = vent_area.get("nose_roof", 0) + (xb_ - x) * (yb - ya)
            x += P.VENT_SLOT_L + P.VENT_BAR
    # roof
    rx0, rx1 = G["X_rear_in"] + 4, P.SPLIT_X - 16
    ry = P.ROOF_VENT_HALF_W
    vb_roof = getattr(P, "VENT_BAR_ROOF", P.VENT_BAR)
    ycols = []; y = -ry
    while y + P.VENT_SLOT_W <= ry:
        ycols.append((y, y + P.VENT_SLOT_W)); y += P.VENT_SLOT_W + vb_roof
    x = rx0
    while x + 12 <= rx1:
        xb_ = min(x + P.VENT_SLOT_L, rx1)
        for (ya, yb) in ycols:
            op.append(C.box(x, xb_, ya, yb, G["Z_roof_in"] - 1, G["Z_roof_out"] + P.ROOF_RIB_H + 1, "vent_roof", col))
            vent_area["cage_roof"] = vent_area.get("cage_roof", 0) + (xb_ - x) * (yb - ya)
        x += P.VENT_SLOT_L + vb_roof
    # rear wall: one row between the port slots and the jumper slot, right of the jumper slot a taller row
    for (ya, yb) in [(y, y + P.VENT_SLOT_W) for y in np.arange(-G["W"] + 6, G["W"] - 6 - P.VENT_SLOT_W, P.VENT_SLOT_W + P.VENT_BAR)]:
        za, zb = z1 + 4, jz0 - 4
        if zb - za >= 10:
            op.append(C.gable_box(xw0, xw1, ya, yb, za, zb, "z", -1, P.VENT_SLOT_W / 2, "vent_rear", col))
            vent_area["rear"] = vent_area.get("rear", 0) + (yb - ya) * (zb - za)
        if yb < jy0 - 3 or ya > jy1 + 3:
            za2, zb2 = jz0, min(jz1, G["Z_roof_in"] - 3)
            op.append(C.gable_box(xw0, xw1, ya, yb, za2, zb2, "z", -1, P.VENT_SLOT_W / 2, "vent_rear2", col))
            vent_area["rear"] = vent_area.get("rear", 0) + (yb - ya) * (zb2 - za2)
    vent_area["port_window_right"] = (sp[1][0] - sp[0][0] + 2 * mg - 3) * (sp[1][2] - sp[0][2] + 2 * mg)
    vent_area["rear_port_slots"] = (z1 - z0) * sum(b - a + 2 * mg for a, b in (D["usb_c_y"], D["hdmi_y"], D["audio_y"]))
    vent_area["jumper_slot"] = (jy1 - jy0) * (min(jz1, G["Z_roof_in"] - 3) - jz0)
    vent_area["sd_window_left"] = (sx1 - sx0) * sh
    notes["vent_area_mm2"] = {k: round(v) for k, v in vent_area.items()}
    notes["vent_area_total_cm2"] = round(sum(vent_area.values()) / 100, 1)
    C.difference_each(shell, op, "openings")
    dbg("after openings", shell)
    # --- roof skid ribs (cage: |Y| = ROOF_RIB_Y; nose: |Y| = Wn - 6), following the roof profile
    ribs = []
    for s in (1, -1):
        for (y0, y1, x0, x1) in ((s * (G["Wn"] - 6) - P.ROOF_RIB_W / 2, s * (G["Wn"] - 6) + P.ROOF_RIB_W / 2, (G["FACE_SPLIT"] + 0.5) if G.get("FACE_SPLIT") else P.SPLIT_X + 1, G["X_front_out"]),):
            r = C.prism_xz(roof_profile(G, -P.ROOF_RIB_H), min(y0, y1), max(y0, y1), "rib", col)
            C.difference(r, C.prism_xz(roof_profile(G, 0.5), -300, 300, "ribcut", col))
            C.intersect(r, C.box(x0, x1, -300, 300, -300, 300, "ribclip", col))
            ribs.append(r)
    C.union(front, C.concat(ribs, "ribs"))
    dbg("after ribs", shell)
    # --- mouth: the FOV(+margin) pyramid's section at the front wall's OUTER face, extruded straight through the wall (square lips of full
    #     thickness instead of the feather edge a pure cone cut leaves; the straight hole is larger than the cone everywhere behind the outer face)
    apex_ = np.array(D["lens_apex_B"]); ax_ = np.array(D["camera_axis_B"])
    up0_ = np.array([0, 0, 1.0]); right_ = np.cross(ax_, up0_); right_ /= np.linalg.norm(right_); up_ = np.cross(right_, ax_)
    th_ = math.tan(math.radians(P.FOV_H_DEG / 2 + P.FOV_MARGIN_DEG)); tv_ = math.tan(math.radians(P.FOV_V_DEG / 2 + P.FOV_MARGIN_DEG))
    mouth = []
    for sy_, sz_ in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        d_ = ax_ + sy_ * th_ * right_ + sz_ * tv_ * up_
        t_ = (G["X_front_out"] - apex_[0]) / d_[0]
        p_ = apex_ + t_ * d_
        mouth.append((float(p_[1]), float(p_[2])))
    notes["mouth_outer_face_YZ"] = [[round(a, 1), round(b, 1)] for a, b in mouth]
    notes["mouth_height_mm"] = round(max(b for a, b in mouth) - min(b for a, b in mouth), 1)
    notes["mouth_width_mm"] = round(max(a for a, b in mouth) - min(a for a, b in mouth), 1)
    C.difference(front, C.prism_yz(mouth, G["X_front_in"] - 1.5, G["X_front_out"] + 1.5, "mouth", col))
    # --- FOV pyramid: cut from everything (any wall corner inside the cone)
    pyr = fov_pyramid(D)
    C.difference(shell, pyr, keep_tool=True)
    if face_shell is not None:
        C.difference(face_shell, pyr, keep_tool=True)
    dbg("after FOV cut", shell)
    # --- split into cage and nose; nose gets the tongue
    cage = C.copy_obj(shell, "CAGE")
    C.intersect(cage, C.box(G["X_rear_out"] - 50, P.SPLIT_X, -300, 300, -300, 300, "clip", col))
    nose = shell; nose.name = "NOSE"
    C.intersect(nose, C.box(P.SPLIT_X, G["X_front_out"] + 50, -300, 300, -300, 300, "clip", col))
    t_out = [v + P.SLIP for v in plan_edge_thickness(G, tW, tL, tR)]
    t_in = [v + tW for v in t_out]
    tongue = C.prism_xy(C.offset_convex(plan, t_out), -60, G["Z_nose_out"] + 30, "tongue", col)
    C.intersect(tongue, C.prism_xz(roof_profile(G, tR + P.SLIP), -200, 200, "tcut", col))
    tv = C.prism_xy(C.offset_convex(plan, t_in), -80, G["Z_nose_out"] + 40, "tvoid", col)
    C.intersect(tv, C.prism_xz(roof_profile(G, tR + P.SLIP + tR), -200, 200, "tcut2", col))
    C.difference(tongue, tv)
    C.intersect(tongue, C.box(P.SPLIT_X - P.TONGUE_L, P.SPLIT_X + 0.2, -300, 300, P.MID_BOTTOM_Z + tW, 300, "tclip", col))
    # joint bosses under the tongue roof (wedge, insert from the tongue's top face), and the clearance holes in the cage roof
    jb = []; jh = []
    zt = G["Z_roof_out"] - tR - P.SLIP            # tongue roof top
    for s in (1, -1):
        yj = s * 26.0
        wedge = [(P.SPLIT_X - 14, zt - tR + 0.5), (P.SPLIT_X, zt - tR + 0.5), (P.SPLIT_X - 14, zt - tR - 6.0)]
        jb.append(C.prism_xz(wedge, yj - 4.5, yj + 4.5, "jboss", col))
        jh.append(C.cylinder(P.SPLIT_X - 10, yj, zt - tR - 7, zt + 1, P.M3_INSERT_HOLE + P.PRINT_HOLE_COMP, "jins", collection=col))
        notes.setdefault("joint_screws_B", []).append([P.SPLIT_X - 10, yj])
    shoulder = C.prism_xy(plan, -60, G["Z_nose_out"] + 30, "shoulder", col)
    C.intersect(shoulder, C.prism_xz(roof_profile(G), -200, 200, "shcut", col))
    shv = C.prism_xy(C.offset_convex(plan, t_in), -80, G["Z_nose_out"] + 40, "shvoid", col)
    C.intersect(shv, C.prism_xz(roof_profile(G, tR + P.SLIP + tR), -200, 200, "shcut2", col))
    C.difference(shoulder, shv)
    C.intersect(shoulder, C.box(P.SPLIT_X - 0.2, P.SPLIT_X + 1.0, -300, 300, P.MID_BOTTOM_Z, 300, "shclip", col))
    # second, narrower step (0.9 mm) so the inward step prints as a ~45-deg stair when the nose is printed front-down
    sh2 = C.prism_xy(plan, -60, G["Z_nose_out"] + 30, "shoulder2", col)
    C.intersect(sh2, C.prism_xz(roof_profile(G), -200, 200, "shcut3", col))
    t_mid = [v - 0.9 for v in t_in]
    shv2 = C.prism_xy(C.offset_convex(plan, t_mid), -80, G["Z_nose_out"] + 40, "shvoid2", col)
    C.intersect(shv2, C.prism_xz(roof_profile(G, tR + P.SLIP + tR - 0.9), -200, 200, "shcut4", col))
    C.difference(sh2, shv2)
    C.intersect(sh2, C.box(P.SPLIT_X + 0.9, P.SPLIT_X + 1.9, -300, 300, P.MID_BOTTOM_Z, 300, "shclip2", col))
    C.union(shoulder, sh2)
    C.union(tongue, shoulder)
    C.union(tongue, C.concat(jb, "jbosses"))
    C.difference_each(tongue, jh, "joint inserts")
    C.union(nose, tongue)
    ch = [C.cylinder(P.SPLIT_X - 10, s * 26.0, G["Z_roof_in"] - 1, G["Z_roof_out"] + P.ROOF_RIB_H + 2, P.M3_CLEAR + P.PRINT_HOLE_COMP, "jclear", collection=col) for s in (1, -1)]
    C.difference_each(cage, ch, "joint clearance")
    # --- bumper bars + their bosses inside the front wall
    apex = np.array(D["lens_apex_B"]); ax = np.array(D["camera_axis_B"])
    xb0, xb1 = G["X_front_out"], G["X_front_out"] + P.BUMPER_PROUD
    # cone top/bottom z at the bars' proud face (vertical half angle + margin, in the pitched frame: use the pyramid planes numerically)
    def cone_z_at(x, which):
        tv_ = math.tan(math.radians(P.FOV_V_DEG / 2 + P.FOV_MARGIN_DEG))
        up0 = np.array([0, 0, 1.0]); right = np.cross(ax, up0); right /= np.linalg.norm(right); up = np.cross(right, ax)
        d = (ax + which * tv_ * up); t = (x - apex[0]) / d[0]
        return apex[2] + t * d[2]
    z_low_top = cone_z_at(xb1, -1) - 0.5
    z_up_bot = cone_z_at(xb1, +1) + 0.5
    bars = {}
    lower = C.box(xb0 - 0.5, xb1, -G["Wn"], G["Wn"], max(P.NOSE_BOTTOM_Z, z_low_top - P.BUMPER_H_LOWER), z_low_top, "BUMPER_LOWER", col)
    upper = C.box(xb0 - 0.5, xb1, -G["Wn"], G["Wn"], z_up_bot, max(z_up_bot + P.BUMPER_H_UPPER, D["upright_top"] + 1.0 + 9.0), "BUMPER_UPPER", col)
    lower.name = "BUMPER_LOWER"; upper.name = "BUMPER_UPPER"
    notes["bumper_lower_z"] = [round(max(P.NOSE_BOTTOM_Z, z_low_top - P.BUMPER_H_LOWER), 1), round(z_low_top, 1)]
    notes["bumper_upper_z"] = [round(z_up_bot, 1), round(max(z_up_bot + P.BUMPER_H_UPPER, D["upright_top"] + 1.0 + 9.0), 1)]
    bb_ = []
    for bar in (lower, upper):
        (_, _), (_, _), (bz0, bz1) = C.bbox(bar)
        zc = (bz0 + bz1) / 2
        if bar is upper:
            # screws/bosses above the bracket upright's top: the boss (zc +- 4.5) starts 1 mm above the upright, i.e. in the roof corner,
            # and may stand up to ~3 mm proud of the nose roof; the bar is tall enough to cover it (BUMPER_H_UPPER)
            zc = max(zc, D["upright_top"] + 1.0 + 4.5)
            notes["upper_bumper_screw_z"] = round(zc, 1)
        # crush slots along Y through the bar (PETG version; TPU prints solid)
        cs = [C.box(xb0 + 2.5, xb0 + 5.0, -G["Wn"] - 1, G["Wn"] + 1, zc - 3.6, zc - 1.6, "crush", col),
              C.box(xb0 + 6.5, xb0 + 9.0, -G["Wn"] - 1, G["Wn"] + 1, zc + 1.6, zc + 3.6, "crush", col)]
        C.difference_each(bar, cs, "crush slots")
        for ys in (-P.BUMPER_SCREW_Y, P.BUMPER_SCREW_Y):
            # counterbored clearance hole through the bar, insert boss inside the front wall
            C.difference(bar, C.cylinder(ys, zc, xb0 - 2, xb1 + 1, P.M3_CLEAR + P.PRINT_HOLE_COMP, "bh", axis="x", collection=col))
            C.difference(bar, C.cylinder(ys, zc, xb1 - 3.5, xb1 + 1, P.M3_HEAD_D + P.PRINT_HOLE_COMP, "bcb", axis="x", collection=col))
            bb_.append(C.box(G["X_front_in"] - 6, G["X_front_in"] + 0.5, ys - 4.5, ys + 4.5, zc - 4.5, zc + 4.5, "bboss", col))
            notes.setdefault("bumper_screws_B", []).append([round(ys, 1), round(zc, 1)])
        bars[bar.name] = bar
    nose_front = face_shell if face_shell is not None else nose
    C.union(nose_front, C.concat(bb_, "bbosses"))
    holes = []
    for ys, zc in notes["bumper_screws_B"]:
        holes.append(C.cylinder(ys, zc, G["X_front_in"] - 5.5, G["X_front_out"] + 1, P.M3_INSERT_HOLE + P.PRINT_HOLE_COMP, "bins", axis="x", collection=col))
    C.difference_each(nose_front, holes, "bumper inserts")
    C.difference(nose_front, pyr, keep_tool=True)
    for bar in bars.values():
        C.difference(bar, pyr, keep_tool=True)
    bpy.data.objects.remove(pyr, do_unlink=True)
    # --- keepers
    keepers = {}
    for side, (x0, x1) in P.KEEPER_X.items():
        s = 1 if side == "L" else -1
        y_in = D["plate_half_w"] - P.FLANGE_IN
        ex0, ex1 = P.KEEPER_EXTEND.get(side, (x0, x1))
        k = C.box(ex0, ex1, s * y_in, s * (y_in + P.KEEPER_W), -P.PLATE_T - P.SLIP - P.KEEPER_T, -P.PLATE_T - P.SLIP, "KEEPER_" + side, col)
        if side in P.KEEPER_LIP_SIDES:
            lip = C.box(ex0, ex1, s * (y_in + P.KEEPER_W - 3.0), s * (y_in + P.KEEPER_W), -P.PLATE_T - P.SLIP - P.KEEPER_T - P.KEEPER_LIP, -P.PLATE_T - P.SLIP - P.KEEPER_T + 0.5, "klip", col)
            C.union(k, lip)
        for xs, ys in notes["keeper_screws_B"]:
            if x0 - 1 <= xs <= x1 + 1 and (ys > 0) == (s > 0):
                C.difference(k, C.cylinder(xs, ys, -P.PLATE_T - P.SLIP - P.KEEPER_T - 1, -P.PLATE_T + 1, P.M3_CLEAR + P.PRINT_HOLE_COMP, "kh", collection=col))
        k.name = "KEEPER_" + side
        keepers[k.name] = k
    if G.get("FACE_SPLIT"):
        # --- MERGED profile: replaceable sacrificial FACE = front wall + mouth + bar bosses + an outer 10 mm sleeve over the nose;
        #     2 x M3 from the front through the face wall into bosses on the nose's inner side walls (below the upright, ahead of beam 3)
        xs_ = G["FACE_SPLIT"]; tn = getattr(P, "WALL_NOSE", P.WALL)
        face = face_shell; face.name = "FACE"
        dbg("face before sleeve", face); dbg("nose (clipped at the split)", nose)
        so = C.prism_xy(C.offset_convex(plan, [-(P.SLIP + tn)] * 8), -60, G["Z_nose_out"] + 40, "sleeve", col)
        C.intersect(so, C.prism_xz(roof_profile(G, -(P.SLIP + tR)), -200, 200, "scut", col))
        si = C.prism_xy(C.offset_convex(plan, [-P.SLIP] * 8), -80, G["Z_nose_out"] + 50, "sleevevoid", col)
        C.intersect(si, C.prism_xz(roof_profile(G, -P.SLIP), -200, 200, "scut2", col))
        C.difference(so, si)
        C.intersect(so, C.box(xs_ - P.FACE_SLEEVE_L, xs_ + 0.2, -300, 300, P.NOSE_BOTTOM_Z, 300, "sclip", col))
        C.union(face, so)
        jz = P.FACE_SCREW_Z
        jb2 = []; jh2 = []; fh = []
        for s_ in (1, -1):
            yb0, yb1 = s_ * (G["Wn"] - 8.0), s_ * (G["Wn"] + 0.5)
            jb2.append(C.box(xs_ - 10.5, xs_ - 0.3, min(yb0, yb1), max(yb0, yb1), jz - 4.5, jz + 4.5, "fboss", col))
            yc = s_ * (G["Wn"] - 4.0)
            jh2.append(C.cylinder(yc, jz, xs_ - 8.0, xs_ + 1.0, P.M3_INSERT_HOLE + P.PRINT_HOLE_COMP, "fins", axis="x", collection=col))
            fh.append(C.cylinder(yc, jz, xs_ - 1.0, G["X_front_out"] + 2.0, P.M3_CLEAR + P.PRINT_HOLE_COMP, "fclr", axis="x", collection=col))
            notes.setdefault("face_screws_B", []).append([round(yc, 1), jz])
        C.union(nose, C.concat(jb2, "fbosses"))
        C.difference_each(nose, jh2, "face inserts")
        C.difference_each(face, fh, "face clearance")
        notes["face_split_x"] = round(xs_, 2)
        parts = {"CAGE": cage, "NOSE": nose, "FACE": face, **bars, **keepers}
    else:
        parts = {"CAGE": cage, "NOSE": nose, **bars, **keepers}
    for nm, o in parts.items():
        o.name = nm
        C.cleanup(o)
    return parts, notes


def bpy_bb(name):
    o = bpy.data.objects[name]
    return _MODEL.objs[name]["bb"]


_MODEL = None


# ----------------------------------------------------------------------------------------------------------------------- export
PRINT_ORIENT = {
    # part -> (rotation matrix rows (B -> print), material, note)
    "CAGE": (Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1))), "PETG", "roof down (walls vertical, flange gussets and boss tops at 45 deg, vent slots gabled)"),
    "NOSE": (Matrix(((0, -1, 0), (0, 0, 1), (-1, 0, 0))), "PETG", "front face down (mouth on the bed; walls/roof vertical; tapers lean <= 22 deg)"),
    "FACE": (Matrix(((0, -1, 0), (0, 0, 1), (-1, 0, 0))), "PETG (matte black)", "front face down (mouth on the bed; sleeve walls vertical)"),
    "BUMPER_LOWER": (Matrix(((0, 1, 0), (0, 0, 1), (1, 0, 0))), "TPU (or PETG with the crush slots)", "mounting face (rear, -X) down: print = (Y, Z, X)"),
    "BUMPER_UPPER": (Matrix(((0, 1, 0), (0, 0, 1), (1, 0, 0))), "TPU (or PETG with the crush slots)", "mounting face (rear, -X) down: print = (Y, Z, X)"),
    "KEEPER_L": (Matrix(((1, 0, 0), (0, 1, 0), (0, 0, 1))), "PETG", "flat"),
    "KEEPER_R": (Matrix(((1, 0, 0), (0, 1, 0), (0, 0, 1))), "PETG", "flat"),
}


def write_stl(path, objs, matrix_mm=None):
    """Write a binary STL directly from the mesh data (mm). Selection-independent: the operator path silently exported nothing
    when the source objects were hidden in the viewport (copies inherit hide_viewport, select_set then does nothing)."""
    import struct
    tris = []
    for o in objs:
        o.data.calc_loop_triangles()
        M = matrix_mm if matrix_mm is not None else Matrix.Identity(4)
        V = np.array([tuple(M @ v.co) for v in o.data.vertices], dtype=np.float32)
        T = np.array([tuple(t.vertices) for t in o.data.loop_triangles], dtype=np.int64)
        if len(T):
            tris.append(V[T])
    P_ = np.concatenate(tris) if tris else np.zeros((0, 3, 3), np.float32)
    n = np.cross(P_[:, 1] - P_[:, 0], P_[:, 2] - P_[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True); ln[ln == 0] = 1
    n = (n / ln).astype(np.float32)
    rec = np.zeros(len(P_), dtype=np.dtype([("n", np.float32, 3), ("v", np.float32, (3, 3)), ("a", np.uint16)]))
    rec["n"] = n; rec["v"] = P_
    with open(path, "wb") as f:
        f.write(b"piracer bodywork (Fable) mm".ljust(80, b" "))
        f.write(struct.pack("<I", len(P_)))
        f.write(rec.tobytes())
    return len(P_)


def export_stls(parts, outdir, m):
    os.makedirs(os.path.join(outdir, "stl"), exist_ok=True)
    info = {}
    for nm, o in parts.items():
        R, mat, note = PRINT_ORIENT[nm]
        c = C.copy_obj(o, nm + "_print")
        M4 = R.to_4x4()
        C.transform_mesh(c, M4)
        (x0, x1), (y0, y1), (z0, z1) = C.bbox(c)
        C.transform_mesh(c, Matrix.Translation((-(x0 + x1) / 2, -(y0 + y1) / 2, -z0)))
        vol = C.volume_mm3(o)
        man, bad = C.is_manifold(o)
        size = [round(x1 - x0, 1), round(y1 - y0, 1), round(z1 - z0, 1)]
        dens = P.DENSITY["TPU"] if mat.startswith("TPU") else P.DENSITY["PETG"]
        fill = P.BUMPER_INFILL if nm.startswith("BUMPER") else 1.0
        info[nm] = dict(size_mm=size, fits_180=all(s <= P.BED for s in size), volume_cm3=round(vol / 1000, 2),
                        mass_g_solid=round(vol / 1000 * dens, 1), infill_factor=fill, mass_g=round(vol / 1000 * dens * fill, 1),
                        material=mat, orientation=note, manifold=man, nonmanifold_edges=bad)
        path = os.path.join(outdir, "stl", f"{nm}.stl")
        ntri = write_stl(path, [c])
        info[nm]["stl_triangles"] = int(ntri)
        info[nm]["stl_bytes"] = os.path.getsize(path)
        bpy.data.objects.remove(c, do_unlink=True)
        log(f"stl {nm}: {size} mm, {info[nm]['volume_cm3']} cm3, {info[nm]['mass_g_solid']} g, manifold={man}, {ntri} triangles, {info[nm]['stl_bytes']} bytes")
    return info


def place_on_car(parts, m, col):
    """Place copies of the parts on the car (scene metres) and return them."""
    placed = {}
    Mb = m.B2V.copy()
    S = Matrix.Scale(0.001, 4)
    for nm, o in parts.items():
        c = C.copy_obj(o, nm + "_on_car")
        c.hide_viewport = False; c.hide_render = False
        c.matrix_world = S @ Mb
        for cc in list(c.users_collection):
            cc.objects.unlink(c)
        col.objects.link(c)
        placed[nm] = c
    return placed


def export_assembly(placed, outdir):
    # combined assembly GLB: body parts + the car's visual meshes (no collision/studio)
    bpy.ops.object.select_all(action="DESELECT")
    for o in bpy.data.objects:
        cls = classify(o)
        if cls is not None and o.type == "MESH":
            o.select_set(True)
    for o in placed.values():
        o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=os.path.join(outdir, "bodywork_assembly.glb"), use_selection=True, export_apply=True)
    # bodywork-only GLB
    bpy.ops.object.select_all(action="DESELECT")
    for o in placed.values():
        o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=os.path.join(outdir, "bodywork_only.glb"), use_selection=True, export_apply=True)
    # assembled-on-car STL (vehicle frame, mm): the body parts + the car's collision compound, written directly
    import struct
    path = os.path.join(outdir, "bodywork_on_car_mm.stl")
    S1000 = Matrix.Scale(1000.0, 4)
    chunks = []
    for o in list(placed.values()) + [o for o in bpy.data.objects if o.name.startswith("COLLISION_") and o.type == "MESH"]:
        o.data.calc_loop_triangles()
        M = S1000 @ o.matrix_world
        V = np.array([tuple(M @ v.co) for v in o.data.vertices], dtype=np.float32)
        T = np.array([tuple(t.vertices) for t in o.data.loop_triangles], dtype=np.int64)
        if len(T):
            chunks.append(V[T])
    P_ = np.concatenate(chunks)
    n = np.cross(P_[:, 1] - P_[:, 0], P_[:, 2] - P_[:, 0]); ln = np.linalg.norm(n, axis=1, keepdims=True); ln[ln == 0] = 1
    rec = np.zeros(len(P_), dtype=np.dtype([("n", np.float32, 3), ("v", np.float32, (3, 3)), ("a", np.uint16)]))
    rec["n"] = (n / ln).astype(np.float32); rec["v"] = P_
    with open(path, "wb") as f:
        f.write(b"piracer bodywork on car, vehicle frame, mm".ljust(80, b" ")); f.write(struct.pack("<I", len(P_))); f.write(rec.tobytes())
    log(f"on-car STL: {len(P_)} triangles, {os.path.getsize(path)} bytes")


# ----------------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="astra", choices=list(VARIANT_BLEND))
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--no-checks", action="store_true")
    ap.add_argument("--renders", default="all")
    ap.add_argument("--profile", default="first", choices=("first", "merged"))
    ap.add_argument("--out", default="")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = ap.parse_args(argv)
    t0 = time.time()
    blend = os.path.join(ROOT, VARIANT_BLEND[a.variant])
    if os.path.abspath(bpy.data.filepath) != os.path.abspath(blend):
        bpy.ops.wm.open_mainfile(filepath=blend)
    base = os.path.join(HERE, a.out) if a.out else HERE
    outdir = base if a.variant == "astra" else os.path.join(base, "variant_" + a.variant)
    if a.profile == "merged":
        # cross-review section 4 (review/REVIEW.md): nose wall 2.0, face wall 3.2, roof 2.4 with 3.0 bars, FACE split 10 behind the
        # front wall's inner face with a 10 mm outer sleeve and 2 M3 from the front; keepers on nylon M3 thumb screws (BOM only)
        P.PROFILE = "merged"; P.WALL_NOSE = 2.0; P.FACE_WALL = 3.2; P.WALL_ROOF = 2.4; P.VENT_BAR_ROOF = 3.0
        P.FACE_SPLIT_BACK = 10.0; P.FACE_SLEEVE_L = 10.0; P.FACE_SCREW_Z = 19.0
        P.KEEPER_SCREW = "M3 x 14 nylon thumb screw (tool-free); steel for the bars and the face"
        log("profile merged:", {k: getattr(P, k) for k in ("WALL_NOSE", "FACE_WALL", "WALL_ROOF", "VENT_BAR_ROOF", "FACE_SPLIT_BACK", "FACE_SLEEVE_L", "FACE_SCREW_Z")})
    os.makedirs(outdir, exist_ok=True)
    log(f"variant {a.variant}: loaded {blend}")
    global _MODEL
    m = Model(P.SURFACE_SAMPLE_MM)
    _MODEL = m
    D = derive_keepouts(m)
    G = design(D)
    log("derived:", json.dumps({k: v for k, v in D.items() if not isinstance(v, list) or len(v) <= 3}, default=str)[:1500])
    log("design:", json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in G.items()}))
    col = bpy.data.collections.new("BODYWORK_B_mm")
    bpy.context.scene.collection.children.link(col)
    parts, notes = build_parts(D, G, col)
    for o in parts.values():
        o.hide_render = True; o.hide_viewport = True     # the B-frame mm originals stay out of the renders
    if a.profile == "merged":
        parts = {k: parts[k] for k in ("CAGE", "NOSE", "FACE", "BUMPER_LOWER", "BUMPER_UPPER", "KEEPER_L", "KEEPER_R")}
    stl_info = export_stls(parts, outdir, m)
    colcar = bpy.data.collections.new("BODYWORK_on_car")
    bpy.context.scene.collection.children.link(colcar)
    placed = place_on_car(parts, m, colcar)
    export_assembly(placed, outdir)
    result = dict(variant=a.variant, blend=VARIANT_BLEND[a.variant], derived=D, design={k: (round(v, 3) if isinstance(v, float) else v) for k, v in G.items()},
                  notes=notes, parts=stl_info, params={k: getattr(P, k) for k in dir(P) if k.isupper()})
    if not a.no_checks:
        import bodywork_checks as K
        result["checks"] = K.run_all(m, D, G, parts, placed, outdir, P)
    if not a.no_render:
        import bodywork_checks as K
        result["renders"] = K.renders(m, D, G, parts, placed, outdir, P, result.get("checks"), which=a.renders)
    result["build_log"] = LOG
    result["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(outdir, "checks.json"), "w") as f:
        json.dump(result, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(outdir, "bodywork.blend"), copy=True)
    log(f"done in {time.time()-t0:.0f} s -> {outdir}")


if __name__ == "__main__":
    main()
