"""Common-basis mass for BOTH designs: Astra's voxel method (estimate_print_mass.py, copied verbatim in `fraction`), same settings
(0.4 mm line, 4 perimeters, 0.2 mm layers, 4 top/4 bottom, 20 % core infill, PETG 1.27), on the print-oriented STLs of both packages,
plus the same 11.44 g hardware guess. Run: ./run_blender.sh review/mass_common.py
"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = Path(__file__).resolve().parent
FABLE = HERE.parent / "out_bodywork"
ASTRA = HERE.parent.parent / "piracer_bodywork_astra" / "out_bodywork"
S = {'tag': 'estimate', 'line_width_mm': .4, 'perimeters': 4, 'layer_mm': .2, 'top_layers': 4, 'bottom_layers': 4, 'infill_fraction': .20,
     'voxel_steps_mm': [.2, .4], 'ray_epsilon_mm': .0001, 'density_PETG_g_cm3': 1.27, 'density_PLA_g_cm3': 1.24, 'density_TPU_g_cm3': 1.21,
     'hardware_g_guess': 11.44}
BIG = 3.0e5   # mm3 bbox: above this only the 0.4 mm grid (the 0.2 grid of a 135x130x75 part is 164 M voxels)


def readstl(path):
    raw = path.read_bytes()
    if raw[:5] == b"solid" and b"facet" in raw[:300]:
        v = []
        for line in raw.decode(errors="ignore").splitlines():
            s = line.strip()
            if s.startswith("vertex"):
                v.append([float(x) for x in s.split()[1:4]])
        return np.array(v).reshape(-1, 3, 3)
    dt = np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')])
    return np.frombuffer(raw[84:], dtype=dt)['v'].astype(float)


def shift_and(dst, src, dx, dy, dz):
    ss = []; ds = []
    for d, n in zip((dx, dy, dz), src.shape):
        if abs(d) >= n: dst[:] = False; return
        if d >= 0: ss.append(slice(d, n)); ds.append(slice(0, n - d))
        else: ss.append(slice(0, n + d)); ds.append(slice(-d, n))
    dst[tuple(ds)] &= src[tuple(ss)]
    for axis, d in enumerate((dx, dy, dz)):
        if not d: continue
        sl = [slice(None)] * 3; sl[axis] = slice(-d, None) if d > 0 else slice(0, -d); dst[tuple(sl)] = False


def fraction(tri, h):
    v = tri.reshape(-1, 3); tree = BVHTree.FromPolygons(v.tolist(), np.arange(len(v)).reshape(-1, 3).tolist(), all_triangles=True)
    hi = v.max(axis=0); lo = v.min(axis=0); axes = [np.arange(a + h / 2, b, h) for a, b in zip(lo, hi)]
    occ = np.zeros(tuple(len(a) for a in axes), dtype=bool); eps = S['ray_epsilon_mm']
    for ix, x in enumerate(axes[0]):
        for iy, y in enumerate(axes[1]):
            hits = []; zz = lo[2] - h
            for k in range(100):
                hit = tree.ray_cast(Vector((x, y, zz)), Vector((0, 0, 1)), float(hi[2] - zz + h))
                if hit[0] is None: break
                z = float(hit[0][2]); hits.append(z); zz = z + eps
            if len(hits) % 2: continue
            for z0, z1 in zip(hits[::2], hits[1::2]): occ[ix, iy] |= (axes[2] >= z0) & (axes[2] <= z1)
    core = occ.copy(); r = S['line_width_mm'] * S['perimeters']; n = math.ceil(r / h)
    for dx in range(-n, n + 1):
        for dy in range(-n, n + 1):
            if math.hypot(dx, dy) * h <= r + 1e-6: shift_and(core, occ, dx, dy, 0)
    for dz in range(-math.ceil(S['bottom_layers'] * S['layer_mm'] / h), math.ceil(S['top_layers'] * S['layer_mm'] / h) + 1): shift_and(core, occ, 0, 0, dz)
    count = int(occ.sum()); cc = int(core.sum())
    return {'step_mm': h, 'occupied_voxels': count, 'infill_core_voxels': cc, 'infill_core_fraction': cc / count if count else 0., 'voxel_volume_mm3': count * h ** 3}


def estimate(path):
    tri = readstl(path)
    vol = abs(np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6)
    bb = np.prod(tri.reshape(-1, 3).max(0) - tri.reshape(-1, 3).min(0))
    steps = [h for h in S['voxel_steps_mm'] if not (h < 0.3 and bb > BIG)]
    t = time.time()
    samples = [fraction(tri, h) for h in sorted(steps, reverse=True)]
    ratios = [1 - (1 - S['infill_fraction']) * r['infill_core_fraction'] for r in samples]
    row = {'exact_solid_volume_mm3_CAD': vol, 'raster_samples': samples, 'material_fraction_estimate': ratios[-1],
           'solid_PETG_g': vol / 1000 * S['density_PETG_g_cm3'], 'PETG_20pct_g': vol / 1000 * S['density_PETG_g_cm3'] * ratios[-1],
           'grid_disagreement_PETG_g': vol / 1000 * S['density_PETG_g_cm3'] * (abs(ratios[0] - ratios[-1]) if len(ratios) > 1 else 0.0),
           'finest_step_mm': min(steps), 'seconds': round(time.time() - t, 1)}
    print("MASS_PART", path.name, round(row['PETG_20pct_g'], 2), "solid", round(row['solid_PETG_g'], 2), "fraction", round(ratios[-1], 4), f"({row['seconds']} s)", flush=True)
    return row


out = {'settings': S, 'method': "Astra's estimate_print_mass.py voxel method (ray-cast occupancy in print orientation, erode XY by 4 line widths and Z by the skins, 20 % infill in the remaining core), identical code on both packages' print-oriented STLs", 'fable': {}, 'astra': {}}
# Fable: astra-set STLs (the parts are the same in all variants except the wheel-arch cut; see README 8)
for p in sorted((FABLE / "stl").glob("*.stl")):
    out['fable'][p.stem] = estimate(p)
# Astra: top-level STLs (common parts) + the jaw sets
for p in sorted((ASTRA / "stl").glob("*.stl")):
    out['astra'][p.stem] = estimate(p)
for variant in ("astra", "fable", "roll4"):
    for p in sorted((ASTRA / "stl" / f"mounts_{variant}").glob("*.stl")):
        out['astra'][f"{variant}/{p.stem}"] = estimate(p)
# totals
hw = S['hardware_g_guess']
f = out['fable']
fab_20 = sum(r['PETG_20pct_g'] for r in f.values()); fab_solid = sum(r['solid_PETG_g'] for r in f.values())
bars = [k for k in f if k.startswith("BUMPER")]
fab_tpu = sum(r['PETG_20pct_g'] for k, r in f.items() if k not in bars) + sum(f[k]['exact_solid_volume_mm3_CAD'] / 1000 * S['density_TPU_g_cm3'] * 0.45 for k in bars)
out['totals'] = {'fable': {'printed_PETG_20pct_g': fab_20, 'printed_PETG_solid_g': fab_solid, 'total_PETG_20pct_plus_hw_g': fab_20 + hw, 'total_solid_plus_hw_g': fab_solid + hw,
                           'fable_own_basis_g': fab_solid - sum(f[k]['solid_PETG_g'] for k in bars) + sum(f[k]['exact_solid_volume_mm3_CAD'] / 1000 * S['density_TPU_g_cm3'] * 0.45 for k in bars),
                           'bars_TPU_45pct_printed_g': fab_tpu, 'bars_TPU_45pct_plus_hw_g': fab_tpu + hw,
                           'note': "fable_own_basis = README's 119.9: PETG solid hull + bars at 0.45 x solid TPU, no hardware"}}
common = [k for k in out['astra'] if "/" not in k and not k.startswith("clamp_")]   # the top-level stl/ also holds the default (astra) jaws: counted once via mounts_astra
for variant in ("astra", "fable", "roll4"):
    keys = common + [k for k in out['astra'] if k.startswith(variant + "/")]
    p20 = sum(out['astra'][k]['PETG_20pct_g'] for k in keys); ps = sum(out['astra'][k]['solid_PETG_g'] for k in keys)
    out['totals'][f'astra_{variant}'] = {'printed_PETG_20pct_g': p20, 'printed_PETG_solid_g': ps, 'total_PETG_20pct_plus_hw_g': p20 + hw, 'total_solid_plus_hw_g': ps + hw, 'parts': len(keys)}
try:
    ast = json.load(open(ASTRA / "mass_print_estimate.json"))['variants']
    out['totals']['astra_own_report'] = {v: {'total_PETG_20pct_g': ast[v]['total_PETG_20pct_g'], 'total_PETG_100pct_g': ast[v]['total_PETG_100pct_g']} for v in ast}
except Exception as e:
    out['totals']['astra_own_report'] = str(e)
(HERE / "mass_common.json").write_text(json.dumps(out, indent=1, default=float))
print("TOTALS", json.dumps(out['totals'], indent=1, default=float), flush=True)
sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
