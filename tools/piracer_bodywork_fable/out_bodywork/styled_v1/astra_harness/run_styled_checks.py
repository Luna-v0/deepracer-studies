"""Second-opinion acceptance: Astra's trajectory harness (piracer_bodywork_astra/review/run_checks.py + common.py, READ-ONLY) run on the
styled_v1 geometry. Copied logic; only the geometry source, the dressed-filter design dict and the output folder are changed.
Run from the fable workspace root:  ./run_blender.sh out_bodywork/styled_v1/astra_harness/run_styled_checks.py -- astra fable roll4
Outputs: astra_harness/checks/styled_<variant>.json, astra_harness/trajectories/styled_<variant>.csv, astra_harness/summary.json"""
import sys, os, time, csv, json, math, types
from pathlib import Path
import numpy as np
import bpy
HERE = Path(__file__).resolve().parent          # styled_v1/astra_harness (outputs)
STYLED = HERE.parent                            # styled_v1
ASTRA = STYLED.parent.parent.parent / 'piracer_bodywork_astra'   # read-only
A = ASTRA / 'out_bodywork'; R = HERE

def load_prefix(name, path, marker=None):
    m = types.ModuleType(name); m.__file__ = str(path); s = path.read_text(); s = s.split(marker)[0] if marker else s
    exec(compile(s, str(path), 'exec'), m.__dict__); return m
H = load_prefix('astra_harness', A / 'verify_bodywork.py')

def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist()))
def sdir(variant): return STYLED if variant == 'astra' else STYLED / ('variant_' + variant)
def frame(variant):
    _, _, D = H.camera_pose(variant); a = math.radians(D['deck_pitch_deg']); r = math.radians(D.get('deck_roll_deg', 0))
    Ry = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]]); Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    rot = Ry @ Rx; origin = rot @ np.array([0, 0, 8]) + [D['rear_pin_x'] + 62.9 + D['deck_offset_x'], 0, D['deck_bottom_z']]; return rot, origin
def geometry(variant):
    return json.loads((sdir(variant) / 'geometry_vehicle_mm.json').read_text())
def evidence(variant): return json.loads((A / 'analysis' / f'evidence_{variant}.json').read_text()), np.load(A / 'analysis' / f'evidence_{variant}.npz')
def dressed(variant, entries, data):
    """Astra's copy of Fable's optimistic point-deletion filter (same rule, styled design dict). Not a routed cable model."""
    rot, origin = frame(variant); G = json.loads((sdir(variant) / 'checks.json').read_text())['design']; es = []; audit = []
    soft_names = json.loads((HERE / 'soft_objects.json').read_text())[variant]
    for e in entries:
        ee = dict(e); v = data[e['key'] + '_v'].copy(); f = data[e['key'] + '_f']
        soft = e['category'] == 'ribbon' or e['name'] in soft_names
        if soft:
            pts, _ = H.surface_samples(v, f, 2.); pb = (pts - origin) @ rot; x, y, z = pb.T; frac = np.clip((x - 60) / 75, 0, 1)
            w = G['W'] + (G['Wn'] - G['W']) * frac; zr = G['Z_roof_in'] + (G['Z_nose_in'] - G['Z_roof_in']) * np.clip((x - G['X_ramp0']) / (G['X_ramp1'] - G['X_ramp0']), 0, 1)
            keep = (abs(y) <= w - 11) & (x >= G['X_rear_in'] + 11) & (z <= zr - 11)
            audit.append({'name': e['name'], 'samples': len(pts), 'retained': int(keep.sum()), 'fraction_deleted': float(1 - keep.mean())})
            if not keep.any(): continue
            v = pts[keep]; ee['lo'] = v.min(0).tolist(); ee['hi'] = v.max(0).tolist()
        es.append(ee)
    return es, audit

def sweep(tree, sv, boxes, dress, C, out):
    sets = {'as_modelled': boxes, 'dressed_filtered': [e for e in dress if e['category']]}; allboxes = sum(sets.values(), []); los = np.array([e['lo'] for e in allboxes]); his = np.array([e['hi'] for e in allboxes]); centers = np.array([(np.array(e['lo']) + e['hi']) / 2 for e in boxes]); rows = {k: [] for k in sets}
    dirs = {'front': [1, 0, 0], 'rear': [-1, 0, 0], 'left': [0, 1, 0], 'right': [0, -1, 0], 'roof': [0, 0, 1], 'front_left_45': [1, 1, 0], 'front_right_45': [1, -1, 0], 'roof_left_45': [0, 1, 1], 'roof_right_45': [0, -1, 1]}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as ff:
        writer = csv.writer(ff); writer.writerow(['direction', 'impactor', 'u_mm', 'v_mm', 'contact', 'travel_mm', 'mode', 'gap_mm', 'required_mm', 'object', 'category', 'pass', 'start_x', 'start_y', 'start_z'])
        for label, nn in dirs.items():
            n = np.array(nn, dtype=float); n /= np.linalg.norm(n); d = -n; seed = np.array([0, 0, 1.]) if abs(n[2]) < .9 else np.array([0, 1., 0]); e1 = np.cross(n, seed); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1); corner = np.vstack([H.box_corners(e['lo'], e['hi']) for e in boxes]); uv = np.stack([corner @ e1, corner @ e2], 1)
            targets = {tuple(np.round(p, 3)) for p in np.stack([centers @ e1, centers @ e2], 1)}; targets.add((float(C @ e1), float(C @ e2)))
            for u in np.arange(uv[:, 0].min(), uv[:, 0].max() + .01, 18):
                for v in np.arange(uv[:, 1].min(), uv[:, 1].max() + .01, 18): targets.add((float(u), float(v)))
            for typ, r, eline in [('sphere_40', 20, None), ('edge_15_axis_u', 7.5, e1), ('edge_15_axis_v', 7.5, e2)]:
                line = np.zeros((1, 3)) if eline is None else np.linspace(-30, 30, 21)[:, None] * eline; error = 0 if eline is None else 1.5; req = 10 if n[2] > 0 else 5
                rr = {k: {'direction': label, 'impactor': typ, 'required_mm': req, 'trajectories': len(targets), 'counts': {'pass': 0, 'fail': 0, 'no_shell_contact': 0}, 'min_by_category_mm': {}, 'worst': None} for k in sets}
                for u, v in sorted(targets):
                    a = u * e1 + v * e2 + n * ((sv @ n).max() + r + 30); T, contact, hit = H.cast_shape(tree, a, d, r, line); T += 3; clear = np.full(len(allboxes), np.inf); when = np.zeros(len(allboxes))
                    for off in line:
                        dist, at = H.segment_boxes(a + off, d, T, los, his); better = dist - r - error < clear; clear[better] = dist[better] - r - error; when[better] = at[better]
                    start = 0
                    for mode, bb in sets.items():
                        cc = clear[start:start + len(bb)]; m = int(cc.argmin()); gap = float(cc[m]); row = rr[mode]; row['counts']['pass' if gap >= req else 'fail'] += 1; row['counts']['no_shell_contact'] += int(not hit)
                        for e, gapcat in zip(bb, cc): row['min_by_category_mm'][e['category']] = min(row['min_by_category_mm'].get(e['category'], 1e10), float(gapcat))
                        rec = {'min_gap_mm': gap, 'object': bb[m]['name'], 'category': bb[m]['category'], 'start_mm': a.tolist(), 'direction_inward': d.tolist(), 'first_shell_contact_centre_mm': contact.tolist(), 'closest_path_centre_mm': (a + d * when[start + m]).tolist(), 'contact_found': hit, 'radius_mm': r}
                        if row['worst'] is None or gap < row['worst']['min_gap_mm']: row['worst'] = rec
                        writer.writerow([label, typ, u, v, int(hit), T, mode, gap, req, bb[m]['name'], bb[m]['category'], int(gap >= req), *a]); start += len(bb)
                for mode, row in rr.items(): row['pass'] = row['counts']['fail'] == 0; rows[mode].append(row)
                print('SWEEP', label, typ, {k: r['counts']['fail'] for k, r in rr.items()}, flush=True)
    return {k: {'rows': rs, 'failed': sum(x['counts']['fail'] for x in rs), 'tested': sum(x['trajectories'] for x in rs), 'pass': all(x['pass'] for x in rs), 'worst': min(rs, key=lambda x: x['worst']['min_gap_mm'])} for k, rs in rows.items()}

def camera_only(csvpath):
    """camera-only failed paths (as modelled): rows whose limiting object is a camera part, as in Astra's supplement."""
    n = 0
    with open(csvpath) as f:
        for row in csv.DictReader(f):
            if row['mode'] == 'as_modelled' and row['pass'] == '0' and row['category'] == 'camera': n += 1
    return n

def main():
    args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else ['astra']
    summary = {}
    for variant in args:
        dest = R / 'checks' / f'styled_{variant}.json'
        print('BEGIN styled', variant, flush=True); t = time.time(); g = geometry(variant); sv, sf = H.join(g.values()); tree = H.bvh(sv, sf)
        entries, data = evidence(variant); boxes = [e for e in entries if e['category']]; dress, audit = dressed(variant, entries, data); C, rot, D = H.camera_pose(variant)
        result = {'design': 'styled_v1', 'variant': variant, 'algorithm': H.Q, 'deflection_mm': 3, 'dressed_filter_audit': audit, 'bounds_mm': [sv.min(0).tolist(), sv.max(0).tolist()]}
        result['clearances'] = H.clearances(tree, entries, data); print('CLEAR', result['clearances']['groups'], flush=True)
        result['fov'] = H.fov_check(sv, sf, C, rot); print('FOV', result['fov'], flush=True)
        result['walls'] = {mode: H.walls(sv, bb) for mode, bb in [('as_modelled', boxes), ('dressed_filtered', [e for e in dress if e['category']])]}
        result['motion'] = H.motion(tree, entries, data, D); print('MOTION', result['motion']['min_clearance_mm'], [(r['object'], round(r['conservative_min_mm'], 2)) for r in result['motion']['rows'] if not r['pass']], flush=True)
        result['finite'] = sweep(tree, sv, boxes, dress, C, R / 'trajectories' / f'styled_{variant}.csv'); result['elapsed_seconds'] = time.time() - t; save(dest, result)
        cam = camera_only(R / 'trajectories' / f'styled_{variant}.csv')
        summary[variant] = {'failed_modelled': result['finite']['as_modelled']['failed'], 'failed_dressed': result['finite']['dressed_filtered']['failed'], 'trajectories': result['finite']['as_modelled']['tested'] // 1,
                            'camera_only_failed': cam, 'static_groups_min_mm': result['clearances']['groups'], 'intersections': result['clearances'].get('intersections', result['clearances'].get('triangle_intersections')),
                            'fov': result['fov'], 'motion_min_mm': result['motion']['min_clearance_mm'], 'motion_failed': [(r['object'], round(r['conservative_min_mm'], 2)) for r in result['motion']['rows'] if not r['pass']],
                            'walls': {k: v.get('pass', v) if isinstance(v, dict) else v for k, v in result['walls'].items()}, 'elapsed_s': round(time.time() - t)}
        save(R / 'summary.json', summary)
        print('DONE styled', variant, round(time.time() - t), json.dumps(summary[variant], default=str)[:1500], flush=True)
main(); sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
