"""Fixed original camera poses. Uses original analytical landmark/support residuals,
with merged resolved dimensions after verifying the corresponding saved meshes.
No optimisation or changes to original data. RMS is per-feature RMS, as original.
"""
import sys, json
from pathlib import Path
import numpy as np, cv2
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import measure as m
OUT=ROOT/'out_review2/analysis';f=json.loads((ROOT/'out/analysis/fit.json').read_text())
a=json.loads((ROOT/'piracer_params.yaml').read_text());b=json.loads((ROOT/'v2/piracer_params.yaml').read_text());resolved=json.loads((ROOT/'v2/out/piracer_params.yaml').read_text())
x=np.array(f['x']);y=x.copy()
for i,n in enumerate(m.NAMES):
    if n in resolved['dimensions']:y[i]=resolved['dimensions'][n]['value']
def summarize(v):
    rows=m.residual(v,list(m.OBS),True);p=v[:len(m.NAMES)];out={}
    for key in m.OBS:
        po=f['poses'][key];R=cv2.Rodrigues(np.array(po['rvec']))[0];t=np.array(po['tvec_mm']);rr=[]
        for row in rows:
            if row['photo']!=key:continue
            name=row['feature']
            if name in m.OBS[key]['points']:pt=np.array(m.point(name,p))
            elif name.startswith('tyre_'):pt=m.centre(name[-2:],p)
            elif name.startswith('tub_'):pt=np.array([80,p[11]/2,p[10] if 'top' in name else p[12]])
            elif name=='tape':
                tp=po['tape_pose'];mm=np.mean(np.array(m.OBS[key]['tape'])[:,0]);pt=np.array([tp[0]+mm*np.cos(tp[2]),tp[1]+mm*np.sin(tp[2]),2])
            rr.append({**row,'residual_mm_image_plane':float(row['residual_px']*(R@pt+t)[2]/p[17])})
        out[key]={'rms_mm_image_plane':float(np.sqrt(np.mean([r['residual_mm_image_plane']**2 for r in rr]))),'features':rr}
    return out
orig,merged=summarize(x),summarize(y)
report={'dimensions_block_equal':a['dimensions']==b['dimensions'],'number_dimensions':len(a['dimensions']),'v2_dimension_count':len(b['dimensions']),'added_dimension_names':sorted(b['dimensions'].keys()-a['dimensions'].keys()),'changed_common_entries':{k:{'original':v,'v2':b['dimensions'][k]} for k,v in a['dimensions'].items() if v!=b['dimensions'].get(k)},'common_nominal_values_equal':all(v['value']==b['dimensions'][k]['value'] for k,v in a['dimensions'].items()),
        'max_resolved_parameter_rounding_mm_or_deg':float(abs(x[:len(m.NAMES)]-y[:len(m.NAMES)]).max()),
        'metric':'unweighted RMS of per-feature RMS in local image-plane mm, same as original measurement_audit.py; not 3D error',
        'original':orig,'merged':merged,'comparison':{k:{'original':orig[k]['rms_mm_image_plane'],'merged':merged[k]['rms_mm_image_plane'],'delta':merged[k]['rms_mm_image_plane']-orig[k]['rms_mm_image_plane']} for k in orig}}
(OUT/'fixed_pose_residuals.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:report[k] for k in ['dimensions_block_equal','number_dimensions','comparison']},indent=2))
