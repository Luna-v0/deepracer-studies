"""Leave-one-photo-out bundle fits; all remaining images share geometry and optics.
This exposes view leverage and does not replace the conservative error budget.
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from measure import OBS,NAMES,P0,LO,HI,residual
out=Path('out/analysis');f=json.loads((out/'fit.json').read_text());p=np.array(f['x'][:len(P0)]);results={}
for omit in OBS:
 keys=[k for k in OBS if k!=omit];vv=[]
 for k in keys:
  po=f['poses'][k];vv.extend(po['rvec']+po['tvec_mm']+po['tape_pose'])
 x=np.r_[p,vv];lower=np.r_[LO,np.full(len(vv),-np.inf)];upper=np.r_[HI,np.full(len(vv),np.inf)]
 # Interior initial value avoids a floating-roundoff bound rejection for fixed k1.
 x[18]=0
 fit=least_squares(residual,x,args=(keys,),bounds=(lower,upper),loss='soft_l1',f_scale=1.5,x_scale='jac',max_nfev=100,ftol=2e-7)
 results[omit]={'omit_photo':omit,'success':bool(fit.success),'cost':float(fit.cost),'parameters':{n:float(z) for n,z in zip(NAMES,fit.x[:len(P0)]) if n not in ['tub_front_x','tub_rear_x','k1']}}
 print('OMIT',omit,{n:round(results[omit]['parameters'][n],2) for n in ['wheelbase','front_track','rear_track','wheel_radius','wheel_width','deck_bottom_z','tub_bottom_z','focal_px']},flush=True)
(out/'leave_one_out.json').write_text(json.dumps(results,indent=2))
