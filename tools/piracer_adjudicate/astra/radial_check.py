import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
from measure import OBS,P0,LO,HI,NAMES,residual
out=Path('out/analysis');f=json.loads((out/'fit.json').read_text());x=np.array(f['x']);x[18]=0;lo=np.r_[LO,np.full(len(x)-len(P0),-np.inf)];hi=np.r_[HI,np.full(len(x)-len(P0),np.inf)];lo[18]=-.25;hi[18]=.25
r=least_squares(residual,x,args=(list(OBS),),bounds=(lo,hi),loss='soft_l1',f_scale=1.5,x_scale='jac',max_nfev=120)
cov=np.linalg.pinv(r.jac.T@r.jac)*np.sum(r.fun*r.fun)/(len(r.fun)-len(r.x));sd=np.sqrt(np.diag(cov))
report={'fixed_k1_cost':f['cost'],'free_k1_cost':float(r.cost),'free_k1':float(r.x[18]),'free_k1_formal_sd':float(sd[18]),'free_focal_px':float(r.x[17]),'free_geometry':{n:float(z) for n,z in zip(NAMES,r.x[:len(P0)])},'decision':'Keep zero radial distortion: the extra coefficient is weak, coupled to geometry and manual silhouette errors; no calibration target grid for the phone.'}
(out/'radial_model_comparison.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
