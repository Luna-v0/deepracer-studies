import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys,json,copy
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0,str(Path(__file__).resolve().parent));import fit_roll as f
m=f.m;O=f.O
# Refresh derived values after using make_params.py's actual front-face aperture.
for file in O.glob('roll_*.json'):
 if 'x' not in (r:=json.loads(file.read_text())):continue
 r['derived']=f.derived(np.array(r['x'])[:27]);file.write_text(json.dumps(r,indent=2))
joint=np.array(json.load(open(O/'roll_joint.json'))['x'])
f.run('roll_forced_5p25',np.r_[joint[:26],5.25,joint[27:]],[i for i in range(len(joint)) if i!=26],120)
for delta in [-1.3,1.3]:
 seed=joint.copy();seed[3]+=delta;f.run('roll_radius_'+('minus' if delta<0 else 'plus'),seed,[i for i in range(len(seed)) if i!=3],120)
# Different roll per deck photograph. Tests whether 5.25 deg describes one pose,
# rather than a fixed mechanical deck mounting angle common to all images.
keys=list(m.OBS);poseparts={};c=27
for k in keys:
 n=9 if m.OBS[k]['tape'] else 6;poseparts[k]=joint[c:c+n];c+=n
seed=np.r_[joint[:26],[joint[26]]*3,joint[27:]]
def fun(x,detail=False):
 res=[];rows=[];cursor=29
 for k in keys:
  n=len(poseparts[k]);v=x[cursor:cursor+n];cursor+=n;roll=x[26+['3','5','6'].index(k)] if k in ['3','5','6'] else 0
  z=np.r_[x[:26],roll,v]
  r=m.residual(z,[k]);res.extend(r[:-6]);prior=r[-6:]
  if detail:rows.extend([r for r in m.residual(z,[k],True) if r['photo']!='prior'])
 return rows if detail else np.r_[res,prior]
lo=np.r_[m.LO[:26],[-12]*3,np.full(len(seed)-29,-np.inf)];hi=np.r_[m.HI[:26],[12]*3,np.full(len(seed)-29,np.inf)]
r=least_squares(fun,seed,bounds=(lo,hi),loss='soft_l1',f_scale=1.5,x_scale='jac',max_nfev=150,ftol=2e-7);cov=np.linalg.pinv(r.jac.T@r.jac)*sum(r.fun**2)/(len(r.fun)-len(r.x));sd=np.sqrt(np.diag(cov))
result={'cost':float(r.cost),'success':bool(r.success),'rolls_deg':dict(zip(['3','5','6'],r.x[26:29].tolist())),'rolls_formal_sd':dict(zip(['3','5','6'],sd[26:29].tolist())),'derived_by_photo':{k:f.derived(np.r_[r.x[:26],r.x[26+i]]) for i,k in enumerate(['3','5','6'])},'x':r.x.tolist(),'residuals':fun(r.x,True)}
(O/'roll_per_photo.json').write_text(json.dumps(result,indent=2));print('PERPHOTO',result['rolls_deg'],result['rolls_formal_sd'],result['cost'],flush=True)
