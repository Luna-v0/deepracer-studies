"""Extend the original bundle by deck roll without changing measure.py or out/.
Right-handed +roll about vehicle +X raises the +Y (left) deck edge.
R = Ry(-pitch) Rx(roll), about the original deck datum.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys,json,copy,time
from pathlib import Path
import numpy as np,cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));import measure as m
O=ROOT/'out_review/analysis';F=json.load(open(ROOT/'out/analysis/fit.json'));oldn=len(m.P0);base=np.array(F['x']);obs0=copy.deepcopy(m.OBS)
m.NAMES=m.NAMES+['deck_roll_deg'];m.P0=np.r_[m.P0,0];m.LO=np.r_[m.LO,-12.];m.HI=np.r_[m.HI,12.];m.LO[4]=14;m.HI[4]=36

def transform(v,p):
 v=np.asarray(v,float);w=np.stack([v[...,1],-v[...,0],v[...,2]+4],axis=-1)
 rot=Rotation.from_euler('y',-p[16],degrees=True).as_matrix()@Rotation.from_euler('x',p[26],degrees=True).as_matrix()
 return w@rot.T+np.array([p[5]+62.9+p[15],0,p[6]])
m.deck_transform=transform
keys=list(m.OBS);x0=np.r_[base[:oldn],0,base[oldn:]]

def derived(p):
 plate=transform([0,0,4],p) # plate top: original plate z16 minus12 =>4
 lens_hole=transform([0,149.5,63],p) # actual front-face aperture datum used by make_params.py
 # Original lens offset in the deck frame is not observed. Rotate it with the deck.
 oldp=np.r_[base[:oldn],0];hole0=transform([0,149.5,63],oldp)
 dims=json.load(open(ROOT/'piracer_params.yaml'))['dimensions'];lens0=np.array([dims['camera_'+a]['value'] for a in 'xyz']);R0=Rotation.from_euler('y',-oldp[16],degrees=True).as_matrix();off=R0.T@(lens0-hole0)
 R=Rotation.from_euler('y',-p[16],degrees=True).as_matrix()@Rotation.from_euler('x',p[26],degrees=True).as_matrix();lens=lens_hole+R@off
 return {'plate_top_centre_z':float(plate[2]),'lens_hole_z':float(lens_hole[2]),'lens_z_assumed_same_module_offset':float(lens[2]),'left_edge_top_z':float(transform([-53.75,0,4],p)[2]),'right_edge_top_z':float(transform([53.75,0,4],p)[2])}

def run(name,seed,active=None,maxn=150):
 if active is None:active=np.arange(len(seed))
 else:active=np.array(active)
 lo=np.r_[m.LO,np.full(len(seed)-len(m.P0),-np.inf)];hi=np.r_[m.HI,np.full(len(seed)-len(m.P0),np.inf)]
 def f(z):
  xx=seed.copy();xx[active]=z;return m.residual(xx,keys)
 start=time.time();print('START',name,flush=True)
 opt=least_squares(f,seed[active],bounds=(lo[active],hi[active]),loss='soft_l1',f_scale=1.5,x_scale='jac',max_nfev=maxn,ftol=2e-7)
 xx=seed.copy();xx[active]=opt.x;p=xx[:len(m.P0)];dof=max(1,len(opt.fun)-len(active));cov=np.linalg.pinv(opt.jac.T@opt.jac)*np.sum(opt.fun**2)/dof
 sd=np.sqrt(np.diag(cov));der=derived(p);der_sd={}
 for target in der:
  grad=[]
  for idx in active:
   q=p.copy()
   if idx>=len(p):grad.append(0);continue
   q[idx]+=.0001;grad.append((derived(q)[target]-der[target])/.0001)
  grad=np.array(grad);der_sd[target]=float(np.sqrt(max(0,grad@cov@grad)))
 result={'name':name,'success':bool(opt.success),'message':opt.message,'cost':float(opt.cost),'weighted_sum_squares':float(np.sum(opt.fun**2)),'nfev':opt.nfev,'seconds':time.time()-start,'values':dict(zip(m.NAMES,map(float,p))),'formal_sd':{m.NAMES[i]:float(s) for i,s in zip(active,sd) if i<len(p)},'derived':der,'derived_formal_sd':der_sd,'x':xx.tolist(),'residuals':m.residual(xx,keys,True),'keys':keys,'observations':copy.deepcopy(m.OBS)}
 cursor=len(m.P0);result['poses']={}
 for key in keys:
  n=9 if m.OBS[key]['tape'] else 6;v=xx[cursor:cursor+n];cursor+=n
  result['poses'][key]={'rvec':v[:3].tolist(),'tvec_mm':v[3:6].tolist(),'tape_pose':v[6:].tolist()}
 (O/(name+'.json')).write_text(json.dumps(result,indent=2));print(name,json.dumps({'cost':result['cost'],'seconds':result['seconds'],'roll':p[26],**der,'formal_sd':der_sd}),flush=True)
 return xx

if __name__=='__main__':
 joint=run('roll_joint',x0)
 no_roll=joint.copy();no_roll[26]=0;run('roll_fixed_zero_refit',no_roll,[i for i in range(len(no_roll)) if i!=26],100)
 # Sensitivity: #5 tape is the contested ground anchor; keep all tyres and #9 tape.
 m.OBS=copy.deepcopy(obs0);m.OBS['5']['tape']=[]
 cur=len(m.P0);parts=[]
 for k in keys:
  n=9 if obs0[k]['tape'] else 6;v=joint[cur:cur+n];cur+=n;parts.append(v[:6] if k=='5' else v)
 no5=np.r_[joint[:len(m.P0)],np.concatenate(parts)];run('roll_without_photo5_tape',no5,maxn=120)
 # #5-only conditional fit, fixed chassis dimensions/focal; pose and tape re-solved.
 m.OBS=copy.deepcopy(obs0);keys=['5'];v=np.r_[F['poses']['5']['rvec'],F['poses']['5']['tvec_mm'],F['poses']['5']['tape_pose']];single=np.r_[joint[:len(m.P0)],v]
 run('roll_photo5_all',single,[6,15,16,26]+list(range(len(m.P0),len(single))),120)
 # Tape and deck only: ground relation without tyre support. Roll is deck relative to tape.
 m.OBS['5']['wheels']={}
 run('roll_photo5_deck_tape',single,[6,15,16,26]+list(range(len(m.P0),len(single))),150)
