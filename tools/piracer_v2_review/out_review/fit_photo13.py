"""Withheld photo #13: own annotations, free rear track / tyre width.
Calibration (focal, chassis) explicitly conditional on earlier reconstruction.
Manual polygons trace rubber/pins, not table shadows. Bootstrap/sensitivity follows.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys,json,copy
from pathlib import Path
import numpy as np,cv2
from scipy.optimize import least_squares
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));import measure as m
O=ROOT/'out_review/analysis';F=json.load(open(ROOT/'out/analysis/fit.json'));p0=np.array(F['x'][:len(m.P0)])
obs={'file':'20261018_170716.jpg','deck':False,'points':{'pin_r':[562,762],'pin_f':[576,348],'tower_fp':[510,286],'tower_fm':[650,277],'tower_rp':[450,912],'tower_rm':[677,912]},
'wheels':{
'RL':[[112,814],[170,809],[222,817],[254,846],[274,894],[285,965],[275,1045],[244,1110],[202,1138],[141,1138],[97,1116],[64,1073],[43,1015],[43,961],[57,908],[79,856]],
'RR':[[906,821],[958,810],[1015,811],[1054,838],[1081,889],[1103,951],[1113,1015],[1105,1082],[1079,1127],[1030,1150],[962,1151],[917,1127],[890,1076],[875,1016],[872,945],[882,871]],
'FL':[[265,332],[308,327],[344,337],[365,374],[377,432],[375,489],[360,539],[338,561],[294,564],[264,547],[245,510],[241,457],[245,393]],
'FR':[[851,317],[895,313],[922,326],[939,362],[948,412],[945,466],[930,517],[903,551],[862,558],[834,537],[823,491],[822,433],[831,367]]},
 'tape':[[30,910,1166],[50,790,1170],[70,673,1174],[90,556,1179],[110,441,1183],[130,329,1186],[150,218,1190],[170,109,1194]]}
m.OBS={'13':copy.deepcopy(obs)}
(O/'photo13_observations.json').write_text(json.dumps(obs,indent=2))
# Focal/calibration uncertain, rear track and tyre width have no priors.
v0=m.initialize(p0,['13'])[0];x0=np.r_[p0,v0]
active0=[2,4]+list(range(len(p0),len(x0)))
lo=np.r_[m.LO,np.full(len(v0),-np.inf)];hi=np.r_[m.HI,np.full(len(v0),np.inf)];lo[4]=10;hi[4]=40

def solve(name,seed=x0,active=active0,priors=None,shape=2.4,do_draw=True):
 def wheel(w,p):
  c=m.centre(w,p);r=p[3]-shape*np.abs(m.Q)**6
  return c+np.stack([np.cos(m.TH)[:,None]*r[None,:],np.ones((len(m.TH),1))*m.Q[None,:]*p[4]/2,np.sin(m.TH)[:,None]*r[None,:]],axis=-1).reshape(-1,3)
 m.wheel=wheel
 def fun(z):
  x=seed.copy();x[active]=z;r=m.residual(x,['13'])
  if priors:r=np.r_[r,[(x[i]-p0[i])/sd for i,sd in priors.items()]]
  return r
 opt=least_squares(fun,seed[active],bounds=(lo[active],hi[active]),loss='soft_l1',f_scale=1.5,x_scale='jac',max_nfev=180,ftol=1e-8)
 x=seed.copy();x[active]=opt.x;cov=np.linalg.pinv(opt.jac.T@opt.jac)*sum(opt.fun**2)/max(1,len(opt.fun)-len(active));sd=np.sqrt(np.diag(cov));wi=active.index(4);ti=active.index(2)
 result={'name':name,'success':bool(opt.success),'cost':float(opt.cost),'width':float(x[4]),'rear_track':float(x[2]),'rear_outer_width':float(x[2]+x[4]),'width_formal_sd':float(sd[wi]),'rear_outer_formal_sd':float(np.sqrt(cov[wi,wi]+cov[ti,ti]+2*cov[wi,ti])),'x':x.tolist(),'values':dict(zip(m.NAMES,map(float,x[:len(p0)]))),'shoulder_drop_mm':shape,'active_indices':active,'priors':priors,'residuals':m.residual(x,['13'],True)}
 (O/(name+'.json')).write_text(json.dumps(result,indent=2))
 print(name,'width',result['width'],'outer',result['rear_outer_width'],'sd',result['width_formal_sd'],result['rear_outer_formal_sd'],'cost',result['cost'],flush=True)
 if do_draw:
  im=Image.open(ROOT/'out/photos'/obs['file']).convert('RGB');d=ImageDraw.Draw(im);p=x[:len(p0)];v=x[len(p0):]
  for w,poly in m.OBS['13']['wheels'].items():
   d.line([tuple(z) for z in poly]+[tuple(poly[0])],fill='yellow',width=3);pred=m.proj(m.wheel(w,p),p,v,m.OBS['13']);hull=cv2.convexHull(pred.astype('float32'))[:,0];d.line([tuple(z) for z in hull]+[tuple(hull[0])],fill='cyan',width=3)
  for key,uv in m.OBS['13']['points'].items():
   pred=m.proj(m.point(key,p),p,v,m.OBS['13'])[0];d.ellipse((uv[0]-5,uv[1]-5,uv[0]+5,uv[1]+5),outline='yellow',width=2);d.line([tuple(uv),tuple(pred)],fill='red',width=3)
  if m.OBS['13']['tape']:
   t=np.array(m.OBS['13']['tape']);world=np.c_[v[6]+t[:,0]*np.cos(v[8]),v[7]+t[:,0]*np.sin(v[8]),np.full(len(t),2.)];pred=m.proj(world,p,v,m.OBS['13'])
   for uv,pp in zip(t[:,1:],pred):d.line([tuple(uv),tuple(pp)],fill='red',width=3);d.ellipse((pp[0]-3,pp[1]-3,pp[0]+3,pp[1]+3),outline='cyan',width=2)
  font=ImageFont.truetype('/usr/share/fonts/TTF/DejaVuSans.ttf',20);d.rectangle((0,0,1200,75),fill='#152631');d.text((12,8),f'Photo 13 | {name} | yellow observed / cyan fitted',font=font,fill='white');d.text((12,40),f'Width {x[4]:.2f} mm / rear outer {x[2]+x[4]:.2f} mm | conditional calibration',font=font,fill='white');im.save(O/(name+'_overlay.jpg'),quality=95)
 return x,result

if __name__=='__main__':
 x,r=solve('photo13_conditional')
 priors={0:4,1:5,3:1.3,5:4,7:4,8:5,9:5,17:130}
 active=sorted(set(active0+list(priors)))
 xx,rr=solve('photo13_calibration_free',x,active,priors)
 for drop in [0,1.2,3.6]:solve('photo13_shoulder_'+str(drop).replace('.','p'),xx,active,priors,drop)
 m.OBS['13']['tape']=[]
 solve('photo13_without_tape',x,active0[:-3])
 m.OBS={'13':copy.deepcopy(obs)}
 # Rear tyre only support + same chassis point calibration; remove far tyre shape dependence.
 m.OBS['13']['wheels']={k:v for k,v in obs['wheels'].items() if k.startswith('R')}
 solve('photo13_rear_only',xx,active,priors)
