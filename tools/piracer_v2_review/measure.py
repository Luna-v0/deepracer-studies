"""CPU, offline joint perspective fit in millimetres; reproducible manual observations.
Shared car geometry + focal length; per-image rigid pose and planar tape pose.
Wheel constraints compare silhouette support functions (16 directions), avoiding
incorrectly treating the tread's projected centre as the wheel axle centre.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import json, argparse
from pathlib import Path
import numpy as np, cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw
OUT=Path('out/analysis'); OBS=json.loads((OUT/'observations.json').read_text())
NAMES=['wheelbase','front_track','rear_track','wheel_radius','wheel_width','rear_pin_x','deck_bottom_z','pin_rear_top_z','tower_front_z','tower_rear_z','rail_top_z','tub_width','tub_bottom_z','tub_front_x','tub_rear_x','deck_offset_x','deck_pitch_deg','focal_px','k1','tower_span','tower_front_offset','tower_rear_offset','hub_axial_offset','shock_lower_span','shock_lower_z','shock_lower_offset']
P0=np.array([170,154,154,32,30,25,66,66,66,66,45,82,22,145,27,0,0,1200,0.,36,12,-12,2,76,25,4])
LO=np.array([140,120,120,25,20,5,40,40,40,40,25,60,6,120,10,-6,-6,850,-1e-10,20,-10,-30,-8,50,10,-15])
HI=np.array([210,190,190,42,45,50,95,95,95,95,65,115,40,185,45,6,6,1800,1e-10,60,30,10,15,120,45,15])
TH=np.linspace(0,2*np.pi,96,endpoint=False); Q=np.linspace(-1,1,9)
DIR=np.array([[np.cos(a),np.sin(a)] for a in np.linspace(0,2*np.pi,16,endpoint=False)])
CAD={'sfp':[20.25,44.33,7], 'sfc':[0,49.67,7],'sfm':[-20.25,44.33,7], 'srp':[20.25,-44.33,7],'src':[0,-49.67,7],'srm':[-20.25,-44.33,7], 'tip_p':[27,153.4,85.25],'tip_m':[-27,153.4,85.25],'aperture':[0,148.05,63.39]}
def deck_transform(v,p):
 v=np.asarray(v,float); a=np.deg2rad(p[16]); w=np.stack([v[...,1],-v[...,0],v[...,2]+4],axis=-1)
 rot=Rotation.from_euler('y',-a).as_matrix(); w=w@rot.T
 return w+np.array([p[5]+62.9+p[15],0,p[6]])
def centre(w,p):
 return np.array([p[0] if w[0]=='F' else 0, (1 if w[1]=='L' else -1)*p[1 if w[0]=='F' else 2]/2,p[3]])
def wheel(w,p):
 c=centre(w,p); r=p[3]-2.4*np.abs(Q)**6
 return c+np.stack([np.cos(TH)[:,None]*r[None,:],np.ones((len(TH),1))*Q[None,:]*p[4]/2,np.sin(TH)[:,None]*r[None,:]],axis=-1).reshape(-1,3)
def point(name,p):
 if name in CAD:return deck_transform(CAD[name],p)
 if name.startswith('hub_'):
  w=name[4:]; c=centre(w,p);c[1]+=(1 if w[1]=='L' else -1)*p[22];return c
 if name=='pin_r':return [p[5],0,p[7]]
 if name=='pin_f':return [p[5]+125.8,0,p[7]+2]
 if name.startswith('shock_'):
  front=name[6]=='f';sg=1 if name[-1]=='p' else -1
  return [p[0]+p[25] if front else -p[25],sg*p[23]/2,p[24]]
 if name.startswith('tower_'):
  front=name[6]=='f';sg=1 if name[-1]=='p' else -1
  return [p[0]+p[20] if front else p[21],sg*p[19]/2,p[8] if front else p[9]]
 if name.startswith('rail_'):
  front=name[5]=='f';sg=1 if name[-1] in ['p','l'] else -1
  return [p[13] if front else p[14],sg*p[11]/2,p[10]]
 if name.startswith('tub_'):
  # Low side wall at same longitudinal station as rail observations.
  if name in ['tub_bl','tub_br']:
   return [p[13] if name=='tub_bl' else p[14],p[11]/2,p[12]]
  return [p[13] if name=='tub_bf' else p[14],-p[11]/2,p[12]]
 raise KeyError(name)
def K(p,o):
 w,h=Image.open('out/photos/'+o['file']).size
 return np.array([[p[17],0,w/2],[0,p[17],h/2],[0,0,1.]])
def proj(x,p,v,o):
 return cv2.projectPoints(np.asarray(x,float).reshape(-1,3),v[:3],v[3:6],K(p,o),np.array([p[18],0,0,0,0.]))[0].reshape(-1,2)
def initialize(p,keys):
 poses=[]
 for key in keys:
  o=OBS[key]; xyz=[];uv=[]
  for name,pt in o['points'].items():
   xyz.append(point(name,p));uv.append(pt)
  if not o['deck']:
   for name,poly in o['wheels'].items():
    if name in o.get('exclude_wheels',[]):continue
    pp=np.array(poly);xyz.append(centre(name,p));uv.append((pp.min(0)+pp.max(0))/2)
  ok,r,t=cv2.solvePnP(np.array(xyz,float),np.array(uv,float),K(p,o),None,flags=cv2.SOLVEPNP_SQPNP)
  v=np.r_[r.ravel(),t.ravel()]
  if o['tape']:
   # Back-project tape endpoints onto z=2 mm, then initialise 2D line pose.
   R=cv2.Rodrigues(r)[0];C=-R.T@t.ravel(); rays=(np.linalg.inv(K(p,o))@np.c_[np.array(o['tape'])[:,1:],np.ones(len(o['tape']))].T).T@R
   X=C+(2-C[2])/rays[:,2,None]*rays
   s=np.array(o['tape'])[:,0];a=np.polyfit(s,X[:,:2],1); ang=np.arctan2(a[0,1],a[0,0]);v=np.r_[v,a[1],ang]
  poses.append(v)
 return poses

def residual(x,keys,detail=False):
 p=x[:len(P0)];cursor=len(P0);res=[];records=[]
 def put(z,key,feat,scale=1):
  zz=np.asarray(z).ravel();res.extend(zz/scale)
  if detail:records.append({'photo':key,'feature':feat,'residual_px':float(np.sqrt(np.mean(zz**2))),'n':len(zz)})
 for key in keys:
  o=OBS[key];n=9 if o['tape'] else 6;v=x[cursor:cursor+n];cursor+=n
  for name,uv in o['points'].items():
   sigma=2.0 if name in CAD else (6 if name.startswith('shock_') else (3 if name.startswith('hub') else 4))
   put(proj(point(name,p),p,v,o)[0]-uv,key,name,sigma)
  for name,poly in o['wheels'].items():
   if name in o.get('exclude_wheels',[]):continue
   pred=proj(wheel(name,p),p,v,o);pp=np.array(poly)
   mask=o.get('support_masks',{}).get(name)
   keep=np.ones(len(DIR),bool)
   if mask=='up':keep=DIR[:,1]<-.1
   if mask=='left':keep=DIR[:,0]<-.1
   if mask=='right':keep=DIR[:,0]>.1
   put(((pred@DIR.T).max(0)-(pp@DIR.T).max(0))[keep],key,'tyre_'+name,4.)
  for side,level,uvs in o.get('rails',[]):
   z=p[10] if level=='top' else p[12]
   ends=proj([[40,side*p[11]/2,z],[130,side*p[11]/2,z]],p,v,o)
   line=np.cross(np.r_[ends[0],1],np.r_[ends[1],1]);line/=np.linalg.norm(line[:2])
   put(np.c_[uvs,np.ones(len(uvs))]@line,key,'tub_'+level+str(side),4.)
  if o['tape']:
   tt=np.array(o['tape']);a=v[8];xyz=np.c_[v[6]+tt[:,0]*np.cos(a),v[7]+tt[:,0]*np.sin(a),np.full(len(tt),2.)]
   put(proj(xyz,p,v,o)-tt[:,1:],key,'tape',2.0)
 # Weak physical constraints, declared explicitly; no wheelbase/track size prior.
 put((p[8]-p[9])/5,'prior','tower_symmetry')
 put(p[15]/2,'prior','deck_slot_centred')
 put(p[16]/2,'prior','deck_level')
 put(p[18]/.08,'prior','radial_distortion')
 put((p[13]-145)/15,'prior','tub_front_station_guess')
 put((p[14]-27)/10,'prior','tub_rear_station_guess')
 return records if detail else np.asarray(res)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--resume',action='store_true');ap.add_argument('--crosscheck',action='store_true');args=ap.parse_args()
 keys=list(OBS);poses=initialize(P0,keys);x0=np.r_[P0,np.concatenate(poses)];lo=np.r_[LO,np.full(len(x0)-len(P0),-np.inf)];hi=np.r_[HI,np.full(len(x0)-len(P0),np.inf)]
 if args.resume and (OUT/'fit.json').exists():x0=np.array(json.loads((OUT/'fit.json').read_text())['x'])
 opt=least_squares(residual,x0,args=(keys,),bounds=(lo,hi),loss='soft_l1',f_scale=1.5,x_scale='jac',max_nfev=300,ftol=1e-8,verbose=1)
 p=opt.x[:len(P0)];cov=np.linalg.pinv(opt.jac.T@opt.jac)*np.sum(opt.fun**2)/max(1,len(opt.fun)-len(opt.x));sd=np.sqrt(np.diag(cov))[:len(P0)]
 print('\n'.join(f'{n}: {v:.4f} +/- {s:.4f} (formal)' for n,v,s in zip(NAMES,p,sd)))
 out={'parameter_names':NAMES,'values':dict(zip(NAMES,map(float,p))),'formal_sd':dict(zip(NAMES,map(float,sd))),'x':opt.x.tolist(),'cost':float(opt.cost),'n_residuals':len(opt.fun),'n_unknowns':len(opt.x),'success':bool(opt.success),'poses':{},'residuals':residual(opt.x,keys,True)}
 cursor=len(P0)
 for key in keys:
  o=OBS[key];n=9 if o['tape'] else 6;v=opt.x[cursor:cursor+n];cursor+=n;R=cv2.Rodrigues(v[:3])[0];C=-R.T@v[3:6]
  out['poses'][key]={'rvec':v[:3].tolist(),'tvec_mm':v[3:6].tolist(),'camera_position_mm':C.tolist(),'K':K(p,o).tolist(),'size':list(Image.open('out/photos/'+o['file']).size),'file':o['file'],'deck':o['deck'],'tape_pose':v[6:].tolist()}
  im=Image.open('out/photos/'+o['file']).convert('RGB');dr=ImageDraw.Draw(im)
  for name,uv in o['points'].items():
   a=proj(point(name,p),p,v,o)[0];dr.ellipse((uv[0]-5,uv[1]-5,uv[0]+5,uv[1]+5),outline='yellow',width=2);dr.line([tuple(uv),tuple(a)],fill='red',width=3);dr.ellipse((a[0]-4,a[1]-4,a[0]+4,a[1]+4),outline='cyan',width=2)
  for name,poly in o['wheels'].items():
   if name in o.get('exclude_wheels',[]):continue
   dr.line([tuple(x) for x in poly]+[tuple(poly[0])],fill='yellow',width=2)
   pts=proj(wheel(name,p),p,v,o);hull=cv2.convexHull(pts.astype('float32'))[:,0];dr.line([tuple(x) for x in hull]+[tuple(hull[0])],fill='cyan',width=3)
  for part in ['PiMount-Adapter-R7buggy-v2','PiMount v1.3-Plate-NoLegs','PiMount v1.3-Front','PiMount v1.3-Back'] if o['deck'] else []:
   vv=np.load(OUT/(part+'.npy'))
   if 'Adapter' in part:vv[:,1]-=62.9;vv[:,2]-=4
   elif 'Plate' in part:vv[:,2]-=12
   w=deck_transform(vv,p);pp=proj(w,p,v,o)
   # Sparse triangle edges reveal internal slots and bends, saved as diagnostic only.
   for tri in pp.reshape(-1,3,2)[::25]:dr.line([tuple(x) for x in tri]+[tuple(tri[0])],fill=(180,80,255),width=1)
  dr.rectangle((0,0,im.width,40),fill='#152631');dr.text((12,12),f'Photo {key} | yellow: observed | cyan: fitted tyre / point | purple: supplied CAD',fill='white')
  im.save(OUT/f'fit_{int(key):02}.jpg',quality=92)
 (OUT/'fit.json').write_text(json.dumps(out,indent=2))
 if args.crosscheck:
  checks={}
  for key in keys:
   # Refit each photograph's wheel geometry and camera pose; fixed metric landmarks,
   # heights and shared optics remove single-view gauge freedom. This is conditional.
   base=opt.x.copy();start=len(P0)+sum(9 if OBS[k]['tape'] else 6 for k in keys[:keys.index(key)]);n=9 if OBS[key]['tape'] else 6
   single=np.r_[p,base[start:start+n]];active=list(range(5))+list(range(len(P0),len(single)));z0=single[active]
   def fun(z):
    a=single.copy();a[active]=z;return residual(a,[key])
   rr=least_squares(fun,z0,loss='soft_l1',x_scale='jac',max_nfev=150)
   checks[key]={NAMES[i]:float(rr.x[i]) for i in range(5)}
  (OUT/'crosschecks.json').write_text(json.dumps(checks,indent=2));print('crosschecks',checks)
if __name__=='__main__':main()
