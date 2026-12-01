"""Audit residuals, per-photo conditional checks and actual tape-plane homographies."""
import json,csv,math
from pathlib import Path
import cv2,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
from measure import OBS,NAMES,point,centre,proj,DIR,deck_transform
OUT=Path('out/analysis');F=json.loads((OUT/'fit.json').read_text());p=np.array(F['x'][:len(NAMES)]);P=json.loads(Path('piracer_params.yaml').read_text());rows=[];hom={}
for row in F['residuals']:
 if row['photo']=='prior':continue
 key=row['photo'];po=F['poses'][key];R=cv2.Rodrigues(np.array(po['rvec']))[0];t=np.array(po['tvec_mm']);name=row['feature']
 if name in OBS[key]['points']:x=np.array(point(name,p))
 elif name.startswith('tyre_'):x=centre(name[-2:],p)
 elif name.startswith('tub_'):x=np.array([80,p[11]/2,p[10] if 'top' in name else p[12]])
 elif name=='tape':
  tp=po['tape_pose'];mm=np.mean(np.array(OBS[key]['tape'])[:,0]);x=np.array([tp[0]+mm*np.cos(tp[2]),tp[1]+mm*np.sin(tp[2]),2])
 else:continue
 mmpp=(R@x+t)[2]/p[17];rows.append({**row,'mm_per_pixel_at_feature_depth':float(mmpp),'residual_mm_image_plane':float(row['residual_px']*mmpp)})
with open(OUT/'feature_residuals.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(OUT/'feature_residuals.json').write_text(json.dumps(rows,indent=2))
# Independently refit each selected height/width in each image, keeping camera/core
# geometry fixed. This is a consistency check, NOT independent full calibration.
checks={}
for key,o in OBS.items():
 po=F['poses'][key];vv=np.r_[po['rvec'],po['tvec_mm'],po['tape_pose']]
 checks[key]={}
 for var in ['deck_bottom_z','tower_front_z','tower_rear_z','rail_top_z','tub_bottom_z','tub_width']:
  idx=NAMES.index(var);names=[]
  if var=='deck_bottom_z':names=[n for n in o['points'] if n in ['sfp','sfc','sfm','srp','src','srm','tip_p','tip_m','aperture']]
  elif var=='tower_front_z':names=[n for n in o['points'] if n.startswith('tower_f')]
  elif var=='tower_rear_z':names=[n for n in o['points'] if n.startswith('tower_r')]
  lines=[line for line in o.get('rails',[]) if (var=='rail_top_z' and line[1]=='top') or (var=='tub_bottom_z' and line[1]=='bottom') or var=='tub_width'] if var in ['rail_top_z','tub_bottom_z','tub_width'] else []
  if not names and not lines:continue
  def fun(z):
   q=p.copy();q[idx]=z[0];res=[]
   for n in names:res.extend(proj(point(n,q),q,vv,o)[0]-o['points'][n])
   for side,level,uvs in lines:
    zz=q[10] if level=='top' else q[12];ends=proj([[40,side*q[11]/2,zz],[130,side*q[11]/2,zz]],q,vv,o);line=np.cross(np.r_[ends[0],1],np.r_[ends[1],1]);line/=np.linalg.norm(line[:2]);res.extend(np.c_[uvs,np.ones(len(uvs))]@line)
   return res
  r=least_squares(fun,[p[idx]],loss='soft_l1',f_scale=4);checks[key][var]=float(r.x[0])
# Two top-view corner checks at the shared rail height.
for key,pts in {'8':[[423,598],[759,598],[431,1107],[697,1112]],'9':[[436,594],[744,589],[432,1044],[694,1050]]}.items():
 po=F['poses'][key];R=cv2.Rodrigues(np.array(po['rvec']))[0];C=-R.T@np.array(po['tvec_mm']);rays=np.c_[pts,np.ones(len(pts))]@np.linalg.inv(np.array(po['K'])).T@R;X=C+(p[10]-C[2])/rays[:,2,None]*rays;checks[key]['tub_corners_backprojected_mm']=X.tolist()
for key,o in OBS.items():
 if not o['tape']:continue
 po=F['poses'][key];R=cv2.Rodrigues(np.array(po['rvec']))[0];t=np.array(po['tvec_mm']);K=np.array(po['K']);H=K@np.column_stack([R[:,0],R[:,1],t+2*R[:,2]]);H/=H[2,2]
 hom[key]={'tape_plane_z_mm':2,'H_worldXY_mm_to_image_px':H.tolist(),'H_inverse_image_px_to_worldXY_mm':np.linalg.inv(H).tolist(),'tape_pose_tx_ty_theta_mm_rad':po['tape_pose'],'warning':'Only the tape/table plane is rectified; elevated tyres/deck are not on this plane.'}
 # Rectify the tape plane in its own tape coordinate basis: 5 px per mm.
 tx,ty,a=po['tape_pose'];ca,sa=np.cos(a),np.sin(a);T=np.array([[ca,-sa,tx],[sa,ca,ty],[0,0,1.]])
 # output u=tape-mm*5 + 60, v=cross-tape-mm*5+130
 S=np.array([[5.,0,60],[0,5,130],[0,0,1.]])
 rect=cv2.warpPerspective(cv2.imread('out/photos/'+o['file']),S@np.linalg.inv(H@T),(960,300),flags=cv2.INTER_LINEAR,borderValue=(30,35,40))
 im=Image.fromarray(cv2.cvtColor(rect,cv2.COLOR_BGR2RGB));d=ImageDraw.Draw(im)
 for cm in range(18):x=60+cm*50;d.line((x,120,x,150),fill='cyan',width=1);d.text((x+2,145),str(cm)+'cm',fill='cyan')
 d.rectangle((0,0,960,28),fill='#152631');d.text((8,8),f'Photo {key}: tape/table plane rectification | 5 px/mm | elevated car will be distorted',fill='white');im.save(OUT/f'tape_rectified_{key}.jpg',quality=92)
(OUT/'tape_homographies.json').write_text(json.dumps(hom,indent=2));(OUT/'height_width_crosschecks.json').write_text(json.dumps(checks,indent=2))
summary={}
for key in OBS:
 rr=[r for r in rows if r['photo']==key]
 summary[key]={'photo':OBS[key]['file'],'rms_mm_image_plane':float(np.sqrt(np.mean([r['residual_mm_image_plane']**2 for r in rr]))),'max_feature_rms_mm':max(r['residual_mm_image_plane'] for r in rr),'by_feature':{r['feature']:round(r['residual_mm_image_plane'],3) for r in rr}}
(OUT/'residual_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(checks,indent=2));print(json.dumps(summary,indent=2))
