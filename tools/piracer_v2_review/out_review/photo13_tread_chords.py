"""Second #13 estimator: back-project paired tread-edge pixels onto a cylindrical
rolling surface, without fitting tyre width. This measures visible tread width,
not necessarily maximum sidewall width. Pose calibration remains conditional.
"""
import json,sys
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
O=Path('out_review/analysis');obs=json.load(open(O/'photo13_observations.json'))
chords=[{'row':950,'left':[50,201],'right':[939,1102]},{'row':1000,'left':[43,198],'right':[946,1112]},{'row':1050,'left':[51,202],'right':[950,1110]}]
results=[]
for fit in ['photo13_conditional','photo13_calibration_free','photo13_without_tape']:
 f=json.load(open(O/(fit+'.json')));x=np.array(f['x']);p=x[:26];v=x[26:];R=cv2.Rodrigues(v[:3])[0];C=-R.T@v[3:6];K=np.array([[p[17],0,600],[0,p[17],800],[0,0,1.]])
 def rayhit(uv,rr):
  d=R.T@np.linalg.solve(K,np.r_[uv,1]);A=d[0]**2+d[2]**2;B=2*(C[0]*d[0]+(C[2]-p[3])*d[2]);CC=C[0]**2+(C[2]-p[3])**2-rr**2;disc=B*B-4*A*CC
  if disc<0:return None
  t=(-B-np.sqrt(disc))/(2*A);return C+t*d
 for radius_delta in [-1,0,1]:
  for chord in chords:
   pts=[rayhit([u,chord['row']],p[3]+radius_delta) for u in chord['left']+chord['right']]
   if any(t is None for t in pts):continue
   ys=[pt[1] for pt in pts]
   results.append({'calibration':fit,'rolling_radius_delta_mm':radius_delta,'row':chord['row'],'left_tread_width':abs(ys[0]-ys[1]),'right_tread_width':abs(ys[2]-ys[3]),'rear_outer_at_chord':abs(ys[0]-ys[3])})
(O/'photo13_tread_chords.json').write_text(json.dumps({'digitized_chords':chords,'results':results,'pixel_edge_sd_assumed':3,'warning':'Rolling surface, camera calibration and manual tread/sidewall boundary are assumptions; not independent of the prior chassis fit.'},indent=2))
for fit in sorted(set(r['calibration'] for r in results)):
 z=[r for r in results if r['calibration']==fit and r['rolling_radius_delta_mm']==0];print(fit,[(round(r['left_tread_width'],2),round(r['right_tread_width'],2),round(r['rear_outer_at_chord'],2)) for r in z])
im=Image.open('out/photos/'+obs['file']).convert('RGB');dr=ImageDraw.Draw(im);font=ImageFont.truetype('/usr/share/fonts/TTF/DejaVuSans.ttf',20)
for c in chords:
 for pair in ['left','right']:
  u0,u1=c[pair];v=c['row'];dr.line((u0,v,u1,v),fill='cyan',width=3)
  for u in [u0,u1]:dr.ellipse((u-4,v-4,u+4,v+4),fill='yellow')
  dr.text((u0,v-24),str(v),font=font,fill='cyan')
dr.rectangle((0,0,1200,80),fill='#152631');dr.text((12,10),'Photo 13 | paired tread-edge chords | alternative to silhouette support',font=font,fill='white');dr.text((12,42),'Back-projection uses radius + solved pose; tread boundary is manually selected',font=font,fill='white');im.save(O/'photo13_tread_chords_overlay.jpg',quality=95)
