import sys,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,str(Path(__file__).resolve().parent));import fit_roll as f
m=f.m;O=f.O
for name in ['roll_joint','roll_fixed_zero_refit','roll_photo5_deck_tape','roll_forced_5p25']:
 r=json.load(open(O/(name+'.json')));p=np.array(r['x'][:27]);key='5';o=r['observations'][key];v=np.r_[r['poses'][key]['rvec'],r['poses'][key]['tvec_mm'],r['poses'][key]['tape_pose']]
 im=Image.open(f.ROOT/'out/photos'/o['file']).convert('RGB');d=ImageDraw.Draw(im);font=ImageFont.truetype('/usr/share/fonts/TTF/DejaVuSans.ttf',18)
 for n,uv in o['points'].items():
  pp=m.proj(m.point(n,p),p,v,o)[0];d.ellipse((uv[0]-5,uv[1]-5,uv[0]+5,uv[1]+5),outline='yellow',width=2);d.ellipse((pp[0]-4,pp[1]-4,pp[0]+4,pp[1]+4),outline='cyan',width=2);d.line([tuple(uv),tuple(pp)],fill='red',width=2)
 for w,poly in o['wheels'].items():
  d.line([tuple(t) for t in poly]+[tuple(poly[0])],fill='yellow',width=2);pp=m.proj(m.wheel(w,p),p,v,o);h=cv2.convexHull(pp.astype('float32'))[:,0];d.line([tuple(t) for t in h]+[tuple(h[0])],fill='cyan',width=3)
 # Plate perimeter at top, no separate camera optimising or misleading ground rectification.
 outline=np.array([[-53.75,-55,4],[-53.75,55,4],[53.75,55,4],[53.75,-55,4],[-53.75,-55,4]])
 pp=m.proj(f.transform(outline,p),p,v,o);d.line([tuple(t) for t in pp],fill=(180,80,255),width=3)
 tt=np.array(o['tape']);wp=np.c_[v[6]+tt[:,0]*np.cos(v[8]),v[7]+tt[:,0]*np.sin(v[8]),np.full(len(tt),2.)];pr=m.proj(wp,p,v,o)
 for uv,q in zip(tt[:,1:],pr):
  d.line([tuple(uv),tuple(q)],fill='red',width=3);d.ellipse((q[0]-4,q[1]-4,q[0]+4,q[1]+4),outline='cyan',width=2)
 d.rectangle((0,0,1200,82),fill='#152631');d.text((12,9),f'Photo 5 | {name} | yellow observations, cyan fit, purple plate rectangle',font=font,fill='white');d.text((12,40),f'Roll {p[26]:.2f} deg | centre plate {r["derived"]["plate_top_centre_z"]:.2f} mm | lens {r["derived"]["lens_z_assumed_same_module_offset"]:.2f} mm',font=font,fill='white');im.save(O/(name+'_photo5_overlay.jpg'),quality=95)
