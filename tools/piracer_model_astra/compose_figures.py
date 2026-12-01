"""50%-opacity model/photo composites, explicit outlines, captions, and stage strip."""
from PIL import Image,ImageDraw,ImageFont
import cv2,numpy as np,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'out';obs=json.loads((OUT/'analysis/observations.json').read_text());res=json.loads((OUT/'analysis/residual_summary.json').read_text())
def font(s):
 try:return ImageFont.truetype('/usr/share/fonts/TTF/DejaVuSans.ttf',s)
 except OSError:return ImageFont.load_default(size=s)
for key,o in obs.items():
 path=OUT/'overlays'/f'model_{int(key):02}.png'
 if not path.exists():continue
 model=Image.open(path).convert('RGBA');base=Image.open(OUT/'photos'/o['file']).convert('RGB');a=np.array(model)[:,:,3];layer=model.copy();layer.putalpha(Image.fromarray((a.astype(float)*.5).astype('uint8')));im=Image.alpha_composite(base.convert('RGBA'),layer).convert('RGB')
 arr=np.array(im);contours,_=cv2.findContours((a>80).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(arr,contours,-1,(0,230,235),2)
 im=Image.fromarray(arr);dr=ImageDraw.Draw(im);dr.rectangle((0,0,im.width,64),fill='#152631');dr.text((14,9),f'PHOTO {int(key):02}  /  SOLVED CAMERA  /  MODEL AT 50% OPACITY',font=font(16),fill='white');dr.text((14,34),f'Cyan: rendered outline. Landmark/support RMS {res[key]["rms_mm_image_plane"]:.2f} mm in image plane; not a 3D accuracy claim.',font=font(14),fill='#bfd0d7');im.save(OUT/'overlays'/f'overlay_{int(key):02}.jpg',quality=95)
# Contact sheet explicitly names each full-size image, useful as an index.
files=sorted((OUT/'overlays').glob('overlay_*.jpg'))
if files:
 sheet=Image.new('RGB',(1680,2*770),'#152631');dr=ImageDraw.Draw(sheet)
 for i,f in enumerate(files):
  im=Image.open(f);im.thumbnail((400,700));x=(i%4)*420+(420-im.width)//2;y=(i//4)*770+35;sheet.paste(im,(x,y));dr.text(((i%4)*420+12,(i//4)*770+10),f.stem,font=font(16),fill='white')
 sheet.save(OUT/'overlays/overlay_contact.jpg',quality=94)
stages=[('stage_1_normal.png','01  /  MECHANICAL ASSEMBLY','Chassis, drivetrain and exact PiMount CAD'),('stage_2_exploded.png','02  /  EXPLODED ASSEMBLY','Parts lifted along +Z; dashed assembly guides'),('stage_3_complete.png','03  /  COMPLETED PiRACER','Pi 4, Servo Driver HAT, CSI and power / PWM wiring')]
if all((OUT/'renders'/n).exists() for n,_,_ in stages):
 w,h=1440,1200;strip=Image.new('RGB',(w*3,h+205),'#eff1ef');dr=ImageDraw.Draw(strip)
 for i,(name,title,sub) in enumerate(stages):
  im=Image.open(OUT/'renders'/name).convert('RGB');strip.paste(im,(i*w,0));dr.text((i*w+45,h+30),title,font=font(34),fill='#12313b');dr.text((i*w+45,h+85),sub,font=font(24),fill='#47606a')
 dr.text((45,h+152),'Same 50 mm camera in all panels. Metric geometry from photos + supplied CAD. Electronics / wiring are illustrative; rear LED position is estimated.',font=font(23),fill='#47606a');strip.save(OUT/'renders/stages_strip.png')
# Flatten clean orthographic render alpha onto a neutral publication background.
for name in ['front','side','top','iso']:
 path=OUT/'renders'/('view_'+name+'.png')
 if path.exists():
  im=Image.open(path).convert('RGBA');bg=Image.new('RGBA',im.size,'#e9edef');Image.alpha_composite(bg,im).convert('RGB').save(path)
if all((OUT/'renders'/('view_'+n+'.png')).exists() for n in ['front','side','top','iso']):
 sheet=Image.new('RGB',(2400,2120),'#e9edef');dr=ImageDraw.Draw(sheet)
 for i,n in enumerate(['front','side','top','iso']):
  im=Image.open(OUT/'renders'/('view_'+n+'.png'));x=i%2*1200;y=i//2*1060;sheet.paste(im,(x,y+50));dr.text((x+30,y+15),n.upper()+'  /  metric assembly',font=font(24),fill='#173b49')
 sheet.save(OUT/'renders/technical_views.png')
