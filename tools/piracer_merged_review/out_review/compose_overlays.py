from pathlib import Path
import json, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parents[1];O=ROOT/'out_review';obs=json.load(open(ROOT/'out/analysis/observations.json'));r=json.load(open(O/'analysis/fixed_pose_residuals.json'))
font=ImageFont.truetype('/usr/share/fonts/TTF/DejaVuSans.ttf',18)
files=[]
for k,o in obs.items():
    model=Image.open(O/'overlays'/f'model_{int(k):02}.png').convert('RGBA');base=Image.open(ROOT/'out/photos'/o['file']).convert('RGBA');a=np.array(model)[:,:,3];model.putalpha(Image.fromarray((a*.5).astype('uint8')))
    im=np.array(Image.alpha_composite(base,model).convert('RGB'));contours,_=cv2.findContours((a>80).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(im,contours,-1,(0,230,235),2)
    im=Image.fromarray(im);d=ImageDraw.Draw(im);d.rectangle((0,0,im.width,62),fill='#152631');d.text((12,7),f'Photo {k} | merged saved mesh | original solved camera | 50% opacity',font=font,fill='white');d.text((12,33),f'Original / merged feature RMS: {r["comparison"][k]["original"]:.3f} / {r["comparison"][k]["merged"]:.3f} mm',font=font,fill='white')
    f=O/'overlays'/f'overlay_{int(k):02}.jpg';im.save(f,quality=94);files.append(f)
sheet=Image.new('RGB',(1600,1500),'#152631')
for i,f in enumerate(files):
    im=Image.open(f);im.thumbnail((390,720));sheet.paste(im,((i%4)*400+(400-im.width)//2,(i//4)*750))
sheet.save(O/'overlays/overlay_contact.jpg',quality=94)
