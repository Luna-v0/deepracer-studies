from PIL import Image,ImageOps,ImageDraw,ImageFont
from pathlib import Path
root=Path(__file__).resolve().parents[1];p=ImageOps.exif_transpose(Image.open(root/'inputs/photos/20261018_170716.jpg'));scale=p.width/1200
for name,box in [('rear',(0,760,1180,1340)),('tape',(60,1140,1130,1330))]:
 im=p.crop(tuple(round(v*scale) for v in box));im.thumbnail((2200,1200));d=ImageDraw.Draw(im);f=ImageFont.truetype('/usr/share/fonts/TTF/DejaVuSans.ttf',16);sx=im.width/(box[2]-box[0]);sy=im.height/(box[3]-box[1])
 for x in range((box[0]//50+1)*50,box[2],50):
  xx=(x-box[0])*sx;d.line((xx,0,xx,im.height),fill=(60,130,130),width=1);d.text((xx+2,3),str(x),fill='cyan',font=f)
 for y in range((box[1]//50+1)*50,box[3],50):
  yy=(y-box[1])*sy;d.line((0,yy,im.width,yy),fill=(60,130,130),width=1);d.text((2,yy+2),str(y),fill='cyan',font=f)
 im.save(root/'out_review/analysis'/f'photo13_{name}_grid.jpg',quality=96)
