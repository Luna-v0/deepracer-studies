"""Create orientation-correct, 1600 px inspection/measurement copies; inputs untouched."""
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
import json
out=Path('out/photos');out.mkdir(parents=True,exist_ok=True)
sheet=Image.new('RGB',(1600,1600),'#20242b');d=ImageDraw.Draw(sheet);manifest=[]
for i,f in enumerate(sorted(Path('inputs/photos').glob('*.jpg'))):
 raw=Image.open(f);exif=raw.getexif();im=ImageOps.exif_transpose(raw)
 upright_size=im.size;im.thumbnail((1600,1600));im.save(out/f.name,quality=94)
 manifest.append({'photo':i+1,'file':f.name,'original_size':raw.size,'orientation':exif.get(274),'transposed_size':upright_size,'analysis_size':im.size,'scale':im.width/upright_size[0],'used_for_car':i>0})
 im.thumbnail((390,365));x=i%4*400;y=i//4*400;sheet.paste(im,(x,y+30));d.text((x+8,y+5),str(i+1)+' '+f.stem,fill='white')
Path('out/analysis').mkdir(exist_ok=True)
sheet.save('out/analysis/contact.jpg');Path('out/analysis/photo_manifest.json').write_text(json.dumps(manifest,indent=2))
# Extract supplied binary STL triangles for the independent measurement solver.
import struct,numpy as np,hashlib
cad=[]
for path in Path('inputs/pimount_cad').glob('*.stl'):
 data=path.read_bytes();n=struct.unpack_from('<I',data,80)[0]
 tri=np.frombuffer(data,dtype=np.dtype([('normal','<f4',(3,)),('v','<f4',(3,3)),('attr','<u2')]),offset=84,count=n)['v'].reshape(-1,3).copy()
 np.save(Path('out/analysis')/(path.stem+'.npy'),tri)
 cad.append({'file':str(path),'triangles':n,'bounds_min_mm':tri.min(0).tolist(),'bounds_max_mm':tri.max(0).tolist(),'sha256':hashlib.sha256(data).hexdigest()})
Path('out/analysis/cad_manifest.json').write_text(json.dumps(cad,indent=2))
for item in manifest:
 item['role']='excluded_grid' if item['photo']==1 else ('bundle_fit' if item['photo'] in [3,5,6,8,9,11,12] else 'visual_reference')
 item['sha256']=hashlib.sha256((Path('inputs/photos')/item['file']).read_bytes()).hexdigest()
Path('out/analysis/photo_manifest.json').write_text(json.dumps(manifest,indent=2))
