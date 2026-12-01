import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
orient={'CAGE':[[1,0,0],[0,-1,0],[0,0,-1]],'NOSE':[[0,-1,0],[0,0,1],[-1,0,0]],'BUMPER_LOWER':[[-1,0,0],[0,0,1],[0,1,0]],'BUMPER_UPPER':[[-1,0,0],[0,0,1],[0,1,0]],'KEEPER_L':np.eye(3),'KEEPER_R':np.eye(3)}
manifest={}
for variant in ['astra','fable','roll4']:
 g=geometry('fable',variant);rot,origin=frame(variant)
 for name,part in g.items():
  v=(np.array(part['vertices'])-origin)@rot;v=v@np.array(orient[name]).T;lo=v.min(0);hi=v.max(0);v-=np.array([(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,lo[2]]);tri=v[np.array(part['triangles'])];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normal=cross/np.maximum(np.linalg.norm(cross,axis=1)[:,None],1e-20);rec=np.zeros(len(tri),dtype=[('n','<f4',3),('v','<f4',(3,3)),('attr','<u2')]);rec['n']=normal;rec['v']=tri
  dest=R/'recovered_fable'/variant/'stl'/(name+'.stl');dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(b'Recovered from saved Blender, review only'.ljust(80,b'\0')+struct.pack('<I',len(tri))+rec.tobytes());raw=(fdir(variant)/'stl'/(name+'.stl')).read_bytes();manifest[variant+'/'+name]={'delivered_bytes':len(raw),'delivered_triangles':struct.unpack_from('<I',raw,80)[0],'recovered_triangles':len(tri),'recovered_topology':topology(readstl(dest))};print('RECOVER',variant,name,len(tri),flush=True)
save(R/'recovered_fable'/'manifest.json',manifest)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
