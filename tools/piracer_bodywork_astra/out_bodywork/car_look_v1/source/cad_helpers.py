import json,math,itertools
from pathlib import Path
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
Q={"advance_tolerance_mm":0.02}
def join(geoms):
 vs=[];fs=[];off=0
 for g in geoms:
  v=np.array(g['vertices']);f=np.array(g['triangles']);vs.extend(v);fs.extend(f+off);off+=len(v)
 return np.array(vs),np.array(fs,dtype=int)

def bvh(v,f):return BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True,epsilon=0.)

def surface_samples(v,f,edge=2.):
 tri=v[f];done=[]
 for i in range(12):
  longest=np.maximum.reduce([np.linalg.norm(tri[:,a]-tri[:,b],axis=1) for a,b in [(0,1),(1,2),(2,0)]])
  ok=longest<=edge;done.append(tri[ok]);tri=tri[~ok]
  if not len(tri):break
  a,b,c=tri[:,0],tri[:,1],tri[:,2];ab=(a+b)/2;bc=(b+c)/2;ca=(c+a)/2
  tri=np.concatenate([np.stack([a,ab,ca],1),np.stack([ab,b,bc],1),np.stack([ca,bc,c],1),np.stack([ab,bc,ca],1)])
 if len(tri):done.append(tri)
 t=np.concatenate(done);points=np.unique(np.round(t.reshape(-1,3),6),axis=0)
 # Every point on a triangle is within max-edge/sqrt(3) of a sampled vertex.
 return points,edge/math.sqrt(3)

def nearest(tree,points):
 return min((tree.find_nearest(Vector(p))[3] for p in points),default=float('inf'))

def box_corners(lo,hi):return np.array(list(itertools.product(*zip(lo,hi))))

def boxgap(lo,hi,llo,hhi):return np.linalg.norm(np.maximum(0,np.maximum(lo-hhi,llo-hi)),axis=-1)

def segment_boxes(a,d,T,los,his):
 """Exact minimum centreline-segment to each closed AABB (piecewise quadratic)."""
 ds=np.where(abs(d)>1e-10,d,1e-10)
 br=np.concatenate([np.zeros((len(los),1)),np.full((len(los),1),T),(los-a)/ds,(his-a)/ds],axis=1)
 br=np.sort(np.clip(br,0,T),axis=1);tl=br[:,:-1];tr=br[:,1:];mid=(tl+tr)/2
 p=a+mid[:,:,None]*d;target=np.maximum(los[:,None,:],np.minimum(his[:,None,:],p));active=(p<los[:,None,:])|(p>his[:,None,:])
 denom=(active*d*d).sum(axis=2);num=(active*(a-target)*d).sum(axis=2)
 t=np.clip(-num/np.maximum(denom,1e-25),tl,tr);p=a+t[:,:,None]*d
 dist=np.linalg.norm(np.maximum(0,np.maximum(los[:,None,:]-p,p-his[:,None,:])),axis=2)
 ids=dist.argmin(axis=1);return dist[np.arange(len(los)),ids],t[np.arange(len(los)),ids]

def cast_shape(tree,a,d,radius,line):
 t=0.;max_t=650. # estimate: exceeds assembly diagonal
 for i in range(700):
  p=a+t*d;gap=min(tree.find_nearest(Vector(p+off))[3] for off in line)-radius
  if gap<=Q['advance_tolerance_mm']:return t,p,True
  t+=max(gap*.9,Q['advance_tolerance_mm']/2)
  if t>max_t:return max_t,a+max_t*d,False
 return t,a+t*d,False
