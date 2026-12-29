import numpy as np, time, sys
sys.path.insert(0,'kit'); import kit
from scipy.spatial import Delaunay
# sphere SDF check
import trimesh
s=trimesh.creation.icosphere(5,0.25); co=np.array(s.vertices); tr=np.array(s.faces)
t=time.time(); S=kit.SDF(co,tr,h=0.006); t1=time.time()-t
q=np.random.default_rng(0).normal(size=(2000,3)); q/=np.linalg.norm(q,axis=1,keepdims=True); r=np.random.default_rng(1).uniform(.23,.28,2000)
d,g=S(q*r[:,None],True); print('sdf build %.2fs  max |err| %.2f mm  gradient dot %.4f'%(t1,np.abs(d-(r-.25)).max()*1e3,(g*q).sum(1).min()))
# 1.1 m square, 9 mm hex mesh
h=0.0085; n=int(1.0/h); xs=[];
for j in range(int(1.0/(h*.866))):
    for i in range(n): xs.append(((i+.5*(j%2))*h-.5, j*h*.866-.5))
uv=np.array(xs); T=Delaunay(uv).simplices
a=uv[T[:,1]]-uv[T[:,0]]; b=uv[T[:,2]]-uv[T[:,0]]; det=a[:,0]*b[:,1]-a[:,1]*b[:,0]; k=det>0
T[~k]=T[~k][:,[0,2,1]]; a=uv[T[:,1]]-uv[T[:,0]]; b=uv[T[:,2]]-uv[T[:,0]]; det=a[:,0]*b[:,1]-a[:,1]*b[:,0]; T=T[det>1e-7]; a=uv[T[:,1]]-uv[T[:,0]]; b=uv[T[:,2]]-uv[T[:,0]]; det=a[:,0]*b[:,1]-a[:,1]*b[:,0]
Dm=np.stack([a,b],2); Di=np.linalg.inv(Dm)       # Di rows: per edge vector, columns u,v
area=det/2; x=np.c_[uv,np.full(len(uv),.27)].astype(float); x[:,2]+=np.random.default_rng(2).normal(0,1e-4,len(x)); v=np.zeros_like(x)
m=np.bincount(T.ravel(),np.repeat(area,3),len(x))/3*0.4; w=1/m
B=kit.bend_quads(T); el=np.linalg.norm(uv[B[:,0]]-uv[B[:,1]],axis=1); kb=np.full(len(B),6.9*1.0e-4)
K=np.c_[area,np.full(len(T),4000.),np.full(len(T),4000.),np.full(len(T),300.),np.ones(len(T))]
z=np.zeros(0)
t=time.time(); st=kit.cloth_run(x,v,w,kit.i32(T),kit.f64(Di.reshape(-1,4)),kit.f64(K),np.ones(len(T)),B,np.zeros(len(B)),kb,kit.i32(np.zeros((0,2))),z,z,sdf=S,frames=60,substeps=25,self_dist=0.006,damping=1.5,friction=.4,threads=5)
el=time.time()-t; e=x[T]; ll=np.linalg.norm(e[:,1]-e[:,0],axis=1)/np.linalg.norm(a,axis=1)
print('verts',len(x),'tris',len(T),'%.1fs for 60 frames'%el,'mean speed',st[0].round(4),'colours',st[3:5],'self pairs',st[2],'edge stretch 1%%/50%%/99%%',np.percentile(ll,[1,50,99]).round(3))
np.savez('cache/t_drape.npz',co=x,tris=T); np.savez('cache/t_sphere.npz',co=co,tris=tr)
