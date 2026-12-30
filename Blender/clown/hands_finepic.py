"""what the bake will add: patches of the hand cut 6 times finer. python hands_finepic.py side"""
import sys, time, numpy as np, hands_view as V, hands as HH
from hands import *
side=int(sys.argv[1]); H=HH.sculpt(side)
nq=kit.vertex_normals(H.q,H.t); N=6
g=[(i,j) for i in range(N+1) for j in range(N+1-i)]; ix={p:k for k,p in enumerate(g)}; B=np.array([(1-(i+j)/N,i/N,j/N) for i,j in g]); T_=np.array([(ix[i,j],ix[i+1,j],ix[i,j+1]) for i,j in g if i+j<N]+[(ix[i+1,j],ix[i+1,j+1],ix[i,j+1]) for i,j in g if i+j<N-1])
def patch(c,r):
    t=H.t[np.linalg.norm(H.q0[H.t].mean(1)-c,axis=1)<r]; v=np.repeat(t,len(B),0); b=np.tile(B,(len(t),1)); T=time.time()
    n=unit(np.einsum("nk,nkc->nc",b,H.n0[v])); R=HH.Relief(H,np.einsum("nk,nkc->nc",b,H.q0[v]),n,np.einsum("nk,nkc->nc",b,H.own[v]),.3); h=R.run()*np.einsum("nk,nk->n",b,H.fade[v])-np.einsum("nk,nk->n",b,H.h[v]); print(len(t),"tris",len(v),"places %.1f s"%(time.time()-T),"extra height",h.min().round(2),h.max().round(2))
    m=unit(np.einsum("nk,nkc->nc",b,nq[v])); p=np.einsum("nk,nkc->nc",b,H.q[v]); pt=sum(b[:,[c_]]*(p-((p-H.q[v[:,c_]])*nq[v[:,c_]]).sum(1,keepdims=True)*nq[v[:,c_]]) for c_ in range(3)); y=.4*p+.6*pt+m*h[:,None]; key=np.round(y*200).astype(np.int64); _,f,inv=np.unique(key,axis=0,return_index=True,return_inverse=True); tt=(np.arange(len(t))[:,None,None]*len(B)+T_[None]).reshape(-1,3); return y[f]*MM, inv.ravel()[tt].astype(np.int32)
c=(.5,.43,.37); it=[]
for q,r,v,at,h in ((JO["Index"][1],40,"b",JO["Index"][1],.075),(HH.JO["Ring"][0]+(0,0,-5),44,"b",JO["Ring"][0],.085),(np.array((0,25,120.)),52,"p",(0,30,115.),.095),(H.nail["Thumb"][0],36,(-60,15),H.nail["Thumb"][0],.06)):
    y,t=patch(q,r); it.append(([(y,t,c,.5)],v,np.array(at)*MM,h))
V.sheet("hands_fine",it,res=(760,760),cols=2)
