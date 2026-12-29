import numpy as np, json, sys
def load(k):
    d=np.load("raw/%s.npz"%k); n=[x.split(":")[-1].split("|")[-1] for x in d["names"]]; return d,n,{q:i for i,q in enumerate(n)}
def contacts(d,ix,ground=None,H=None,R=None):
    """world positions of heel/ball/toe sole points, rigid to Foot and ToeBase. returns dict side->[F,3pts,3]"""
    rh=d["rest_head"]; rm=d["rest_mat"][:,:3,:3]; rr=rm/np.linalg.norm(rm,axis=1,keepdims=True); H=d["head"] if H is None else H; R=d["rot"] if R is None else R
    if ground is None: ground=0. if rh[ix["LeftFoot"]][2]>0 else -.8505
    out={}
    for s in("Left","Right"):
        a,b=ix[s+"Foot"],ix[s+"ToeBase"]; te=ix.get(s+"Toe_End"); A,B=rh[a],rh[b]; T=rh[te] if te is not None else B+(B-A)*[.35,.35,0]; f=(B-A)*[1,1,0]; fl=np.linalg.norm(f); f/=fl
        heel=np.r_[(A-f*.30*fl)[:2],ground]; ball=np.r_[B[:2],ground]; toe=np.r_[T[:2],ground]
        lh=rr[a].T@(heel-A); lb=rr[b].T@(ball-B); lt=rr[b].T@(toe-B)
        out[s]=np.stack([H[:,a]+R[:,a]@lh,H[:,b]+R[:,b]@lb,H[:,b]+R[:,b]@lt],1)
    return out
if __name__=="__main__":
    for k in sys.argv[1:]:
        d,n,ix=load(k); c=contacts(d,ix); loop=np.linalg.norm(d["head"][-1]-d["head"][0],axis=1).max()<.02
        for s in c:
            p=c[s]; F=len(p); 
            if loop: q=p[:-1]; v=(np.roll(q,-1,0)-np.roll(q,1,0))*15; v=np.r_[v,v[:1]]
            else: v=np.gradient(p,1/30.,axis=0)
            print("==",k,s,"  frame | heel z, ball z, toe z | heel vy, ball vy, toe vy (+ = backward) | heel y ball y")
            for f in range(F): print("%3d t=%.3f | %6.3f %6.3f %6.3f | %6.2f %6.2f %6.2f | vz %5.2f %5.2f | y %6.3f %6.3f x %6.3f"%(f,f/(F-1),*p[f,:,2],*v[f,:,1],v[f,0,2],v[f,1,2],p[f,0,1],p[f,1,1],p[f,1,0]))
