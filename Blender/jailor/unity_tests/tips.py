"""tips.py <on dir> <off dir>: what the live cloth adds, cm, in the body's own frame at 30 fps"""
import sys,numpy as np
S="C:/Users/jorda/AppData/Local/Temp/claude/s/054598488579/scratchpad/unity/"
def load(d):
    L=open(S+d+"/tips.csv").read().split("\n"); n=L[0].split(",")[1:]; R=[l.split(",") for l in L[1:] if l]; return n,np.array([float(r[0]) for r in R]),np.array([[[float(v) for v in c.split()] for c in r[1:]] for r in R])*100
n,t,A=load(sys.argv[1]); _,t2,B=load(sys.argv[2]); k=min(len(A),len(B)); A,B,t=A[5:k],B[5:k],t[5:k]; print(len(n),"loose ends,",k,"frames")
lag=np.linalg.norm(A-B,axis=2); j=lambda X: np.linalg.norm(X[2:]-2*X[1:-1]+X[:-2],axis=2); ja,jb=j(A),j(B)
for g in ("Robe","Loin","Strand","HoodTip","Chain"):
    m=[i for i,x in enumerate(n) if x.startswith(g)]
    if not m: continue
    w=np.unravel_index(ja[:,m].argmax(),ja[:,m].shape); print("%-8s %2d | swing median %.1f p95 %.1f max %.1f | change of speed per frame: on median %.2f p99 %.1f max %.1f (%s at %.2f s), off p99 %.1f max %.1f | lowest y %.1f"%(g,len(m),np.median(lag[:,m]),np.percentile(lag[:,m],95),lag[:,m].max(),np.median(ja[:,m]),np.percentile(ja[:,m],99),ja[:,m].max(),n[m[w[1]]],t[w[0]+1],np.percentile(jb[:,m],99),jb[:,m].max(),A[:,m,1].min()))
