"""slide.py <outdir>...: foot sliding, height and jumps in the pose, from the frame log of a hosted run (30 fps)"""
import csv,sys,numpy as np
S="C:/Users/jorda/AppData/Local/Temp/claude/s/054598488579/scratchpad/unity/"
for d in sys.argv[1:]:
    R=list(csv.DictReader(open(S+d+"/frames.csv"))); g=lambda *k: np.array([[float(r[q]) for q in k] for r in R]); clip=np.array([r["clip"].strip("*") for r in R]); mix=np.array([r["clip"].endswith("*") for r in R])
    P,L,Rr,H=g("x","y","z"),g("lx","ly","lz"),g("rx","ry","rz"),g("hx","hy","hz"); print("==",d,len(R),"frames")
    hp=H-P; j=np.linalg.norm(np.diff(hp,axis=0),axis=1)*100; k=np.argsort(-j)[:4]; print("  biggest hip moves against the root, cm per frame:",[(round(float(R[i+1]["t"]),2),round(float(j[i]),1),clip[i]+">"+clip[i+1]) for i in k])
    for c in sorted(set(clip)):
        m=(clip==c)&~mix
        if m.sum()<8: continue
        o=[]
        for F in (L,Rr):
            low=F[:,1]-P[:,1]; v=np.linalg.norm(np.diff(F[:,[0,2]],axis=0),axis=1)*30; base=np.percentile(low[m],2); s=m[1:]&m[:-1]&(low[1:]<base+.035)&(low[:-1]<base+.035)
            o.append("floor %.3f planted %d slide median %.2f p90 %.2f m/s"%(base,s.sum(),np.median(v[s]) if s.any() else -1,np.percentile(v[s],90) if s.any() else -1))
        sp=np.linalg.norm(np.diff(P[:,[0,2]],axis=0),axis=1)*30; print("  %-10s %4d fr root %.2f m/s | L %s | R %s"%(c,m.sum(),np.median(sp[m[1:]]) if m[1:].any() else 0,*o))
