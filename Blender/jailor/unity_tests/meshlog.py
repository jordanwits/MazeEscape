"""meshlog.py <dir>...: how suddenly the cloth surface itself changes speed, cm per frame at 30 fps"""
import sys,numpy as np
S="C:/Users/jorda/AppData/Local/Temp/claude/s/054598488579/scratchpad/unity/"
for d in sys.argv[1:]:
    A=np.genfromtxt(S+d+"/mesh.csv",delimiter=",",skip_header=4,usecols=range(5)); k=[]; o=np.argsort(-A[:,2])
    for i in o:
        if all(abs(A[i,0]-A[j,0])>.3 for j in k): k.append(i)
        if len(k)==7: break
    print("%-7s p99 over all frames: median %.1f, p95 %.1f | most sudden moments: %s"%(d,np.median(A[:,2]),np.percentile(A[:,2],95),"  ".join("%.2fs %.0f(max %.0f)"%(A[i,0],A[i,2],A[i,4]) for i in k)))
