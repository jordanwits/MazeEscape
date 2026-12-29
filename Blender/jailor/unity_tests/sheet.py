"""sheet.py <outdir> <cols> <rows> [from s] [to s]: evenly spaced frames of a run on one picture"""
import cv2,numpy as np,glob,os,sys
S="C:/Users/jorda/AppData/Local/Temp/claude/s/054598488579/scratchpad/unity/"; d,c,r=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); a=float(sys.argv[4]) if len(sys.argv)>4 else 0; b=float(sys.argv[5]) if len(sys.argv)>5 else 1e9
F=[f for f in sorted(glob.glob(S+d+"/*.jpg")) if a<=int(os.path.basename(f)[:4])/30<=b]; F=[F[i] for i in np.linspace(0,len(F)-1,c*r).round().astype(int)]; I=[]
for f in F: i=cv2.resize(cv2.imread(f),(427,240),interpolation=cv2.INTER_AREA); cv2.putText(i,"%.2f"%(int(os.path.basename(f)[:4])/30),(5,15),0,.45,(230,230,230),1); I.append(i)
cv2.imwrite(S+d+"/s.png",np.concatenate([np.concatenate(I[k*c:k*c+c],1) for k in range(r)],0))
