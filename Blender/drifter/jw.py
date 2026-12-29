"""prints how the jacket's front panel follows the thigh, by height and distance from the opening"""
import pickle,numpy as np,sys
G=pickle.load(open("cache/game.pkl","rb")); N=[n.replace("mixamorig:","") for n in G["names"]]
for sd,S in (("l","Left"),("r","Right")):
    p=next(p for p in G["parts"] if p["name"]=="jacket" and p["group"]=="Body"); c=np.array([str(q)=="jacket/front_"+sd for q in p["isl"]]); t=p["t"][c]; uv=p["uv"][c].reshape(-1,2); v=t.ravel(); W=p["W"][v]; u=W[:,N.index(S+"UpLeg")]; h=W[:,N.index("Hips")]; x,y=np.abs(uv[:,0]),uv[:,1]
    print(S,"thigh share | columns: distance from the opening 0-3, 3-7, 7-12, 12-18, 18-25 cm; rows: height above the hem")
    for lo in (0,.03,.06,.09,.12,.16,.20,.25,.30,.35):
        hi={0:.03,.03:.06,.06:.09,.09:.12,.12:.16,.16:.20,.20:.25,.25:.30,.30:.35,.35:.45}[lo]; r=(y>=lo)&(y<hi); print("  %4.0f-%2.0f cm  "%(lo*100,hi*100)+"  ".join("%.2f"%u[r&(x>=a)&(x<b)].mean() if (r&(x>=a)&(x<b)).any() else " -- " for a,b in ((0,.03),(.03,.07),(.07,.12),(.12,.18),(.18,.25))),"  hips "+"  ".join("%.2f"%h[r&(x>=a)&(x<b)].mean() if (r&(x>=a)&(x<b)).any() else " -- " for a,b in ((0,.03),(.03,.07),(.07,.12),(.12,.18),(.18,.25))))
