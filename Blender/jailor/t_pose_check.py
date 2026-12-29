import numpy as np, body, kit
co,t=body.load(2); W=body.weights_for(co)
for n,f in (("bind",body.bind),("stand",body.stand),("tpose",body.t_pose)):
    P=f(); x=P.skin(co,W); np.savez("cache/p_%s.npz"%n,co=x,tris=t); print(n,"lo",x.min(0).round(3),"hi",x.max(0).round(3), {k:P.heads["mixamorig:"+k].round(2).tolist() for k in ("LeftUpLeg","LeftArm","LeftHand","Head")})
