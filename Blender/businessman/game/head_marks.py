"""Landmarks of the finished head for head.py: line between the lips, edges of lips and lids, brows, how far inside the hairline every point lies, how dense hair and beard grow there. Writes cache/head_marks.npz (once)
All of them on the head before its face is drawn out and reshaped (mark in head_hi.npz, unit scale); head_mouth.own() takes them to his real head"""
import os, sys, time
os.environ["OMP_NUM_THREADS"] = "2"; MY = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [MY + "/..", MY + "/../kit"]
import numpy as np, head_skin as HS, face as FC
t = time.time(); H = HS.Head(); HS.H = H; w = lambda q: q * FC.joints.SCALE + (0, 0, FC.joints.LIFT); q = H.slit[np.argsort(H.slit[:, 0])]; print("%.1fs" % (time.time() - t)); np.set_printoptions(precision=4, suppress=True)
print("slit", w(q)[::40], w(q)[-1]); print("lips", w(H.lips)[::60])
for k in H.lid: q = (H.lid[k] - FC.EYE * ((1 if k[-1] == "l" else -1), 1, 1)) * 1e3; print(k, q[::33].round(2).tolist(), q[-1].round(2))
np.savez(MY + "/cache/head_marks.npz", slit=H.slit, lips=H.lips, ao=H.ao, hair=H.hair(H.co), dense=H.dense(H.co), beard=HS.beard(H.co), fold=H.fold, brow_l=H.brow["l"], brow_r=H.brow["r"], **{"lid_" + k: v for k, v in H.lid.items()})
