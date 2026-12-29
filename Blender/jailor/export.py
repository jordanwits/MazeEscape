"""Clips -> the game. python export.py  writes cache/export.npz: every clip as turns from the bind pose and joint positions of all bones, 30 fps.
Loops get their first frame again at the end, so Unity can close them exactly. Robe and loincloth follow the cloth simulation (run robesim.py first); strands and chains stay at rest on their parents (JailorClothMotion.cs moves them in the game)."""
import numpy as np, json
import rigbones as R, motion, robesim
CLIPS = dict(Idle="idle", Patrol="patrol", Chase="chase", Jump="jump", Grab="grab", CarryIdle="carry_idle", CarryRun="carry_run", CarryJump="carry_jump", PutDown="put_down", FlashHit="flash_hit", Stagger="stagger", Search="search")
def clean(M):
    """turns must be real rotations"""
    u, _, v = np.linalg.svd(M); return u @ v
if __name__ == "__main__":
    out = {}; info = {}
    for n, f in CLIPS.items():
        try: m = motion.load(f)
        except FileNotFoundError: print("  missing", f); continue
        M, H = R.world(m, robesim.Baked()); a = []
        for s in ("Left", "Right"):
            ax = R.unit(R.BH[R.IX[s + "ForeArm"]] - R.BH[R.IX[s + "Arm"]]); p, b = R.NX[R.P_ + s + "Shoulder"], R.NX[R.P_ + s + "Arm"]; t = np.degrees(R.twist_part(np.einsum("fji,fjk->fik", M[:, p], M[:, b]), ax)); ax = R.unit(R.BH[R.IX[s + "Hand"]] - R.BH[R.IX[s + "ForeArm"]]); p, b = R.NX[R.P_ + s + "ForeArm"], R.NX[R.P_ + s + "Hand"]; u = np.degrees(R.twist_part(np.einsum("fji,fjk->fik", M[:, p], M[:, b]), ax)); a.append("%s arm %d..%d hand %d..%d jump %d/%d" % (s[0], t.min(), t.max(), u.min(), u.max(), np.abs(np.diff(t)).max(), np.abs(np.diff(u)).max()))
        if m.loop: M = np.concatenate([M, M[:1]]); H = np.concatenate([H, H[:1]])
        P = np.maximum(R.PARENT, 0); E = H[:, P] + np.einsum("fbij,bj->fbi", M[:, P], R.HEADS - R.HEADS[P]); e = np.abs(H - E)[:, 1:52].max(); out[n + "_M"] = clean(M); out[n + "_H"] = H; info[n] = dict(loop=m.loop, frames=len(M), speed=m.speed, notes=m.notes); print("  %-10s %3d frames loop %-5s bone length error %.4f mm   twist: %s" % (n, len(M), m.loop, e * 1000, "; ".join(a)))
    np.savez(R.C_ + "export.npz", names=np.array(R.NAMES), parent=R.PARENT, heads=R.HEADS, **out); json.dump(info, open(R.C_ + "export.json", "w"), indent=1)
