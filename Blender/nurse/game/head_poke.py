"""Does skin of neck, chest or skull come through clothes or hair, in the game's poses and with the head turned and nodded as well.   head_poke.py [poses] [--pkl=]
check_poke.py does the work; it does not know the part hair_cap (KeyError), so that entry is added here."""
import os, sys, pickle; MY = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); sys.path[:0] = [MY, MY + "/..", MY + "/../kit"]
import numpy as np, poses, check_poke as CP
CP.RANK["hair_cap"] = 8.5; CP.SKIP |= {("hair_cap", "hair"), ("hair", "hair_cap"), ("eye", "hair_cap")}
def more():
    """standing with neck and head turned to the side, down and up"""
    r = lambda ax, d: poses.rot(np.array(ax, float), d); b = dict(poses.HAND["stand"])
    for k, a, d in (("turn_l", (0, 0, 1), 60), ("turn_r", (0, 0, 1), -60), ("down", (1, 0, 0), 40), ("up", (1, 0, 0), -35)): poses.HAND[k] = dict(b, Neck=r(a, d * .45), Head=r(a, d * .55))
if __name__ == "__main__":
    more(); kw = dict(q[2:].split("=") for q in sys.argv[1:] if q[:2] == "--"); G = pickle.load(open(kw.get("pkl", MY + "/cache/game_head_all.pkl"), "rb")); mine = ("head", "eye", "teeth_u", "teeth_l", "gums_u", "gums_l", "tongue", "lashes")
    for k in [q for q in sys.argv[1:] if q[:2] != "--"] or ["idle", "walk", "run", "crouch", "swing", "carry", "reach", "stand:crouch:.5", "stand:swing:.5", "turn_l", "turn_r", "down", "up"]:
        r = [q for q in CP.pose(G, k, .15) if q[1][0].split(".")[0] in mine]; print("%-16s %5.1f cm2 " % (k, sum(q[0] for q in r)) + "  ".join("%s>%s %.1f (%.2f %.2f %.2f)" % (q[1][0], q[1][1], q[0], *q[2]) for q in r[:8]), flush=True)
