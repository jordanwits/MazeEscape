"""check_poke.py for the hard parts: it does not know the name hair_cap yet.   python hard_poke.py poses ... --pkl="""
import sys, pickle, check_poke as C
C.RANK["hair_cap"] = 8; C.SKIP |= {("head", "hair_cap"), ("hair_cap", "hair"), ("eye", "hair_cap"), ("head", "hair")}
kw = dict(q[2:].split("=") for q in sys.argv[1:] if q[:2] == "--"); G = pickle.load(open(kw["pkl"], "rb")); mine = {"shoe", "sole", "lace", "sock", "steth", "badge", "pen", "hair", "hair_cap"}
for k in [a for a in sys.argv[1:] if a[:2] != "--"]:
    r = [q for q in C.pose(G, k, .3) if set(q[1]) & mine]; print("%-7s %5.1f cm2 " % (k, sum(q[0] for q in r)) + "  ".join("%s>%s %.1f (%.2f %.2f %.2f)" % (q[1][0], q[1][1], q[0], *q[2]) for q in r[:9]), flush=True)
