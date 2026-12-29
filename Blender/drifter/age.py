"""Second pass over the finished jeans and hoodie: adds the small, permanent creases of cloth that has been slept in."""
import jeans as J, hoodie as H, boots
from tailor import *

def reload(make, h, name, P):
    q = np.load(HERE + "/cache/%s.npz" % name); a = np.load(HERE + "/cache/%s_a.npz" % name); g = make(h, P); g.subdivide(a["co"]); d = Drape(g, True, q["co"]); d.rest = kit.f64(q["rest"]).copy(); assert len(d.T) == len(q["tris"]) and (d.T == q["tris"]).all(), name + ": mesh changed"; return g, d

if __name__ == "__main__":
    t0 = time.time(); P = pose(); man = Mannequin(boots=0); J.IN = J.IN0
    if "jeans" in sys.argv:
        g, d = reload(J.make, .0100, "jeans", P); wr = Wear(d, man, P, dict(h=.006, rc=.004, lo=[-.42, -.50, -.05], hi=[.42, .45, 1.25]), [boots.collider(s) + (P,) for s in (1, -1)]); sdf = wr.field(P); wr.hold = J.TOP(g); v = g.uv[:, 1]
        crumple(g, d, .0034, .066, 3, .35 + .65 * np.exp(-((v + .40) / .17) ** 2) + .5 * np.exp(-((v - .02) / .08) ** 2)); crumple(g, d, .0011, .030, 8); d.run(40, sdf, gravity=9.81, damping=4, thickness=.0035, friction=.5, self_dist=.0034, max_push=.003, **wr.pins()); d.report("jeans aged", sdf); d.save(HERE + "/cache/jeans2.npz")
    if "hoodie" in sys.argv:
        g, d = reload(H.make, .0105, "hoodie", P); j = np.load(HERE + "/cache/jeans2.npz"); wr = Wear(d, man, P, dict(h=.0065, rc=.007, lo=[-.66, -.42, .78], hi=[.66, .34, 1.72]), [(j["co"], j["tris"], man.cloth_weights(j["co"], P), P)]); sdf = wr.field(P)
        crumple(g, d, .0022, .080, 5); crumple(g, d, .0007, .034, 2); d.clear(sdf, .001, 10); d.run(40, sdf, gravity=9.81, damping=4, thickness=.0035, friction=.45, self_dist=.0034, max_push=.003); d.report("hoodie aged", sdf); d.save(HERE + "/cache/hoodie2.npz")
    print("aged %.1fs" % (time.time() - t0))
