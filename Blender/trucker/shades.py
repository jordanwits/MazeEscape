"""The aviators: teardrop lenses in a round gold wire, top bar and nose bridge, pads, hinges, temples with dark tips over the ears. Writes cache/final/shades_frame.npz, shades_lens.npz and ../textures/trucker/Shades_*.png.
Nothing about the seat is typed in: the lenses go as close as brow, cheeks, nose and lashes allow, the pads find the sides of the nose, the temples are pushed out of the skin and hooked over the ears.   python shades.py [texture size, 1024]"""
from gear import *
from scipy.interpolate import CubicSpline
MM = .001; A = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
WIRE, R, YAW, TILT, ROLL = .86 * MM, .105, np.radians(5), np.radians(8), np.radians(.8)          # wire radius, bend of the lenses, how far they wrap round the face, lean, a little crooked
DROP = np.array([(-30, 12), (-28.3, 18.5), (-22.5, 23.2), (-12, 25.6), (0, 26.1), (12, 25), (22, 20.8), (28, 13), (30.2, 3), (28.6, -8), (23, -18), (14, -24.6), (4, -26.3), (-6, -24.4), (-15, -18.6), (-22, -10), (-27.4, 1)]) * 1.03 * MM          # teardrop, + is towards the temple
def outline(n):
    p = np.r_[DROP, DROP[:1]]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; f = CubicSpline(l, p, bc_type="periodic"); q = f(np.linspace(0, l[-1], 1201)); m = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t = np.linspace(0, m[-1], n + 1); return np.stack([np.interp(t, m, q[:, k]) for k in (0, 1)], 1)          # closed: last = first
def upto(v, w): q = outline(720)[:-1]; return q[np.argmin(((q - (v * MM, w * MM)) ** 2).sum(1))]

class Seat:
    """places a point of a lens (towards the temple, up, back) on his face"""
    def __init__(s, y, z, gap): s.y, s.z, s.gap = y, z, gap
    def at(s, uv, side, back=0.):
        u, w = np.asarray(uv, float)[..., 0], np.asarray(uv, float)[..., 1]; d = (u * u + w * w) / (2 * R) + back; x = s.gap / 2 + 31 * MM + u * np.cos(YAW) - d * np.sin(YAW); y = u * np.sin(YAW) + d * np.cos(YAW); return s.free(np.stack([side * x, y, w], -1))
    def free(s, p): x, y, w = p[..., 0], p[..., 1], p[..., 2]; y, w = y * np.cos(TILT) - w * np.sin(TILT), w * np.cos(TILT) + y * np.sin(TILT); return np.stack([x * np.cos(ROLL) - w * np.sin(ROLL), y + s.y, x * np.sin(ROLL) + w * np.cos(ROLL) + s.z], -1)
    def bars(s, n=15):
        """top bar and nose bridge, from lens to lens; both leave the rim along its own direction"""
        o = []
        for (a, b), up, out in ((((-9, 27), (-17, 26)), .25, 1.4), (((-27, 2), (-30, 11)), 4.6, 2.6)):
            a, b = upto(*a), upto(*b); p, q = s.at(a if up < 2 else b, 1), s.at(b, 1); m = (p + s.at(a if up < 2 else b, -1)) / 2 + s.free(np.array([0, -out * MM, up * MM])) - s.free(np.zeros(3)); f = [s.at(a if up < 2 else b, -1), s.at(b, -1), m, q, p]; f = np.array(f if up < 2 else [f[0], m, f[4]]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(f, axis=0), axis=1))]; o.append(CubicSpline(l, f)(np.linspace(0, l[-1], n)) if up < 2 else self_arch(f, n))
        return o
def self_arch(f, n): t = np.linspace(-1, 1, n)[:, None]; k = 1 - np.abs(t) ** 2.4; return (f[0] * (1 - t) + f[2] * (1 + t)) / 2 + (f[1] - (f[0] + f[2]) / 2) * k

def seat(H):
    zs = np.arange(EYE[2] + .008, EYE[2] + .042, .0005); r = []          # the brow is where the forehead comes furthest forward above the eye
    for x in np.r_[np.linspace(.018, .044, 9), -np.linspace(.018, .044, 9)]: r.append(zs[np.nanargmin(-.4 + H.ray(np.c_[np.full(len(zs), x), np.full(len(zs), -.4), zs], (0, 1, 0)))])
    brow = float(np.median(r)); top = np.clip(brow + .5 * MM, EYE[2] + .019, EYE[2] + .025); z = top - 26.9 * MM * np.cos(TILT); rim = outline(120)[:-1]; inner = np.concatenate([rim * k for k in (.2, .4, .6, .8, .93)]); eyes = np.array([EYE, EYE * (-1, 1, 1)])
    def gap_free(y, g):
        s = Seat(y, z, g); a = np.concatenate([s.at(rim, k) for k in (1, -1)]); b = np.concatenate([s.at(inner, k, .9 * MM) for k in (1, -1)]); c = np.concatenate(s.bars()); return min((H.off(a)[0] - WIRE).min() - 1.0 * MM, H.off(b)[0].min() - 2.2 * MM, (H.off(c)[0] - WIRE).min() - .8 * MM, min(np.linalg.norm(b - e, axis=1).min() for e in eyes) - (14.6 + 8.5) * MM)
    best = None
    for g in np.arange(16.5, 23.1, 1.):
        lo, hi = -.185, -.140
        for _ in range(11): m = (lo + hi) / 2; lo, hi = (m, hi) if gap_free(m, g * MM) > 0 else (lo, m)
        cost = -lo + .25 * g * MM; best = (cost, lo, g * MM) if best is None or cost < best[0] else best
    print("  brow %.1f mm above the eye, lens top %.1f above and bottom %.1f below it; lenses %.1f mm in front of the eyeball, %.1f mm apart" % ((brow - EYE[2]) * 1e3, (top - EYE[2]) * 1e3, (EYE[2] - z + 27.1 * MM) * 1e3, (EYE[1] - 14.6 * MM - best[1]) * 1e3, best[2] * 1e3)); return Seat(best[1], z, best[2])

def bez(*p, n=8):
    p = np.array(p, float); t = np.linspace(0, 1, n)[:, None]; k = len(p) - 1; from_ = [1, 2, 1] if k == 2 else [1, 3, 3, 1]; return sum(c * (1 - t) ** (k - i) * t ** i * p[i] for i, c in enumerate(from_))
def pad(H, S, side):
    """oval pad lying on the side of the nose, and the thin arm that carries it"""
    c = S.at(np.array([-21., -4.]) * MM, side); y, z = c[1] + 2.6 * MM, c[2]
    for _ in range(12):
        x = .024 - H.ray((side * .024, y, z), (-side, 0, 0))[0]
        if x > .0055: break
        y += .5 * MM
    h = np.array([side * x, y, z]); g = np.array([(a, b) for a in (-3., 0, 3.) for b in (-4., 0, 4.)]) * MM; n = unit(H.off(h + np.c_[0 * g[:, 0], g])[1].mean(0)); up = unit(np.array([0, 0, 1.]) - n * n[2]); fw = np.cross(up, n); a = np.linspace(0, 2 * np.pi, 11); lift = 1.1 * MM
    for _ in range(3):          # touching: the nearest point of the pad's underside is 0.05 mm above the skin
        q = h + n * lift + (np.cos(a)[:, None] * fw * 3. + np.sin(a)[:, None] * up * 5.6) * MM - n * .5 * MM; lift += .05 * MM - np.sort(H.off(np.r_[q, [h + n * (lift - 1.1 * MM)]])[0])[:2].mean()
    c = h + n * lift; G = np.array([c + ((np.cos(a)[:, None] * fw * 3.7 + np.sin(a)[:, None] * up * 6.6) * r + n * d) * MM for r, d in ((.01, -1.1), (.62, -1.1), (.93, -.62), (1, 0), (.93, .55), (.55, .85), (.01, .9))]); e = S.at(upto(-26, -2), side); return G, c, bez(e, e + np.array([0, 4.6, -.5]) * MM, c + n * 5.0 * MM, c + n * .7 * MM, n=8)
def temple(H, S, side):
    """end piece, hinge and temple: straight back from the rim, clear of the skin, hooked behind the ear. Returns the end piece, the hinge, the wire and how much of it is bare"""
    e = S.at(upto(30, 11), side); g = e + np.array([side * 5.4, 6.4, 0]) * MM; piece = bez(e - (side * .4 * MM, 0, 0), e + np.array([side * 6.0, -.6, 0]) * MM, g, n=6); s = H.co * (side, 1, 1); ear = s[(s[:, 0] > .0900) & (s[:, 1] > -.065) & (s[:, 1] < .0) & (s[:, 2] > EYE[2] - .02) & (s[:, 2] < EYE[2] + .03)]; k = ear[np.argmax(ear[:, 2])]; et = float(k[2])
    yb = float(ear[ear[:, 2] > et - .012][:, 1].max()); q = [g, (side * .0850, k[1] - .004, et + 2.2 * MM), (side * .0850, yb + .003, et - 1.5 * MM), (side * .0820, yb + .0095, et - .015), (side * .0800, yb + .0135, et - .033)]; q = np.array(q, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    q = np.concatenate([np.linspace(q[0], q[1], 22)[:-1], CubicSpline(l[1:] - l[1], q[1:], bc_type=((1, unit(q[1] - q[0])), "natural"))(np.linspace(0, l[-1] - l[1], 16))]); L = np.linspace(0, 1, len(q)); bare = 1 - (l[-1] - l[1] + .013) / l[-1]; r = np.where(np.arange(len(q)) > 18, 1.75, .85) * MM
    for i in range(60):          # out of the skin sideways and upwards, then smooth again
        d, n = H.off(q); w = np.maximum(r + .5 * MM - d, 0)[:, None]; q[1:] = q[1:] + (w * n * (1, .3, 1))[1:]
        if i < 52: q[1:-1] += .35 * (((q[:-2] + q[2:]) / 2 - q[1:-1]) * (1, .5, .6))
    d = H.off(q)[0] - r; print("  temple %+d: skin %.1f to %.1f mm away, behind the hinge %.1f mm wide" % (side, d.min() * 1e3, d.max() * 1e3, abs(q[0, 0]) * 1e3)); return piece, g, q, 19

# ---------- the texture: lenses above, straight strips for the wires below
D = A / 1024; LENS = {1: Isle(A, (8 * D, 8 * D), (-32.5, -28.5, 32.5, 28.5), 7.8 * D), -1: Isle(A, (516 * D, 8 * D), (-32.5, -28.5, 32.5, 28.5), 7.8 * D)}; BACK = Isle(A, (8 * D, 468 * D), (-32.5, -28.5, 32.5, 28.5), 1.8 * D)
ROW = dict(rim=(0, 190), rim2=(1, 190), bars=(2, 60), piece=(3, 60), temple=(4, 150), temple2=(5, 150), pad=(6, 40), tip=(7, 90), hinge=(8, 20)); STRIP = {k: Isle(A, (140 * D, (468 + 58 * i) * D), (0, 0, w, 10), 4.6 * D) for k, (i, w) in ROW.items()}
def strip(I, G, u0=0., v=(1., 9.)):
    """texture coordinates of a tube: along it in millimetres, round it over the strip's height"""
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G.mean(1), axis=0), axis=1))] * 1e3; return I.uv(np.stack(np.broadcast_arrays(u0 + l[:, None], np.linspace(*v, G.shape[1])[None]), -1))
def build(H, S):
    F, L = Part(), Part(); g = 0; N = 44; o = outline(N)
    for side in (1, -1):
        g += 1; p = S.at(o, side, .3 * MM); t = unit(np.roll(p[:-1], -1, 0) - np.roll(p[:-1], 1, 0)); t = np.r_[t, t[:1]]; m = S.at(np.zeros(2), side, -R) ; b = unit(p - m); a = unit(np.cross(t, b)); w = np.arange(8) * 2 * np.pi / 7; G = p[:, None] + WIRE * (np.cos(w)[None, :, None] * a[:, None] + np.sin(w)[None, :, None] * b[:, None]); F.grid(G, strip(STRIP["rim" if side > 0 else "rim2"], G), g, lambda q, p=p: q - p[np.argmin(((q[:, None] - p[None]) ** 2).sum(2), 1)])
        ks = np.array([.001, .28, .55, .80, .985]); X = lambda back: np.array([S.at(o * k, side, back) for k in ks]); U = np.array([o * k for k in ks]) * 1e3; fw = lambda s: (lambda q: np.tile((0., s, 0.), (len(q), 1)))
        L.grid(X(0), LENS[side].uv(U * (side, 1)), g, fw(-1)); L.grid(X(1.3 * MM)[[0, 2, 4]], BACK.uv(U[[0, 2, 4]]), 10 + g, fw(1))
        P, c, arm = pad(H, S, side); u = np.linspace(2, 36, P.shape[1]); F.grid(P, STRIP["pad"].uv(np.stack(np.broadcast_arrays(u[None], np.linspace(1, 9, len(P))[:, None]), -1)), g + 20, c); G = tube(arm, .55 * MM, 5); F.grid(G, strip(STRIP["piece"], G, 32), g + 30, lambda q, p=arm: q - p[np.argmin(((q[:, None] - p[None]) ** 2).sum(2), 1)])
        piece, h, q, tip = temple(H, S, side); near = lambda p: (lambda q: q - p[np.argmin(((q[:, None] - p[None]) ** 2).sum(2), 1)]); G = tube(piece, np.linspace(1.5, 1.35, len(piece)) * MM, 6, flat=.62, phase=np.pi / 6); F.grid(G, strip(STRIP["piece"], G, 2 + 14 * (side > 0)), g + 40, near(piece))
        v = np.array([(0, 0, z) for z in (-2.6, -2.2, 2.2, 2.6)]) * MM; r = np.array([.3, 1.55, 1.55, .3]) * MM; w = np.arange(8) * 2 * np.pi / 7; G = h + v[:, None] + r[:, None, None] * np.stack([np.cos(w), np.sin(w), 0 * w], -1)[None]; F.grid(G, strip(STRIP["hinge"], G, 2, (1, 9)), g + 50, h)
        w = q[:tip + 1]; G = tube(w, np.linspace(1.0, .82, len(w)) * MM, 6, flat=.8); F.grid(G, strip(STRIP["temple" if side > 0 else "temple2"], G), g + 60, near(w)); w = q[tip - 1:]; r = np.interp(np.arange(len(w)), [0, 1.2, 4, len(w) - 1], [1.05, 1.55, 1.75, 2.0]) * MM; G = tube(w, r, 7, flat=.72); F.grid(G, strip(STRIP["tip"], G, 2), g + 70, near(w))
    for i, b in enumerate(S.bars(13)): G = tube(b, WIRE * (1.0 if i == 0 else 1.1), 7); F.grid(G, strip(STRIP["bars"], G, 1), 80 + i, lambda q, p=b: q - p[np.argmin(((q[:, None] - p[None]) ** 2).sum(2), 1)])
    return F.done(), L.done()

def paint():
    T = Atlas(A); T.c[:] = lin(150, 122, 74); o = outline(400) * 1e3; rng = np.random.default_rng(5)
    for side, I in LENS.items():
        u, v = I.mm(); P = np.stack([u, v, 0 * u + 40 * side], -1) * MM; e = I.dist(o * (side, 1)); n1, n2, n3 = fb(P, 60, 4, 3), fb(P, 240, 4, 9), fb(P, 1500, 3, 15); t = ss((22 - v + 3 * n1) / 46); c = mix(np.broadcast_to(lin(19, 23, 20), u.shape + (3,)), lin(60, 62, 49), t ** 1.4); rough = .055 + .012 * n1
        low = ss((8 - v) / 30); dust = (.12 + .88 * low) * np.exp(-np.maximum(e - .8, 0) / (1.3 + .8 * n1)) * ss((n2 + .75) / .8) + .35 * np.exp(-np.maximum(e - .8, 0) / 4.5) * ss((-v - 4) / 18) * ss((n2 + n1 + .35) / .6); speck = ss((n3 + .25 * n1 - .50) / .10) * .35          # dust in the corner between glass and wire, most of it at the bottom
        scr = np.zeros((I.h, I.w), np.float32)
        for k in range(46):          # fine scratches, wiped with a shirt tail: they run mostly the same way
            q = rng.uniform((-28, -24), (28, 24)); a = rng.normal(.5, .55); l = rng.uniform(2, 13) * (1 if k % 5 else 1.7); x = np.linspace(-.5, .5, 9); y = np.c_[q[0] + x * l * np.cos(a), q[1] + x * l * np.sin(a) + rng.normal(0, .12) * l * x * x]; cv2.polylines(scr, [np.round(I.px(y) * 16).astype(np.int32)], False, float(rng.uniform(.25, .8)), 1, cv2.LINE_AA, 4)
        scr = cv2.GaussianBlur(scr, (0, 0), .5); cx, cy, a = (12.5, -11., .6) if side > 0 else (15., -13., 2.5); x, y = (u - cx) * np.cos(a) + (v - cy) * np.sin(a), -(u - cx) * np.sin(a) + (v - cy) * np.cos(a); m = np.hypot(x / 9.5, y / 6.8); ridge = .5 + .5 * np.sin(np.hypot(x * .8 - 3, y * 1.15 + 1.5 * np.sin(x * .25)) * 2 * np.pi / .55); smear = ss((1.05 - m + .35 * n1) / .35) * (.45 + .55 * ridge) * ss((n2 + .75) / .6) + .5 * ss((1 - np.hypot((x + 9) / 13, (y + 1) / 5) + .4 * n1) / .5) * (.6 + .4 * n2); smear = smear if side > 0 else .28 * smear          # one thumb, wiped away sideways
        T.put(I, mix(mix(c, lin(120, 108, 88), .50 * np.clip(dust + .5 * speck, 0, 1)), lin(74, 74, 64), .14 * smear + .20 * scr), 0 * n1, rough + .42 * np.clip(dust, 0, 1) + .22 * np.clip(smear, 0, 1) + .22 * scr + .2 * speck, 1 - .35 * np.exp(-np.maximum(e, 0) / .7))
    u, v = BACK.mm(); T.put(BACK, np.broadcast_to(lin(20, 22, 20), u.shape + (3,)), 0 * u, .15)
    for i, (k, I) in enumerate(STRIP.items()):
        u, v = I.mm(); P = np.stack([u, 1.6 * np.cos(v * .785), 1.6 * np.sin(v * .785) + 30 * i], -1) * MM; n1, n2, n3 = fb(P, 45, 4, 21), fb(P, 260, 4, 25), fb(P, 1300, 2, 31)
        if k == "tip": c = lin(30, 25, 22) * (1 + .25 * n2)[..., None]; c = mix(c, lin(112, 100, 82), .25 * ss((n1 + n2) / .5)); T.put(I, c, .004 * n3, .42 + .2 * n2, 1.)
        elif k == "pad": c = lin(150, 138, 108) * (1 + .15 * n2)[..., None]; c = mix(c, lin(96, 84, 58), .5 * ss((n1 + n2 + .2) / .6)); T.put(I, c, .003 * n3, .34 + .15 * n2, 1.)
        else: worn = ss((n1 + .6 * n2 - .12) / .30); tar = ss((n2 + .7 * n3 - .10) / .35); c = mix(np.broadcast_to(lin(204, 164, 92), u.shape + (3,)), lin(188, 176, 150), .45 * worn); c = mix(c, lin(96, 70, 38), .62 * tar); T.put(I, c, .003 * n3, .27 + .08 * n1 + .22 * tar, 1., .9 - .35 * tar)          # gold wash worn to nickel where fingers hold it, brown where it is never wiped
    T.save("Shades")

if __name__ == "__main__":
    H = Head(); S = seat(H); F, L = build(H, S); F.save("shades_frame", "Shades", "hard"); L.save("shades_lens", "Shades", "hard"); paint(); c = np.concatenate([S.at(outline(200) * k, s, .9 * MM) for s in (1, -1) for k in (.4, .7, .95)]); print("  glass to skin at least %.1f mm" % (H.off(c)[0].min() * 1e3))
