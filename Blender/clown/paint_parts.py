"""Paints what is set into the Clown's head: eye(X, mm), teeth(X, mm) (teeth, gums, tongue), hair(X, mm). Called by paint.py; mm = METRES per texel.

Every texel knows its place from its own data: eyes from their (u, v) = angle from the pole of the cornea, teeth from their place in the frame of the single tooth (head.tooth), locks from (u, v) round and along the lock.
What the light of the level does not do is in the colour: the lid's shadow, the dark between and behind the teeth, the dark at the root and on the underside of the hair. So all of these give their own `occ` and shade 0
(only the core of the hair takes its occ from the baked ao). What has to stay a black hole under a lamp (pupil, throat side of tongue and gum, backs of the teeth) gets metal 1 over a nearly black colour: the shader then reflects with that colour instead of the 4 % of every other surface, which at this brightness is a grey film. The locks share six pictures (lock_a .. lock_f), each used some forty times all over the head: nothing in them may depend on where the one lock sat that was baked, least of all its ao."""
import json
import numpy as np
from functools import lru_cache
from scipy.spatial import cKDTree
import bake, body, design
from paint import fbm, mix
from sculpt import ss, noise3
K = design.HEAD_K; A = np.array; cl = lambda x: np.clip(x, 0, 1)
gauss = lambda x: np.exp(-x * x)
def hsh(i, k=0): return np.modf(np.abs(np.sin(np.asarray(i, float) * 12.9898 + k * 78.233 + 1.7) * 43758.5453))[0]          # a fixed random number 0..1 for a whole number
def line(d, w, mm): return cl((w / 2 - np.abs(d)) / mm + .5) * np.minimum(1, w / mm)          # a line w metres wide at distance d, honest when it is thinner than a texel
def tint(c, col, k): return c * (1 + (A(col) - 1) * cl(k)[:, None])                          # multiplies: a glaze, not a cover

def redfloor(c): return np.maximum(c, .012 * cl(c[:, :1] / .05) * A([0, 1, 1]))               # a lit red keeps some green and blue, else it dies in the coloured lights of the level

# ================================================================ eyes
BALL = .0107 * K; UP_LOOK = np.radians(3.5); X_LID = np.arange(-13.5, 13.6, 1.5) * 1e-3
# the lid edges as they stand in front of the ball in the game mesh, world mm from its centre; x from the nose outwards (measured with rays from the front)
LID = dict(L=(A([-.2, .6, 1.2, 1.8, 2.4, 2.8, 3.4, 3.8, 4.2, 4.4, 4.4, 4.4, 4.4, 4.2, 4.0, 3.8, 3.6, 3.2, 2.4]) * 1e-3, A([-5.0, -5.2, -5.6, -6.0, -6.2, -6.4, -6.6, -7.0, -7.2, -6.8, -6.2, -6.0, -5.8, -5.6, -5.2, -4.2, -3.2, -2.4, -1.8]) * 1e-3),
           R=(A([-.4, .4, .8, 1.4, 2.0, 2.4, 2.6, 2.8, 3.0, 3.2, 3.2, 3.6, 3.8, 3.8, 3.8, 3.8, 3.4, 3.0, 2.6]) * 1e-3, A([-4.4, -4.8, -5.4, -5.8, -6.4, -6.4, -6.2, -6.0, -6.0, -6.0, -5.8, -5.4, -5.0, -4.8, -4.4, -3.8, -3.2, -2.4, -1.4]) * 1e-3))
IRIS, PUPIL = 24.4, 8.0                                                       # degrees from the pole
GLINT = A([.92, .40]) * .26                                                   # slope of the cornea towards his left and up: the glint stands that many radians from the pole, on the same side in both eyes
@lru_cache(None)
def veins(side):
    """a few dozen crooked, forking vessels that creep from the corners of the eye towards the iris: points in degrees, width in m, strength"""
    g = np.random.default_rng(dict(L=4, R=9)[side]); P, W, S = [], [], []
    def run(p, w, s, end, turn, lvl=0):
        a = np.arctan2(-p[1], -p[0]) + turn; b = 0.; wob = g.uniform(0, 6)
        for i in range(150):
            r = np.hypot(*p)
            if r < end or r > 88 or w < 4e-5: return
            home = np.arctan2(-p[1], -p[0]); b = b * .88 + g.normal(0, .075); a = a + b * .5 + .20 * np.sin(np.arctan2(np.sin(home - a), np.cos(home - a))) + .13 * np.sin(i * .37 + wob); p = p + .34 * A([np.cos(a), np.sin(a)]); w *= .9945; P.append(p); W.append(w); S.append(s)
            if lvl < 2 and g.random() < .016: run(p.copy(), w * g.uniform(.5, .8), s * .9, end + g.uniform(0, 14), g.choice((-1, 1)) * g.uniform(.4, .9), lvl + 1)
    for out in (1, -1):
        for _ in range(15 if out > 0 else 17):
            a = np.radians(g.normal(0, 24)); r = g.uniform(62, 80); run(A([np.cos(a) * out, np.sin(a)]) * r, g.choice((1, 1.3, 1.8, 2.6)) * 2.0e-4, g.uniform(.55, 1), g.uniform(26, 44), g.normal(0, .35))
    for _ in range(9): a = np.radians(g.choice((-90, 90)) + g.normal(0, 38)); run(A([np.cos(a), np.sin(a)]) * 66, 1.7e-4, g.uniform(.4, .8), g.uniform(27, 44), g.normal(0, .4))
    return cKDTree(A(P)), A(W), A(S)

def eye(X, mm):
    """from below: yellowed old white with blotches -> a flush of dull pink from the corners -> vessels -> iris: fibres over a dark ground, a brown rust round the small pupil, a dark ring, a milky haze of age at its edge
    -> what shades it: the lid's shadow over the upper third, sore brown rims, the wet line on the lower lid.
    The player's lamp sits beside his head, so on a round eye that looks at him the glint would lie exactly on the pupil and turn it white: the pupil is matt, and GLINT tips the cornea so that its glint sits beside the pupil, at the upper outer quarter of the iris"""
    n = len(X["P"]); c = np.zeros((n, 3)); ro = np.zeros(n); h = np.zeros(n); oc = np.zeros(n); me = np.zeros(n); left = X["name"][X["pi"]] == "eyeL"
    for side, s, m in (("L", 1, left), ("R", -1, ~left)):
        if not m.any(): continue
        uv = X["uv"][m] / BALL; an = np.hypot(*uv.T); d = np.degrees(an); q = uv / np.maximum(an, 1e-9)[:, None]; sd = 0 if side == "L" else 40; k_ = np.c_[q, 0 * d]
        nz = lambda f, along, o, k: fbm(np.c_[q * f, d * along], o, k + sd)                                   # noise that runs along the radius
        flat = np.c_[uv * BALL, np.full(len(d), .1 * s)]
        # where it is under the lids: world metres in front of the ball, x outwards
        D = np.c_[np.sin(an) * q[:, 0], -np.cos(an), np.sin(an) * q[:, 1]]; y, z = D[:, 1] * np.cos(UP_LOOK) + D[:, 2] * np.sin(UP_LOOK), D[:, 2] * np.cos(UP_LOOK) - D[:, 1] * np.sin(UP_LOOK); x = D[:, 0] * s * BALL; z = z * BALL; up, lo = (np.interp(x, X_LID, t) for t in LID[side]); du, dl = up - z, z - lo
        corner = np.maximum(ss((-x - .0072) / .0058), .85 * ss((x - .0090) / .0055))
        # the white
        w = A([.59, .52, .365]) * (1 + .07 * fbm(flat * 260, 3, 3 + sd))[:, None]; w = mix(w, (.45, .345, .175), .62 * ss((fbm(flat * 170 + 4, 3, 9 + sd) + .12) / .5) + .55 * gauss((d - 37) / 8) * gauss(uv[:, 1] / .22)); w = mix(w, (.33, .285, .22), .40 * ss((fbm(flat * 95 + 9, 3, 15 + sd) - .05) / .5))
        w = tint(w, (.84, .56, .48), .60 * ss((d - 38) / 34) * cl(.75 + .8 * fbm(flat * 210, 3, 21 + sd)))
        T, W, S = veins(side); e, j = T.query(np.degrees(uv), 4); e = np.radians(e) * BALL; k = (cl((W[j] / 2 - e) / mm + .5) * np.minimum(1, W[j] / mm) * S[j]).max(1); near = (gauss(e / .00042) * S[j]).max(1); w = tint(w, (.88, .60, .54), .75 * near); w = mix(w, mix(np.tile((.30, .085, .062), (len(d), 1)), (.17, .042, .036), S[j[:, 0]]), .90 * k)
        # the iris
        f1, f2 = nz(17, .10, 3, 30), nz(44, .16, 2, 33); f = .62 * f1 + .55 * f2; crypt = ss((nz(7, .22, 2, 37) - .18) / .22) * ss((d - 10) / 3) * ss((20 - d) / 3); col_ = 12.6 + 1.3 * nz(6, 0, 2, 39)
        i = mix(np.tile((.052, .080, .062), (len(d), 1)), (.335, .420, .330), cl(.46 + 1.20 * f)); i = mix(i, (.27, .180, .070), .72 * cl(1.15 - (d - PUPIL) / (col_ - PUPIL)) * cl(.75 + .9 * f1)); i = i * (1 + .30 * gauss((d - col_) / 1.0) * cl(.6 + f2))[:, None] * (1 - .50 * crypt)[:, None]
        i = mix(i, (.30, .20, .085), .55 * ss((nz(2.3, .03, 2, 43) - .22) / .25)); i = i * (1 + .22 * ss(-uv[:, 1] / .34) - .16 * ss(uv[:, 1] / .34))[:, None]          # light gathers in the lower half: the cornea is a lens
        rim = IRIS + .75 * fbm(k_ * 2.7, 2, 45 + sd); i = i * (1 - .50 * ss((d - rim + 10.5) / 7))[:, None] * (1 - .90 * ss((d - rim + 5.6) / 3.6))[:, None]; i = mix(i, (.30, .32, .27), .22 * gauss((d - rim + .5) / 1.5) * ss((np.abs(q[:, 1]) - .35) / .5))
        i = i * (1 - .975 * ss((PUPIL + .5 * fbm(k_ * 3.1, 2, 47 + sd) - d) / 1.1 + .5))[:, None]; out = ss((d - rim + .3) / 2.0); a = mix(i, w, out)
        # what lies over it
        a = mix(a, A((.235, .082, .058)) * (1 + .4 * fbm(flat * 420, 2, 51 + sd))[:, None], .90 * corner * ss((d - 30) / 12)); sore = np.maximum(gauss(np.maximum(dl, 0) / .0014), gauss(np.maximum(du, 0) / .0011)) * (1 + .5 * fbm(flat * 330, 2, 55 + sd)); a = mix(a, (.135, .055, .042), .82 * sore * (1 - .45 * (1 - out)))
        lid = .74 * gauss(np.maximum(du - .0002, 0) / .0031) + .20 * gauss(np.maximum(du, 0) / .0008) + .22 * gauss(np.maximum(dl, 0) / .0009); lid = np.maximum(cl(lid), .55 * ss((np.abs(x + .0002) - .0092) / .0055)); lid = np.where((du < 0) | (dl < 0), .9, lid); a = a * (1 - lid[:, None] * A([.80, .84, .85])); wet = line(dl - .00095 - .00025 * fbm(np.c_[x * 300, x * 0, x * 0 + sd], 2, 57), .00042, mm) * (np.abs(x) < .0095); a = mix(a, (.40, .335, .26), .40 * wet)
        c[m] = np.maximum(a, .0042); ro[m] = .25 + (.07 + .05 * fbm(flat * 300, 2, 61 + sd)) * out - .06 * wet + .65 * (1 - ss((d - PUPIL - .8) / 2.6)); oc[m] = 1 - .85 * lid; me[m] = 1 - ss((d - PUPIL + .6) / 1.4)
        h[m] = out * (1.6e-5 * fbm(flat * 700, 2, 63 + sd) + 1.4e-5 * near) + uv @ GLINT * BALL * (1 - ss((d - 13) / 24))
    return dict(col=redfloor(c), rough=np.clip(ro, .20, .90), metal=me, h=h, shade=0., occ=oc)

# ================================================================ teeth, gums, tongue
# each tooth lived its own life: ochre, brown, dead grey (shares over old ivory), tartar, how much of the light of the mouth reaches it is worked out from its place
LIFE = dict(up00=(.15, .0, .10, .5), up01=(.70, .30, .0, .7), up02=(.25, .05, .25, .5), up03=(.60, .35, .0, .8), up04=(.5, .4, .0, .8), up05=(.5, .5, .0, .9), up06=(.45, .10, .0, .6), up07=(.10, .10, .75, .7), up08=(.60, .45, .0, .6), up09=(.2, .9, .2, 1.), up10=(.5, .45, .1, .9), up11=(.5, .5, .0, .9),
            lo00=(.45, .15, .0, 1.2), lo01=(.30, .25, .1, 1.4), lo02=(.60, .20, .0, 1.1), lo03=(.4, .35, .0, .9), lo04=(.5, .5, .0, .9), lo05=(.5, .5, .0, .9), lo06=(.25, .15, .3, 1.5), lo07=(.55, .25, .0, 1.2), lo08=(.35, .45, .1, 1.1), lo09=(.5, .45, .0, .9), lo10=(.5, .5, .0, .9))
IVORY, OCHRE, BROWN, DEAD = A([.46, .375, .225]), A([.390, .262, .105]), A([.205, .118, .048]), A([.205, .175, .122])
@lru_cache(None)
def frame(name):
    """a tooth's own axes (columns) and origin (middle of its front at the gum line) in head space, as head.tooth sets it; its numbers"""
    import head; from posing import rot
    up = name[:2] == "up"; q = (head.UPPER_ROW if up else head.LOWER_ROW)[int(name[2:])]; s0, wide, gz, ez, thick, roll, turn, lean, slope, kind = q; gz, ez = (gz, ez) if up else (gz + head.LOW_UP, ez + head.LOW_UP); l, p = head.arch_path(up); at = lambda s: A([np.interp(s, l, p[:, 0]), np.interp(s, l, p[:, 1])]); t = at(s0 + .001) - at(s0 - .001)
    M = rot((0, 0, 1), np.degrees(np.arctan2(t[1], t[0])) + turn) @ rot((0, 1, 0), roll) @ rot((1, 0, 0), lean * (1. if up else -1.)); return M, np.r_[at(s0), gz], dict(up=up, s0=s0, wide=wide * K, thick=thick * K, H=abs(ez - gz) * K, slope=slope, kind=kind, seed=(20 if up else 50) + int(name[2:]))

def tooth(name, x, N, mm):
    """x, N in head space. All marks run along the tooth, as tea, smoke and spittle run and as enamel cracks: ivory that turns to ochre and brown towards the neck -> fine streaks -> brown packing down the sides -> a grey, glassy biting edge
    -> hairline cracks -> a few pits -> the crust of tartar and the dark line, both along the scalloped edge of the gum"""
    M, o, f = frame(name); V = (x - o) @ M; n = N @ M; sg = -1. if f["up"] else 1.; sd = f["seed"]; H, w = f["H"], f["wide"]; ridge = noise3(V * (900, 200, 70) + sd, sd + 3); V = V * K; hz = V[:, 2] * sg; px = V[:, 0] / w; och, bro, dead, tar = LIFE[name]; front = ss((-n[:, 1] + .25) / .6); P = V + sd * .037; stump = f["kind"] == "stump"
    cut = f["slope"] * (px + .5) + (.30 * ss((px * (1 if sd % 2 else -1) - .02) / .30) if f["kind"] == "chip" else 0); edge = H * (1 - cut) - hz; t = cl(hz / H)          # edge: metres to the biting edge, along the tooth
    g0, v1, v2, g2 = fbm(P * (210, 210, 130), 3, sd), fbm(P * (560, 560, 62), 3, sd + 1), noise3(P * (1500, 1500, 110) + 5, sd + 2), fbm(P * 1100, 2, sd + 3); neck = hz - .0024 * K * np.clip(np.abs(2 * px), 0, 1.1) ** 1.2 + .0006 * v1 + .0004 * g2          # metres from the edge of the gum, which climbs between the teeth (as the light mesh has it: a plain V)
    c = mix(mix(np.tile(IVORY, (len(V), 1)), OCHRE, och), BROWN, bro * .8); c = c * (.76 + .34 * hsh(sd, 5)) * (1 + (hsh(sd, 6) - .5) * A([0, .10, .34])); c = mix(c, c * A([.86, .70, .46]), ss((.95 - t + .22 * v1) / .75)); c = mix(c, OCHRE * .52, .80 * ss((.0062 - neck + .0022 * v1 + .0014 * g0) / .0068)); c = mix(c, DEAD * (.70 + .5 * t)[:, None], .85 * dead)
    c = c * (1 + .14 * g0 + .10 * v1 + .05 * v2 + .05 * g2 + .07 * noise3(P * (75, 75, 640) + 3, sd + 5) * ss((.9 - t) / .4))[:, None]; c = mix(c, (.215, .125, .048), .34 * ss((v1 + .5 * g0 - .10) / .35) * (.35 + .65 * (1 - t)))          # streaks, few, or it is wood; faint growth lines across
    side = ss((np.abs(px) - .335 + .10 * v1 + .05 * g0) / .13); c = mix(c, (.062, .034, .015), .90 * side)
    glass = ss((.0026 + .0009 * v1 - edge) / .0022) * front * (not stump) * (1 - .6 * dead); c = mix(c, c * A([.58, .66, .80]) + A([.004, .006, .010]), .80 * glass); worn = ss((n[:, 2] * sg - .55) / .25) * ss((.0012 - edge) / .0006); c = mix(c, A([.36, .30, .20]), .35 * gauss((edge - .00035) / .00030) * front * (1 - worn) * (not stump))          # the enamel is thin there and light passes through; its very rim is chalky
    c = mix(c, A((.180, .100, .040)) * (1 + .3 * g2)[:, None], .85 * worn); broken = worn * (ss((px * (1 if sd % 2 else -1) - .02) / .12) if f["kind"] == "chip" else 1. if stump else 0); c = mix(c, (.085, .048, .022), .75 * broken); c = mix(c, (.07, .038, .017), .65 * gauss((edge - .0009) / .0005) * (1 - worn) * (f["kind"] != ""))
    cr = np.zeros(len(V)); sp = np.zeros(len(V))
    for k in range(2 + int(3 * hsh(sd, 1))): a = (hsh(sd, 10 + k) - .5) * .72; b0, b1 = .05 + .45 * hsh(sd, 20 + k), .70 + .5 * hsh(sd, 25 + k); cr = np.maximum(cr, line(V[:, 0] - a * w - .0008 * fbm(np.c_[hz * 190, hz * 0 + sd, hz * 0 + k], 2, sd + k), .00013, mm) * ss((t - b0) / .12) * ss((b1 - t) / .12) * front * (.35 + .65 * hsh(sd, 30 + k)))
    for k in range(1 + int(2 * hsh(sd, 2))): r = np.hypot((V[:, 0] - (hsh(sd, 40 + k) - .5) * .60 * w) * 1.5, hz - (.30 + .5 * hsh(sd, 50 + k)) * H); sp = np.maximum(sp, ss((.0003 + .0007 * hsh(sd, 60 + k) + .0007 * v1 - r) / .0005) * front * (.4 + .6 * hsh(sd, 70 + k)))
    c = mix(c, (.095, .050, .021), .80 * cr); c = mix(c, (.060, .034, .017), .75 * sp)
    k = ss((.0004 + .0021 * tar + .0014 * tar * side + .0016 * tar * fbm(P * (330, 330, 260) + 2, 3, sd + 12) - neck) / .0006 + .5) * (tar > .05); c = mix(c, mix(np.tile((.205, .142, .066), (len(V), 1)), (.088, .052, .023), ss(.55 - neck / .0022 + .8 * g2)), .85 * k); gl = np.maximum(ss((.0013 - neck) / .0008), .62 * ss((.0042 - neck) / .0036)); c = mix(c, (.034, .019, .011), .93 * gl)
    # dark of the mouth: backs, the teeth further back, the lip over them
    far = np.interp(abs(f["s0"]), (.010, .023, .032, .040, .050), (1, .88, .64, .44, .30)); lip = .42 + .58 * ss((hz - .0004) / .0070) if f["up"] else .34 + .44 * ss((hz - .001) / .0085); dark = far * lip * (.18 + .82 * front) * (.6 if stump else 1)
    r = .35 + .05 * g0 + .06 * v1 + .10 * side - .04 * glass + .25 * sp + .18 * worn + .26 * k + .10 * gl; r = r + (.90 - r) * ss((.80 - dark) / .60); h = 1.0e-4 * K * .6 * ridge * front + 1.6e-5 * v2 + 1.0e-5 * g2 + 1.6e-4 * k * (1 + .7 * g2) - 5e-5 * cr - 9e-5 * sp; return c * dark[:, None], r, h, .25 + .75 * dark, .9 * ss((.34 - dark) / .20)

def gum(P, uv, x, low, mm):
    """old, brown and mauve, never red. The band that shows, from the tooth upwards: a dark wet rim, 1 mm -> dull mauve, paler where it is stretched over the roots, thin dusky veins -> shade under the lip. Everything behind the teeth black and matt"""
    s, up = uv[:, 0] / K, (uv[:, 1] / (.018 * K) - .46) * .0147 * K; a, b = fbm(P * 330, 3, 71), fbm(P * 900, 3, 74); up = up + .0003 * b; c = A([.120, .056, .043]) * (1 + .25 * a + .15 * b)[:, None]; c = mix(c, (.185, .110, .080), .60 * gauss((up - .0042) / .0022) * cl(.7 + a)); c = mix(c, (.058, .031, .029), .75 * ss((.075 - np.abs(noise3(P * (420, 420, 210) + 7, 83))) / .06) * ss(up / .002)); c = mix(c, (.048, .029, .022), .7 * ss((fbm(P * 260 + 8, 3, 79) - .16) / .22))
    rim = 1 - ss((up - .0004) / .0012); c = mix(c, (.040, .021, .017), .85 * rim); front = ss((up + .0005) / .0008); dark = np.interp(np.abs(s), (.012, .026, .038, .052), (1, .75, .50, .3)) * np.where(low, .55, .90) * front; return c * dark[:, None], .42 + .08 * a + .55 * ss((.62 - dark) / .4), 6e-5 * a + 2.5e-5 * b, .15 + .75 * dark, ss((.45 - dark) / .35)
def tongue(P, x, mm):
    """dull meat under a dirty yellow-grey coat that thickens to the back; a furrow in the middle. Only its tip gets light, the rest is black and matt like all that lies behind the teeth. One looks along it, so all its noise is drawn out lengthwise (else it turns into cross grain),
    and its outline sinks into the black before the mesh ends"""
    Q = x * (1, .16, 1); a, b = fbm(Q * 420, 3, 81), fbm(Q * 2100, 2, 84); back = ss((x[:, 1] + .1268) / .030); c = A([.066, .037, .033]) * (1 + .25 * a)[:, None]; c = mix(c, A((.100, .080, .056)) * (1 + .22 * b)[:, None], .62 * ss((back - .10 + .5 * a) / .6) * ss((.0150 - np.abs(x[:, 0])) / .006)); c = c * (1 - .50 * gauss((x[:, 0] + .0006 * a) / .0013) * ss((x[:, 1] + .125) / .006))[:, None]
    dark = np.interp(x[:, 1], (-.127, -.120, -.110, -.098, -.080), (.50, .26, .10, .04, .02)) * (.40 + .60 * ss((x[:, 2] - 1.4860) / .007)) * (.10 + .90 * ss((.0165 - np.abs(x[:, 0])) / .0070)); return c * dark[:, None], .62 + .10 * a + .36 * ss((.6 - dark) / .4), 5e-5 * b + 5e-5 * a, .1 + .8 * dark, ss((.60 - dark) / .40)

def teeth(X, mm):
    """tooth, gum and tongue, told apart by the name of the part. What faces the throat is black, matt and metal 1, so the mouth stays a hole behind a row of lit teeth"""
    B = body.bind(); i = body.IX["Head"]; R = B.A[i] / K; x = (X["P"] - B.t[i]) @ R / K; N = X["N"] @ R; n = len(x); c = np.zeros((n, 3)); ro = np.zeros(n); h = np.zeros(n); oc = np.zeros(n); me = np.zeros(n); name = X["name"]
    for p in np.unique(X["pi"]):
        m = X["pi"] == p; q = str(name[p]); r = gum(X["P"][m], X["uv"][m], x[m], q == "gum_lo", mm) if q[:3] == "gum" else tongue(X["P"][m], x[m], mm) if q == "tongue" else tooth(q, x[m], N[m], mm); c[m], ro[m], h[m], oc[m], me[m] = r
    return dict(col=np.maximum(np.clip(c, 0, .6), (.0085, .0062, .0060)), rough=np.clip(ro, .32, 1.), metal=me, h=h, shade=0., occ=oc)

# ================================================================ hair
# the soft ground under the strands comes from bake.soften(); h is only single hairs
# six pictures for all the locks, so six histories, close to each other (neighbours must melt into one tuft): brightness, where the bleach begins (share of the length), how much of it, how far the dye has washed out to orange, dust, how much of the lock never took the dye (straw)
LOCK = dict(lock_a=(1.14, .76, .60, .0, .5, 0), lock_b=(1.09, .86, .30, .0, .3, 0), lock_c=(1.17, .70, .85, .05, .5, 0), lock_d=(1.12, .82, .45, .0, .4, 0), lock_e=(1.06, .72, .55, .45, .3, .12), lock_f=(1.00, .64, .45, .80, .2, .85))          # f lies loose on the white paint of temples and nape and nowhere else: any red, even ginger, is a run of blood there at 6 m
ROOT, DYE, WASHED, BLEACH, DUST, STRAW = A([.046, .0125, .0120]), A([.215, .0205, .0128]), A([.250, .0560, .0240]), A([.370, .0880, .0310]), A([.190, .125, .090]), A([.255, .130, .066])
def lock(isl, uv, mm):
    """along the lock, big to small: greasy dark root in the first quarter -> clown red -> paler and more orange where sun and soap took the dye -> bleached ends. Across it only single strands, a texel or two wide and never far from each other in tone
    (broad stripes make wood of it), a few bunches stuck together with grease; the ends part into strands. A thin veil of dust on the back of the lock"""
    import hair as HR
    w0, _, L0, n, _ = HR.SHAPES[isl]; br, bl, amt, wash, dust, straw = LOCK[isl]; sd = HR.seed_of[isl]; q = np.clip(uv[:, 0] / (w0 * .001 * 2.35 / 2), 0, 2); v = cl(uv[:, 1] / (L0 * .001)); m_ = v * L0 * .1; ang = np.minimum(q, 2 - q)          # m_: cm along; ang: 0 and 1 at the two edges on both faces
    y = uv[:, 0] * 1e3 + .9 * noise3(np.c_[uv[:, 0] * 160, m_ * .55, q * 0 + sd], sd) + .5 * noise3(np.c_[uv[:, 0] * 420, m_ * .9, q * 0 + sd + 5], sd + 1)          # mm across, wandering: strands cross and run together
    st = lambda f, a, k: noise3(np.c_[y * f + k * 9.7, m_ * a, np.full(len(v), sd + k * .37)], sd + k)                                             # a number per strand: f strands per mm, a changes per cm
    s0, s1, s2, s3 = st(.16, .10, 0), st(.45, .22, 1), st(.95, .35, 2), st(1.9, .55, 3); end = ss((v - .72) / .28)
    vv = v + .07 * s0 + .06 * s1 + .07 * s2; c = mix(np.tile(ROOT, (len(v), 1)), DYE, ss((vv - .05) / .30)); c = mix(c, WASHED, cl(wash + .30 * ss((vv - .45) / .45) + .10 * s1 + .45 * s2)); c = mix(c, BLEACH, amt * ss((vv - bl) / .30) * cl(.70 + .4 * s1 + 1.0 * s2)); c = mix(c, STRAW, cl(straw * (1 + .5 * s1 + .5 * s2)))
    c = c * (br * (1 + .08 * s0 + .08 * s1 + (.26 + .16 * end) * s2 + .55 * s3))[:, None]; one = ss((st(1.35, .40, 7) - .34) / .16); c = c * (1 + .42 * one * A([1, 1.22, 1.1])[:, None]).T * (1 - .38 * ss((st(1.35, .40, 8) - .36) / .16))[:, None]; stuck = gauss(s0 / .055) * ss((v - .1) / .2); c = c * (1 - (.16 + .22 * end) * stuck)[:, None]          # strands; single pale and single dark hairs; the few seams between the bunches
    out = np.where(q < 1, np.sin(np.pi * np.minimum(q, 1)) ** .6, 0); c = c * np.where(q < 1, .80 + .20 * out, .66)[:, None]; k = dust * ss((out - .3) / .5) * ss((v - .15) / .3) * cl(.55 + 1.0 * fbm(np.c_[uv * (60, 38), q * 0 + sd * .13], 2, sd + 9)) * (.8 + .5 * s2); c = mix(c, DUST, .24 * k)
    r = .62 + .04 * ss((v - .25) / .4) + .05 * s2 + .04 * k; oc = (.45 + .55 * ss((v - .03) / .35)) * np.where(q < 1, .75 + .25 * out, .6); flat = ss(ang * w0 * 1.17 / 3.0) * ss((v - .02) / .06) * (1 - ss((v - .93) / .07)); return c, r, (1.0e-4 * s2 + 1.3e-4 * s3 + 5e-5 * one - 5.0e-5 * stuck) * flat, oc
@lru_cache(None)
def flow(): import hair as HR; H = HR.Head(); return HR.Volume(H, {k: HR.Mass(k, H, v) for k, v in HR.MASSES.items()})
def combed(P, n=16, step=.0015):
    """strands on the core, coarse and fine, -2 .. 2: noise averaged along the way the hair runs there (the sculptor's own field)"""
    V = flow(); a = np.zeros((2, len(P))); b = 0
    for sg in (-1, 1):
        q = P.copy()
        for i in range(n): g = 1 - (i / n) ** 2; a += [g * noise3(q * 340, 95), g * noise3(q * 560, 97)]; b += g * g; v = V.run(q); u = V.n(q); v = v - u * (v * u).sum(1, keepdims=True) * .96; q = q + sg * step * v
    return a / np.sqrt(b) / .42
def core(X, m, isl, mm):
    """the hair under the locks: dark auburn shadow, nearest to the scalp and in the gaps darkest, never as red as the locks and quite matt: redder, smoother or with a sheen it turns into flesh or leather.
    k = the strands the sculptor combed into it (in his colour, right on what EVEN leaves of his relief; weak); its texels are too big for single hairs"""
    P, a = X["P"][m], X["ao"][m]; far = X["loc"][m, 0] * 2; k = np.clip(X["col"][m, 0] / (.036 + .114 * ss(far * 1.2)), .3, 1.6); s1, s2 = combed(P); g = fbm(P * 30, 3, 93); open_ = cl(.08 + .92 * ss((a - .15) / .75) * (.40 + .60 * ss(far / .6)) + .18 * g)
    one = ss((s1 + .8 * s2 + .15) / 1.5)          # thin strands, little lighter than their ground: with more contrast the way they swirl round the tufts reads as burl wood
    c = mix(np.tile((.037, .0165, .0120), (len(P), 1)), (.090, .0215, .0124), open_) * np.clip((.76 + .42 * one) * (1 + .35 * (k - .95) + .12 * g), .40, 1.8)[:, None]; return c, 1., 1.6e-4 * s1 + 1.6e-4 * s2, .30 + .6 * a
def hair(X, mm):
    """core = the dark mass under the locks, lock = one of the six pictures all locks share. No green or blue under .012 (a lit red would die in the coloured lights), nothing smoother than .58: hair with a sheen is varnished wood here"""
    isl = X["isl"]; n = len(X["P"]); c = np.zeros((n, 3)); ro = np.zeros(n); h = np.zeros(n); oc = np.zeros(n)
    for i in np.unique(X["ii"]):
        m = X["ii"] == i; q = str(isl[i]).split(":")[1]; c[m], ro[m], h[m], oc[m] = core(X, m, q, mm) if q[:4] == "core" else lock(q, X["uv"][m], mm)
    return dict(col=np.clip(c, (.02, .012, .012), .6), rough=np.clip(ro, .58, 1.), h=h, shade=0., occ=oc)
