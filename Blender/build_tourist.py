# ---------------------------------------------------------------------------
# "Lost Tour Group" player characters - procedural build.
# Blender 5.1, headless:  blender.exe -b --python build_tourist.py -- [flags]
# flags:  nosave      don't write the .blend
#         norender    skip the preview renders
#         nocloth     skip the cloth simulation (fast, for checking shapes)
#         noao        skip the contact-shadow bake
#         noexport    don't write the rigged FBX files
#         noposes     skip the pose-test renders
#         detail=<f>  mesh density multiplier for the non-cloth parts (default 1.0)
#         cloth=<m>   size of a cloth quad in metres (default 0.013)
#         atlas=<n>   texture atlas size in pixels (default 4096)
#         nopaint     reuse the textures already on disk
#         py=<path>   system Python that has numpy + Pillow (default: python)
#         out=<dir>   where the preview PNGs go (default: system temp)
#         tex=<dir>   write textures here instead of textures/tourist (trial builds)
#         export=<dir>  write the FBX files here instead of export/tourist
#
# How a character is made:
#   1. Every part is drawn as "lofts": stacks of superellipse rings skinned
#      into tubes.  The rings in this file are only the control profile -
#      loft() splines extra rings in between.
#   2. Flesh (head, hands) is drawn as overlapping lumps of clay, then fused
#      into one skin, relaxed, thinned and unwrapped - see organic().
#   3. Garments (jacket, sleeves, shorts) are cut slightly too big and then
#      simulated as real cloth over a rough body, so their folds are the ones
#      physics gives - see simulate().  Whatever is worn on them (zip, lanyard,
#      badge, pockets, straps) is carried along afterwards - see Binder.
#   4. Hair is individual locks.
#   5. Everything shares one texture atlas per character.  Contact shadows are
#      baked into it, and paint_tourist_atlas.py paints the fabric weaves,
#      stitching and printed text in real units.
# The model is an A-pose: rig it as it stands and pose the armature to a
# T-pose for the Unity export.
#
# Blender axes: +Z up, the character faces -Y, its LEFT arm is on +X.
# Feet stand on z = 0.
# ---------------------------------------------------------------------------
import bpy, bmesh, math, os, sys, tempfile, json, subprocess, shutil, time, random
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
DO_SAVE = "nosave" not in argv
DO_RENDER = "norender" not in argv
T_POSE = "tpose" in argv
DETAIL = 1.0
ATLAS = 4096
CLOTH_MESH = 0.013
DO_CLOTH = "nocloth" not in argv
DO_AO = "noao" not in argv
DO_EXPORT = "noexport" not in argv
DO_POSES = "noposes" not in argv
AO_SIZE, AO_SAMPLES = 2048, 32
DO_PAINT = "nopaint" not in argv
PYTHON = shutil.which("python") or "python"
PREVIEW = os.path.join(tempfile.gettempdir(), "tourist_preview")
for a in argv:
    if a.startswith("out="):
        PREVIEW = a[4:]
    elif a.startswith("detail="):
        DETAIL = float(a[7:])
    elif a.startswith("atlas="):
        ATLAS = int(a[6:])
    elif a.startswith("cloth="):
        CLOTH_MESH = float(a[6:])
    elif a.startswith("py="):
        PYTHON = a[3:]

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
TEX_DIR = os.path.join(ROOT_DIR, "textures", "tourist")
EXPORT_DIR = os.path.join(ROOT_DIR, "export", "tourist")
FONT = os.path.join(os.path.dirname(bpy.app.binary_path),
                    "%d.%d" % bpy.app.version[:2], "datafiles", "fonts", "Inter.woff2")
for a in argv:
    if a.startswith("tex="):
        TEX_DIR = a[4:]
    elif a.startswith("export="):
        EXPORT_DIR = a[7:]
PAD = 6                       # atlas pixels of bleed round every island
C, D = bpy.context, bpy.data
TAU, PI = math.pi * 2.0, math.pi
SQ2 = math.sqrt(2.0)
ARM_DOWN = 0.0 if T_POSE else math.radians(50.0)
ELBOW_BEND = math.radians(2.0 if T_POSE else 17.0)     # forearm swings forward
FINGER_CURL = math.radians(5.0 if T_POSE else 15.0)    # per knuckle, relaxed hand
BRAND = "adios"               # the jacket's sportswear label (see paint_tourist_atlas.py)

SEG = 0.030 / DETAIL          # longest ring spacing along a curved profile
CORNER_DEG = 50.0             # profile turns sharper than this stay creased
SHARP_DEG = 48.0              # face angle that gets a hard shading edge
BEND_STEP = 9.0               # degrees of profile turn per extra ring

# ------------------------------------------------------------------ palettes
# Slot order is fixed; a palette only changes the colours.
SLOTS = ["Jacket", "JacketYoke", "JacketTrim", "Reflective", "Zipper",
         "Shorts", "ShortsDark", "Skin", "Hair", "Hat", "HatBand",
         "Lens", "Frame", "Sock", "SockStripe", "Shoe", "ShoeAccent", "Sole",
         "Pack", "PackTrim", "Lanyard", "Badge", "BadgeHeader", "BadgeDark",
         "Camera", "Nail", "Outsole", "Inside"]

COMMON = dict(
    Reflective=(0.62, 0.64, 0.62), Zipper=(0.50, 0.50, 0.48),
    Lens=(0.020, 0.014, 0.010), Sock=(0.72, 0.70, 0.64),
    Shoe=(0.62, 0.60, 0.55), Sole=(0.74, 0.72, 0.66),
    Badge=(0.78, 0.77, 0.72), BadgeDark=(0.05, 0.05, 0.06),
    Camera=(0.035, 0.035, 0.040), Inside=(0.015, 0.014, 0.014),
    Outsole=(0.045, 0.045, 0.050),
)

PALETTES = [
    dict(name="Teal", hat="bucket", gear=("hippack",),
         Jacket=(0.020, 0.250, 0.270), JacketYoke=(0.620, 0.540, 0.360),
         JacketTrim=(0.012, 0.110, 0.125), Shorts=(0.420, 0.340, 0.215),
         ShortsDark=(0.300, 0.240, 0.150), Skin=(0.560, 0.330, 0.220),
         Hair=(0.060, 0.035, 0.020), Hat=(0.520, 0.450, 0.300),
         HatBand=(0.020, 0.250, 0.270), Frame=(0.700, 0.100, 0.060),
         SockStripe=(0.020, 0.250, 0.270), ShoeAccent=(0.020, 0.250, 0.270),
         Pack=(0.600, 0.120, 0.300), PackTrim=(0.040, 0.040, 0.045),
         Lanyard=(0.650, 0.080, 0.060), BadgeHeader=(0.060, 0.130, 0.420)),
    dict(name="Mustard", hat="cap", gear=("camera",),
         Jacket=(0.640, 0.380, 0.030), JacketYoke=(0.045, 0.060, 0.170),
         JacketTrim=(0.030, 0.040, 0.110), Shorts=(0.130, 0.150, 0.090),
         ShortsDark=(0.085, 0.100, 0.060), Skin=(0.230, 0.120, 0.070),
         Hair=(0.012, 0.010, 0.010), Hat=(0.560, 0.540, 0.480),
         HatBand=(0.045, 0.060, 0.170), Frame=(0.900, 0.850, 0.750),
         SockStripe=(0.640, 0.380, 0.030), ShoeAccent=(0.045, 0.060, 0.170),
         Pack=(0.020, 0.300, 0.330), PackTrim=(0.040, 0.040, 0.045),
         Lanyard=(0.650, 0.080, 0.060), BadgeHeader=(0.060, 0.130, 0.420)),
    dict(name="Coral", hat="visor", gear=("backpack",),
         Jacket=(0.560, 0.085, 0.060), JacketYoke=(0.640, 0.640, 0.600),
         JacketTrim=(0.230, 0.030, 0.025), Shorts=(0.060, 0.085, 0.150),
         ShortsDark=(0.040, 0.055, 0.100), Skin=(0.700, 0.470, 0.350),
         Hair=(0.420, 0.180, 0.045), Hat=(0.620, 0.600, 0.540),
         HatBand=(0.560, 0.085, 0.060), Frame=(0.030, 0.030, 0.035),
         SockStripe=(0.560, 0.085, 0.060), ShoeAccent=(0.560, 0.085, 0.060),
         Pack=(0.720, 0.560, 0.040), PackTrim=(0.040, 0.040, 0.045),
         Lanyard=(0.650, 0.080, 0.060), BadgeHeader=(0.060, 0.130, 0.420)),
    dict(name="Violet", hat="hood", gear=("hippack",),
         Jacket=(0.200, 0.075, 0.350), JacketYoke=(0.180, 0.520, 0.430),
         JacketTrim=(0.085, 0.030, 0.160), Shorts=(0.330, 0.330, 0.320),
         ShortsDark=(0.220, 0.220, 0.215), Skin=(0.420, 0.240, 0.150),
         Hair=(0.330, 0.300, 0.270), Hat=(0.400, 0.330, 0.210),
         HatBand=(0.200, 0.075, 0.350), Frame=(0.900, 0.620, 0.050),
         SockStripe=(0.200, 0.075, 0.350), ShoeAccent=(0.180, 0.520, 0.430),
         Pack=(0.700, 0.250, 0.040), PackTrim=(0.040, 0.040, 0.045),
         Lanyard=(0.650, 0.080, 0.060), BadgeHeader=(0.060, 0.130, 0.420)),
]


def full_palette(palette):
    """Every slot's colour for one character, filling in the shared ones."""
    out = {s: list(palette.get(s, COMMON.get(s, (1, 0, 1)))) for s in SLOTS}
    if "Nail" not in palette:
        r, g, b_ = out["Skin"]
        out["Nail"] = [min(1.0, r * 1.12 + 0.05), min(1.0, g * 1.10 + 0.03),
                       min(1.0, b_ * 1.10 + 0.03)]
    return out


def make_material(name):
    """One material per character, reading the painted atlas."""
    m = D.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")

    def tex(suffix, colour):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = D.images.load(os.path.join(TEX_DIR, name + suffix), check_existing=False)
        if not colour:
            n.image.colorspace_settings.name = "Non-Color"
        return n

    nt.links.new(tex("_BaseColor.png", True).outputs["Color"], bsdf.inputs["Base Color"])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(tex("_Normal.png", False).outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(tex("_ORM.png", False).outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    return m


# ------------------------------------------------------------- ring helpers
# A ring is (centre, u, v, p[, warp]): points are centre + u*c + v*s with c/s
# taken from a superellipse of exponent p (2 = ellipse, higher = boxier).
# warp(angle) -> Vector is an optional per-point offset.
def Zr(z, rx, ry, cx=0.0, cy=0.0, p=2.0, tilt=0.0):
    """Horizontal ring.  tilt raises the FRONT (-Y) edge by that many metres."""
    return (Vector((cx, cy, z)), Vector((rx, 0, 0)), Vector((0, ry, -tilt)), p)


def Xr(x, ry, rz, cy=0.0, cz=0.0, p=2.0):
    """Ring facing along +X (arms, hands, hip pack)."""
    return (Vector((x, cy, cz)), Vector((0, ry, 0)), Vector((0, 0, rz)), p)


def Yr(y, rx, z0, z1, cx=0.0, p=2.0):
    """Ring facing along -Y (shoes, hood), given as a floor/ceiling pair."""
    return (Vector((cx, y, (z0 + z1) * 0.5)), Vector((rx, 0, 0)),
            Vector((0, 0, (z1 - z0) * 0.5)), p)


def Fr(c, axis, r, r2=None, p=2.0, hint=Vector((0, 0, 1))):
    """Ring perpendicular to an arbitrary axis."""
    axis = axis.normalized()
    if abs(axis.dot(hint)) > 0.95:
        hint = Vector((0, 1, 0))
    u = axis.cross(hint).normalized()
    v = axis.cross(u).normalized()
    if u.cross(v).dot(axis) < 0:
        v = -v
    return (Vector(c), u * r, v * (r2 if r2 is not None else r), p)


def Pr(c, tangent, ru, rv, p=2.0, ref=Vector((0, 0, 1))):
    """Ring perpendicular to a path tangent, for limbs that bend.  With the
    default ref and a limb running along +X this matches Xr: angle 0 is +Y
    (the back of an arm), 90 is up, 180 the front, 270 underneath."""
    tangent = Vector(tangent).normalized()
    u = ref.cross(tangent)
    if u.length < 1e-4:
        u = Vector((0, 1, 0)).cross(tangent)
    u.normalize()
    v = tangent.cross(u).normalized()
    return (Vector(c), u * ru, v * rv, p)


def radial(ring, f):
    """Push each ring point in or out along its own radius by the fraction
    f(angle) - folds, bulges, knuckles."""
    c, u, v, p = ring[:4]
    prev = ring[4] if len(ring) > 4 else None
    e = 2.0 / p

    def fn(t):
        cs, sn = math.cos(t), math.sin(t)
        off = (u * math.copysign(abs(cs) ** e, cs) + v * math.copysign(abs(sn) ** e, sn)) * f(t)
        return off + prev(t) if prev else off
    return (c, u, v, p, fn)


def lump(t, at_deg, width_deg):
    """Soft bump centred on an angle (degrees), 1 at the centre."""
    d = (math.degrees(t) - at_deg + 180.0) % 360.0 - 180.0
    return math.exp(-(d / width_deg) ** 2)


def warp(ring, fn):
    return (ring[0], ring[1], ring[2], ring[3], fn)


def ring_points(ring, n, phase):
    c, u, v, p = ring[:4]
    fn = ring[4] if len(ring) > 4 else None
    e = 2.0 / p
    out = []
    for k in range(n):
        t = TAU * (k + phase) / n
        cs, sn = math.cos(t), math.sin(t)
        pt = (c + u * math.copysign(abs(cs) ** e, cs)
              + v * math.copysign(abs(sn) ** e, sn))
        out.append(pt + fn(t) if fn else pt)
    return out


def sides(n):
    """Scale a base side count by the detail level, keeping it even."""
    return max(4, int(round(n * 2.0 * DETAIL / 2.0)) * 2)


def spline_rings(P, seg, uniform=False):
    """Insert rings between the control rings P (lists of points) so curved
    stretches of the profile are smooth.  Returns (rings, band_index) where
    band_index[j] is the control band that output band j came from."""
    R, n = len(P), len(P[0])
    turn = [0.0] * R
    for i in range(1, R - 1):
        worst = 0.0
        for k in range(n):
            a, b = P[i][k] - P[i - 1][k], P[i + 1][k] - P[i][k]
            if a.length < 1e-7 or b.length < 1e-7:
                continue
            worst = max(worst, math.degrees(a.angle(b)))
        turn[i] = worst
    smooth = [0 < i < R - 1 and turn[i] <= CORNER_DEG for i in range(R)]

    def tangent(i, k):
        a, b = P[i][k] - P[i - 1][k], P[i + 1][k] - P[i][k]
        da, db = a.length, b.length
        if da < 1e-7 or db < 1e-7:
            return (a + b).normalized()
        return (a / da * db + b / db * da) / (da + db)

    out, band = [], []
    for i in range(R - 1):
        out.append(P[i])
        s0, s1 = smooth[i], smooth[i + 1]
        m = 1
        length = max((P[i + 1][k] - P[i][k]).length for k in range(n))
        if uniform:             # cloth: even spacing everywhere, bends or not
            m = max(1, int(math.ceil(length / seg)))
        elif s0 or s1:
            bend = ((turn[i] if s0 else 0.0) + (turn[i + 1] if s1 else 0.0)) * 0.5
            m = max(int(math.ceil(bend / BEND_STEP)), int(math.ceil(length / (seg * 3.0))))
            m = max(1, min(m, int(math.ceil(length / (seg * 0.35))), 10))
        band += [i] * m
        for j in range(1, m):
            t = j / m
            h00 = 2 * t ** 3 - 3 * t ** 2 + 1
            h10 = t ** 3 - 2 * t ** 2 + t
            h01 = -2 * t ** 3 + 3 * t ** 2
            h11 = t ** 3 - t ** 2
            ring = []
            for k in range(n):
                p0, p1 = P[i][k], P[i + 1][k]
                d = p1 - p0
                # a short neighbouring band must not balloon a long one
                dl = d.length
                m0 = m1 = None
                if s0:
                    m0 = tangent(i, k) * min(dl, 2.5 * (p0 - P[i - 1][k]).length)
                if s1:
                    m1 = tangent(i + 1, k) * min(dl, 2.5 * (P[i + 2][k] - p1).length)
                if m0 is None and m1 is None:
                    m0 = m1 = d
                if m0 is None:
                    m0 = d * 1.5 - m1 * 0.5
                if m1 is None:
                    m1 = d * 1.5 - m0 * 0.5
                ring.append(p0 * h00 + m0 * h10 + p1 * h01 + m1 * h11)
            out.append(ring)
    out.append(P[-1])
    return out, band


def lerp_table(tab, x):
    x = min(max(x, 0.0), len(tab) - 1.0)
    i = min(int(x), len(tab) - 2)
    return tab[i] + (tab[i + 1] - tab[i]) * (x - i)


class Island:
    """One rectangular UV island: u runs round the loft, v along its profile.
    W / H are its real size in metres, so the painter can work in real units."""

    def __init__(self, kind, W, H, wrap=False, td=1.0, key=None):
        self.kind, self.W, self.H = kind, max(W, 0.003), max(H, 0.003)
        self.wrap, self.td, self.key = wrap, td, key
        self.bands, self.faces, self.decals = [], [], []
        self.U, self.n, self.phase = [0.0, 1.0], 1, 0.0
        self.ctrl_v, self.ctrl_perim = [0.0, 1.0], [self.W, self.W]
        self.stitch, self.seam_u, self.seam_v, self.stitch_v = False, [], [], []
        self.rect = None
        self.grid = None            # (first vertex index, sides, rings, v of each ring)
        self.loops = None           # (first ring, last ring) as bmesh vertices, while building
        self.extra = {}             # anything else the painter should know

    def u_at(self, angle_deg):
        """u of the ring point at this angle (0 = ring's first axis)."""
        k = (angle_deg / 360.0 * self.n - self.phase) % self.n
        i = int(k)
        return self.U[i] + (self.U[i + 1] - self.U[i]) * (k - i)

    def v_at(self, ci):
        """v at a (fractional) control-ring index."""
        return lerp_table(self.ctrl_v, ci)

    def decal(self, kind, angle, ci, height, **kw):
        """Print something on the island: height in metres, centred at the
        given angle round it and control-ring index along it."""
        self.decals.append(dict(kind=kind, u=self.u_at(angle), v=self.v_at(ci), h=height,
                                perim=lerp_table(self.ctrl_perim, ci), **kw))
        return self

    def weights(self, fn):
        """{vertex index: weight} over this island's grid, fn(v) -> weight."""
        first, n, rings, V = self.grid
        out = {}
        for i in range(rings):
            w = fn(V[i])
            if w > 0.0:
                for k in range(n):
                    out[first + i * n + k] = w
        return out

    def to_json(self):
        return dict(kind=self.kind, W=self.W, H=self.H, wrap=self.wrap, rect=list(self.rect),
                    bands=[list(b) for b in self.bands], U=self.U, stitch=self.stitch,
                    seam_u=self.seam_u, seam_v=self.seam_v, stitch_v=self.stitch_v,
                    decals=self.decals, **self.extra)


class Atlas:
    """Every UV island of one character, packed into one texture."""

    def __init__(self):
        self.islands, self.unique, self._share = [], [], None

    def shared(self, name):
        """Islands made until end_shared() reuse the atlas space of the same
        islands from the previous shared(name) block (hair locks)."""
        self._share = [name, 0]

    def end_shared(self):
        self._share = None

    def island(self, kind, W, H, wrap=False, td=1.0):
        key = None
        if self._share:
            key = "%s:%d" % tuple(self._share)
            self._share[1] += 1
        isl = Island(kind, W, H, wrap, td, key)
        self.islands.append(isl)
        return isl

    def pack(self):
        """Shelf-pack every distinct island at the highest texel density that
        fits.  Returns that density in pixels per metre."""
        owners, uniq = {}, []
        for isl in self.islands:
            if isl.key is not None and isl.key in owners:
                continue
            if isl.key is not None:
                owners[isl.key] = isl
            uniq.append(isl)

        def attempt(d, commit=False):
            sized = sorted(((max(6, int(i.W * d * i.td)), max(6, int(i.H * d * i.td)), i)
                            for i in uniq), key=lambda t: -t[1])
            x = y = shelf = 0
            for w, h, isl in sized:
                bw, bh = w + PAD * 2, h + PAD * 2
                if bw > ATLAS:
                    return False
                if x + bw > ATLAS:
                    x, y, shelf = 0, y + shelf, 0
                if y + bh > ATLAS:
                    return False
                if commit:
                    isl.rect = (x + PAD, y + PAD, w, h)
                x += bw
                shelf = max(shelf, bh)
            return True

        lo, hi = 50.0, 20000.0
        for _ in range(40):
            mid = (lo + hi) * 0.5
            if attempt(mid):
                lo = mid
            else:
                hi = mid
        attempt(lo, True)
        for isl in self.islands:
            if isl.rect is None:
                isl.rect = owners[isl.key].rect
        self.unique = uniq
        return lo


class Builder:
    """Accumulates the geometry of one part of a character.
    free = a slot name: the part is clay that will be merged, smoothed and
    unwrapped automatically later, so its lofts get no UV islands of their
    own - reserve() books one block of atlas for the whole part instead."""

    def __init__(self, atlas, name, free=None):
        self.atlas, self.name, self.free = atlas, name, free
        self.bm = bmesh.new()
        self.islands = []
        self.free_island = None
        self.head = self.mirror = False
        self.attach = None
        self.cloth_island = None
        self.lining = None
        self.legs = None            # [(island, mirrored)] of trouser legs, for add_lining

    def shared(self, name):
        self.atlas.shared(name)

    def end_shared(self):
        self.atlas.end_shared()

    def _island(self, kind, W, H, wrap=False, td=1.0):
        if self.free:
            return Island(kind, W, H, wrap, td)
        isl = self.atlas.island(kind, W, H, wrap, td)
        self.islands.append(isl)
        return isl

    def reserve(self, td=1.0):
        area = sum(f.calc_area() for f in self.bm.faces)
        side = math.sqrt(area / 0.45)
        self.free_island = self.atlas.island("free", side, side, td=td)
        self.free_island.bands = [(0.0, 1.0, self.free, None)]

    def scale(self, pivot, k):
        for v in self.bm.verts:
            v.co = pivot + (v.co - pivot) * k

    def _face(self, verts, isl, uvs, flip=False):
        if flip:
            verts, uvs = verts[::-1], uvs[::-1]
        try:
            f = self.bm.faces.new(verts)
        except ValueError:
            return
        f.smooth = True
        isl.faces.append((f, uvs))

    def _cap(self, loop, pts, slot, flip, reverse, td):
        n = len(loop)
        perim = sum((pts[(k + 1) % n] - pts[k]).length for k in range(n))
        size = perim / PI
        isl = self._island("cap", size, size, td=td * (0.3 if slot == "Inside" else 1.0))
        isl.bands = [(0.0, 1.0, slot, None)]
        uvs = [(0.5 + 0.5 * math.cos(TAU * k / n), 0.5 + 0.5 * math.sin(TAU * k / n))
               for k in range(n)]
        if reverse:
            loop, uvs = loop[::-1], uvs[::-1]
        self._face(loop, isl, uvs, flip)

    def loft(self, rings, n, mats, cap0=None, cap1=None, xf=None, phase=0.5,
             seg=None, exact=False, spline=True, style=None, td=1.0,
             stitch=False, seam_angles=(), seam_ci=(), stitch_ci=(), mesh=None,
             points=False, verts0=None, verts1=None, seam_idx=()):
        """Skin a stack of control rings, splining extra rings into the bends.
        Trace the profile so that travelling along (u x v) is 'outside' -
        going up an outer wall and back down an inner wall faces both right.
        mats: one slot name, or one per band between control rings.
        exact: use n sides as given.  spline=False: add no rings.
        style: painter fabric override for the whole island (e.g. "zip").
        stitch: sew a seam wherever the material changes, plus at seam_angles
        (degrees round the ring), seam_ci and stitch_ci (control-ring indices;
        stitch_ci is a lone row of stitches with no seam).
        mesh: make an even grid of quads about this many metres across, for
        parts that are going to be simulated as cloth.
        points: the rings are plain lists of points (all the same length) rather
        than ring tuples - for shapes a superellipse cannot describe.
        verts0 / verts1: existing vertices to use for the first / last ring (None
        entries are created), which is how two lofts are sewn into one surface.
        seam_idx: like seam_angles, but by position round an explicit ring.
        Returns the Island, for placing decals."""
        xf = xf or Matrix.Identity(4)
        flip = xf.to_3x3().determinant() < 0
        if isinstance(mats, str):
            mats = [mats] * (len(rings) - 1)
        if points:
            n = len(rings[0])
            P = [[xf @ Vector(p) for p in r] for r in rings]
        else:
            if mesh:
                per = 0.0
                for r in rings:
                    q = ring_points(r, 48, 0.0)
                    per = max(per, sum((q[(k + 1) % 48] - q[k]).length for k in range(48)))
                n = max(8, int(round(per / mesh / 2.0)) * 2)
            elif not exact:
                n = sides(n)
            P = [[xf @ p for p in ring_points(r, n, phase)] for r in rings]
        nctrl = len(P)
        band = list(range(nctrl - 1))
        if mesh:
            P, band = spline_rings(P, mesh, uniform=True)
        elif spline and nctrl >= 3:
            P, band = spline_rings(P, seg or SEG)
        ctrl = [band.index(i) for i in range(nctrl - 1)] + [len(P) - 1]

        # real-world size: distance along the profile, and round each ring
        L = [0.0]
        for i in range(1, len(P)):
            L.append(L[-1] + sum((P[i][k] - P[i - 1][k]).length for k in range(n)) / n)
        H = max(L[-1], 1e-6)
        perims, acc, cnt = [], [0.0] * (n + 1), 0
        for ring in P:
            edges = [(ring[(k + 1) % n] - ring[k]).length for k in range(n)]
            per = sum(edges)
            perims.append(per)
            if per > 1e-6:
                cum = 0.0
                for k in range(n):
                    cum += edges[k]
                    acc[k + 1] += cum / per
                cnt += 1
        U = [a / max(cnt, 1) for a in acc]
        V = [l / H for l in L]

        isl = self._island("loft", (sum(perims) / len(perims) + max(perims)) * 0.5, H,
                           wrap=True, td=td)
        isl.U, isl.n, isl.phase = U, n, phase
        isl.ctrl_v = [V[j] for j in ctrl]
        isl.ctrl_perim = [perims[j] for j in ctrl]
        isl.bands = [(isl.ctrl_v[i], isl.ctrl_v[i + 1], mats[i], style)
                     for i in range(nctrl - 1)]
        isl.stitch = stitch
        isl.seam_u = [isl.u_at(a) for a in seam_angles]
        isl.seam_v = [isl.v_at(c) for c in seam_ci]
        isl.stitch_v = [isl.v_at(c) for c in stitch_ci]
        isl.seam_u += [U[i] for i in seam_idx]
        isl.grid = (len(self.bm.verts), n, len(P), V)

        loops = []
        for i, ring in enumerate(P):
            given = verts0 if i == 0 else (verts1 if i == len(P) - 1 else None)
            loops.append([given[k] if given and given[k] is not None else self.bm.verts.new(p)
                          for k, p in enumerate(ring)])
        isl.loops = (loops[0], loops[-1])
        for i in range(len(loops) - 1):
            a, b = loops[i], loops[i + 1]
            for k in range(n):
                k2 = (k + 1) % n
                self._face([a[k], a[k2], b[k2], b[k]], isl,
                           [(U[k], V[i]), (U[k + 1], V[i]), (U[k + 1], V[i + 1]), (U[k], V[i + 1])],
                           flip)
        if cap0:
            self._cap(loops[0], P[0], cap0, flip, True, td)
        if cap1:
            self._cap(loops[-1], P[-1], cap1, flip, False, td)
        return isl

    def box(self, c, sx, sy, sz, mat, xf=None, round=0.006, td=1.0):
        """Box with softened edges and corners."""
        c = Vector(c)
        ch = min(round, 0.3 * min(sx, sy, sz))
        a, b = sx * 0.5, sy * 0.5
        z0, z1 = c.z - sz * 0.5, c.z + sz * 0.5
        return self.loft([Zr(z0, a - ch, b - ch, c.x, c.y, 6.0), Zr(z0 + ch, a, b, c.x, c.y, 6.0),
                          Zr(z1 - ch, a, b, c.x, c.y, 6.0), Zr(z1, a - ch, b - ch, c.x, c.y, 6.0)],
                         16, mat, cap0=mat, cap1=mat, xf=xf, exact=True, spline=False, td=td)

    def tube(self, p0, p1, r0, r1, n, mat, xf=None, mid=None, p=2.0, flat=1.0,
             dome=True):
        """Tube from p0 to p1 with rounded ends.  mid = optional (t, radius)."""
        p0, p1 = Vector(p0), Vector(p1)
        ax = p1 - p0
        e = ax.normalized()
        rings = []
        if dome:
            rings.append(Fr(p0 - e * r0 * 0.45, ax, r0 * 0.55, r0 * 0.55 * flat, p))
        rings.append(Fr(p0, ax, r0, r0 * flat, p))
        if mid:
            rings.append(Fr(p0.lerp(p1, mid[0]), ax, mid[1], mid[1] * flat, p))
        rings.append(Fr(p1, ax, r1, r1 * flat, p))
        if dome:
            rings.append(Fr(p1 + e * r1 * 0.45, ax, r1 * 0.55, r1 * 0.55 * flat, p))
        return self.loft(rings, n, mat, cap0=mat, cap1=mat, xf=xf, seg=SEG * 0.4)

    def ribbon(self, path, width, thick, mat, xf=None, style=None, td=1.0):
        """Flat strap following (point, outward normal) pairs.  Its first UV
        face (u from U[0] to U[1]) is the outward side."""
        rings = []
        for i, (pt, nrm) in enumerate(path):
            a = path[max(i - 1, 0)][0]
            b = path[min(i + 1, len(path) - 1)][0]
            t = (b - a).normalized()
            nrm = (nrm - t * nrm.dot(t)).normalized()
            u = t.cross(nrm).normalized()
            if u.cross(nrm).dot(t) < 0:
                u = -u
            rings.append((pt + nrm * (thick * 0.5), u * (width * 0.5 * SQ2),
                          nrm * (thick * 0.5 * SQ2), 2.0))
        return self.loft(rings, 4, mat, cap0=mat, cap1=mat, xf=xf, exact=True,
                         seg=SEG * 0.5, style=style, td=td)

    def plate(self, c, right, up, slot, td=1.0):
        """A flat printed card: right/up are half-extent vectors as seen by
        someone looking at its face."""
        c, right, up = Vector(c), Vector(right), Vector(up)
        isl = self._island("plate", right.length * 2, up.length * 2, td=td)
        isl.bands = [(0.0, 1.0, slot, None)]
        vs = [self.bm.verts.new(c + right * sx + up * sy)
              for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        self._face(vs, isl, [(0, 0), (1, 0), (1, 1), (0, 1)])
        return isl

    def arc_slab(self, z0, z1, rx, ry, cy, a0, a1, n, thick, mat, lens=0.0):
        """Curved plate wrapped round the head between two angles (degrees,
        -90 = straight ahead).  lens > 0 rounds the outline off toward both
        ends (superellipse exponent), for sunglass lenses."""
        n = max(2, int(round(n * 2 * DETAIL)))
        zc, zh = (z0 + z1) * 0.5, (z1 - z0) * 0.5
        arc = math.radians(abs(a1 - a0)) * (rx + ry) * 0.5
        isl = self._island("slab", arc, z1 - z0)
        isl.bands = [(0.0, 1.0, mat, None)]
        cols = []
        for k in range(n + 1):
            f = k / n
            t = math.radians(a0 + (a1 - a0) * f)
            cs, sn = math.cos(t), math.sin(t)
            h = zh
            if lens:
                h = zh * max(0.10, (1.0 - abs(2 * f - 1) ** lens) ** (1.0 / lens))
            col = []
            for rr in (0.0, thick):
                for z in (zc - h, zc + h):
                    col.append(self.bm.verts.new(
                        Vector(((rx + rr) * cs, cy + (ry + rr) * sn, z))))
            cols.append(col)            # inner-low, inner-high, outer-low, outer-high
        for k in range(n):
            a, b = cols[k], cols[k + 1]
            f0, f1 = k / n, (k + 1) / n
            wall = [(f0, 0.1), (f1, 0.1), (f1, 0.9), (f0, 0.9)]
            self._face([a[2], b[2], b[3], a[3]], isl, wall)                       # outer
            self._face([a[1], b[1], b[0], a[0]], isl, [wall[3], wall[2], wall[1], wall[0]])
            self._face([a[3], b[3], b[1], a[1]], isl,
                       [(f0, 0.9), (f1, 0.9), (f1, 1.0), (f0, 1.0)])              # top
            self._face([a[0], b[0], b[2], a[2]], isl,
                       [(f0, 0.0), (f1, 0.0), (f1, 0.1), (f0, 0.1)])              # bottom
        end = [(0.0, 0.1), (0.02, 0.1), (0.02, 0.9), (0.0, 0.9)]
        self._face([cols[0][0], cols[0][2], cols[0][3], cols[0][1]], isl, end)
        self._face([cols[-1][1], cols[-1][3], cols[-1][2], cols[-1][0]], isl, end)
        return isl

    def to_object(self, prefix):
        """Turn the part into a mesh object.  The atlas must be packed."""
        uv = self.bm.loops.layers.uv.new("UVMap")
        for isl in self.islands:
            x, y, w, h = isl.rect
            for f, uvs in isl.faces:
                if f.is_valid:
                    for loop, (u, v) in zip(f.loops, uvs):
                        loop[uv].uv = ((x + u * w) / ATLAS, (y + v * h) / ATLAS)
        self.bm.normal_update()
        limit = math.radians(SHARP_DEG)
        for e in self.bm.edges:
            if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > limit:
                e.smooth = False
        me = D.meshes.new(prefix + self.name)
        self.bm.to_mesh(me)
        self.bm.free()
        ob = D.objects.new(prefix + self.name, me)
        C.scene.collection.objects.link(ob)
        return ob


# ----------------------------------------------------------- mesh processing
def only(ob):
    for o in C.view_layer.objects:
        o.select_set(False)
    ob.select_set(True)
    C.view_layer.objects.active = ob


def bake_modifiers(ob):
    """Replace the object's mesh with the result of its modifier stack."""
    dg = C.evaluated_depsgraph_get()
    me = D.meshes.new_from_object(ob.evaluated_get(dg))
    old = ob.data
    ob.modifiers.clear()
    ob.data = me
    D.meshes.remove(old)


def tri_count(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


def organic(ob, isl, voxel, smooth, target, quads=False):
    """The 'sculpting' step for flesh: fuse a pile of overlapping clay shapes
    into one watertight surface (voxel remesh), relax it so the joins melt
    into each other, thin it back down to a game budget, then unwrap it into
    the block of atlas reserved for it.
    quads: rebuild the surface as an even grid of quads (QuadriFlow) instead
    of collapsing triangles.  Slower, but it shades smoothly and bends
    predictably, which is what hands need."""
    m = ob.modifiers.new("Remesh", "REMESH")
    m.mode, m.voxel_size, m.adaptivity, m.use_smooth_shade = "VOXEL", voxel, 0.0, True
    bake_modifiers(ob)
    m = ob.modifiers.new("Smooth", "SMOOTH")
    m.factor, m.iterations = 0.5, smooth
    bake_modifiers(ob)
    done = False
    if quads:
        only(ob)
        try:
            res = bpy.ops.object.quadriflow_remesh(
                mode="FACES", target_faces=target // 2, use_mesh_symmetry=False,
                use_preserve_sharp=False, use_preserve_boundary=False, smooth_normals=True)
            done = "FINISHED" in res and tri_count(ob) > target // 4
        except Exception as ex:
            print("  quad remesh failed:", ex)
        if done:        # one light pass takes out the last of the stair-stepping
            m = ob.modifiers.new("Smooth", "SMOOTH")
            m.factor, m.iterations = 0.5, 2
            bake_modifiers(ob)
    if not done:
        n = tri_count(ob)
        if n > target:
            m = ob.modifiers.new("Decimate", "DECIMATE")
            m.ratio = target / n
            bake_modifiers(ob)
    only(ob)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.012)
    bpy.ops.object.mode_set(mode="OBJECT")
    me = ob.data
    layer = me.uv_layers.active
    layer.name = "UVMap"
    x, y, w, h = isl.rect
    for l in layer.data:
        u, v = l.uv
        l.uv = ((x + u * w) / ATLAS, (y + v * h) / ATLAS)
    for p in me.polygons:
        p.use_smooth = True


def add_lining(ob, isl, swatch, upto, inset=0.003, flip=False):
    """Give an open tube an inside: a copy of its lower rings, turned to face
    inward and set a few millimetres in, joined to the hem.  Game engines do
    not draw the back of a surface, so without this you would see straight
    through a trouser leg from below."""
    first, n, rings, V = isl.grid
    last = max(i for i in range(rings) if V[i] <= upto)
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.normal_update()
    uv = bm.loops.layers.uv.verify()
    x, y, w, h = swatch.rect
    cu, cv = (x + w * 0.5) / ATLAS, (y + h * 0.5) / ATLAS
    outer = [[bm.verts[first + i * n + k] for k in range(n)] for i in range(last + 1)]
    inner = [[bm.verts.new(v.co - v.normal * inset) for v in ring] for ring in outer]

    def face(vs):
        if flip:
            vs = vs[::-1]
        try:
            f = bm.faces.new(vs)
        except ValueError:
            return
        f.smooth = True
        for l in f.loops:
            l[uv].uv = (cu, cv)
    for i in range(last):
        a, b = inner[i], inner[i + 1]
        for k in range(n):
            k2 = (k + 1) % n
            face([a[k], b[k], b[k2], a[k2]])
    for k in range(n):                      # turn-up at the hem
        k2 = (k + 1) % n
        face([outer[0][k2], outer[0][k], inner[0][k], inner[0][k2]])
    bm.to_mesh(me)
    bm.free()


def mirror_copy(ob, name):
    """The other side of the body: same mesh and UVs, flipped across X."""
    me = ob.data.copy()
    for v in me.vertices:
        v.co.x = -v.co.x
    me.flip_normals()
    o = D.objects.new(name, me)
    C.scene.collection.objects.link(o)
    return o


class Binder:
    """Remembers where things sit on a surface before it is simulated, so
    they can be put back on it afterwards."""

    def __init__(self, ob):
        me = ob.data
        me.calc_loop_triangles()
        self.ob = ob
        self.rest = [v.co.copy() for v in me.vertices]
        self.tris = [tuple(t.vertices) for t in me.loop_triangles]
        self.bvh = BVHTree.FromPolygons(self.rest, self.tris)

    def _hit(self, p):
        loc, nrm, idx, dist = self.bvh.find_nearest(p)
        return self.tris[idx]

    def soft(self, ob):
        """Move every vertex of ob with the patch of surface nearest to it."""
        now = [v.co.copy() for v in self.ob.data.vertices]
        for v in ob.data.vertices:
            tri = self._hit(v.co)
            a, b, c = (self.rest[i] for i in tri)
            n = (b - a).cross(c - a)
            if n.length < 1e-12:
                continue
            m = Matrix((b - a, c - a, n.normalized())).transposed()
            try:
                q = m.inverted() @ (v.co - a)
            except ValueError:
                continue
            a2, b2, c2 = (now[i] for i in tri)
            n2 = (b2 - a2).cross(c2 - a2)
            if n2.length < 1e-12:
                continue
            v.co = a2 + (b2 - a2) * q.x + (c2 - a2) * q.y + n2.normalized() * q.z

    def rigid(self, ob, anchor):
        """Carry ob along, without bending it, with the surface under anchor."""
        now = [v.co.copy() for v in self.ob.data.vertices]
        anchor = Vector(anchor)
        tri = self._hit(anchor)

        def frame(co):
            a, b, c = (co[i] for i in tri)
            e1 = (b - a).normalized()
            n = (b - a).cross(c - a).normalized()
            return a, Matrix((e1, n.cross(e1), n)).transposed()
        a, f = frame(self.rest)
        a2, f2 = frame(now)
        rot = f2 @ f.transposed()
        for v in ob.data.vertices:
            v.co = a2 + rot @ (v.co - a)


def bake_position(ob, path, rect):
    """Save, for one island, the 3D position of every texel (as a .npy the
    painter reads).  It lets skin detail be painted by anatomy - 'this texel
    is on the back of the second knuckle' - even though the hand's UV layout
    is automatic."""
    sc = C.scene
    prev = sc.render.engine
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 1
    img = D.images.new(ob.name + "_Pos", AO_SIZE, AO_SIZE, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    mat = D.materials.new("PosBake")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    add = nt.nodes.new("ShaderNodeVectorMath")
    add.operation = "ADD"
    add.inputs[1].default_value = (2.0, 2.0, 2.0)       # keep every component positive
    em = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(geo.outputs["Position"], add.inputs[0])
    nt.links.new(add.outputs["Vector"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    node = nt.nodes.new("ShaderNodeTexImage")
    node.image = img
    nt.nodes.active = node
    ob.data.materials.clear()
    ob.data.materials.append(mat)
    only(ob)
    bpy.ops.object.bake(type="EMIT", margin=2, use_clear=True)
    arr = np.empty(AO_SIZE * AO_SIZE * 4, np.float32)
    img.pixels.foreach_get(arr)
    arr = arr.reshape(AO_SIZE, AO_SIZE, 4)
    k = AO_SIZE / ATLAS
    x, y, w, h = rect
    x0, x1 = int((x - PAD) * k), int(math.ceil((x + w + PAD) * k))
    y0, y1 = int((y - PAD) * k), int(math.ceil((y + h + PAD) * k))
    np.save(path, arr[max(y0, 0):y1, max(x0, 0):x1, :3])
    ob.data.materials.clear()
    D.materials.remove(mat)
    D.images.remove(img)
    sc.render.engine = prev


CLOTH_CACHE = {}


def simulate(ob, key, weights, colliders, grow, bend, pressure, frames, mass=0.12):
    """Let a garment fall into place as real cloth.  weights pins vertices
    ({index: 0..1}); grow cuts the cloth that fraction too big for its seams,
    which is what makes it buckle into folds.  The settled shape is reused for
    the other characters (key), since they wear the same garment."""
    me = ob.data
    if key in CLOTH_CACHE and len(CLOTH_CACHE[key]) == len(me.vertices):
        for v, co in zip(me.vertices, CLOTH_CACHE[key]):
            v.co = co
        me.update()
        return
    sc = C.scene
    sc.frame_set(1)
    vg = ob.vertex_groups.new(name="pin")
    for i, w in weights.items():
        vg.add([i], w, "REPLACE")
    coll = D.collections.new("Colliders")
    sc.collection.children.link(coll)
    for c in colliders:
        if not any(m.type == "COLLISION" for m in c.modifiers):
            c.modifiers.new("Collision", "COLLISION")
        c.collision.thickness_outer = 0.003
        c.collision.cloth_friction = 12.0
        coll.objects.link(c)
    mod = ob.modifiers.new("Cloth", "CLOTH")
    st = mod.settings
    st.quality = 10
    st.mass = mass
    st.tension_stiffness = st.compression_stiffness = 20.0
    st.shear_stiffness = 8.0
    st.bending_stiffness = bend
    st.tension_damping = st.compression_damping = st.shear_damping = 8.0
    st.bending_damping = 0.6
    st.air_damping = 3.0
    st.shrink_min = -grow
    st.vertex_group_mass = "pin"
    if pressure:
        st.use_pressure = True
        st.uniform_pressure_force = pressure
    cs = mod.collision_settings
    cs.use_collision = True
    cs.distance_min = 0.004
    cs.collision_quality = 4
    cs.collection = coll
    cs.use_self_collision = True
    cs.self_distance_min = 0.004
    mod.point_cache.frame_start = 1
    mod.point_cache.frame_end = frames
    t0 = time.time()
    for f in range(1, frames + 1):
        sc.frame_set(f)
    dg = C.evaluated_depsgraph_get()
    cos = [v.co.copy() for v in ob.evaluated_get(dg).data.vertices]
    ob.modifiers.remove(mod)
    ob.vertex_groups.remove(vg)
    for c in colliders:
        coll.objects.unlink(c)
    D.collections.remove(coll)
    sc.frame_set(1)
    bad = any(not all(math.isfinite(x) for x in co) or co.length > 5.0 for co in cos)
    if bad or len(cos) != len(me.vertices):
        print("  cloth %s blew up - keeping the modelled shape" % key)
        return
    for v, co in zip(me.vertices, cos):
        v.co = co
    me.update()
    CLOTH_CACHE[key] = cos
    print("  cloth %-10s %5d verts  %.1f s" % (key, len(cos), time.time() - t0))


def bake_ao(obs, path):
    """Bake contact shadows (ambient occlusion) into an image in the
    character's own UV layout; the painter folds it into the textures.
    obs: every mesh of the character (they share the layout)."""
    ob = obs[0]
    sc = C.scene
    prev = sc.render.engine
    sc.render.engine = "CYCLES"
    sc.cycles.samples = AO_SAMPLES
    img = D.images.new(ob.name + "_AO", AO_SIZE, AO_SIZE, alpha=False)
    img.generated_color = (1.0, 1.0, 1.0, 1.0)
    img.colorspace_settings.name = "Non-Color"
    mat = D.materials.new("AOBake")
    mat.use_nodes = True
    node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = img
    mat.node_tree.nodes.active = node
    for o in obs:
        o.data.materials.clear()
        o.data.materials.append(mat)
    only(ob)
    for o in obs:
        o.select_set(True)
    t0 = time.time()
    bpy.ops.object.bake(type="AO", margin=3, use_clear=False)
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    for o in obs:
        o.data.materials.clear()
    D.materials.remove(mat)
    D.images.remove(img)
    sc.render.engine = prev
    print("  occlusion bake %.1f s" % (time.time() - t0))


# ------------------------------------------------------------ the character
# Jacket control profile, bottom to top: (z, rx, ry, p, cy).  Used both for
# the loft and for sticking the zip / lanyard / straps to the surface.  cy
# leans the belly forward and rounds the upper back, so the torso is not a
# symmetrical drum.
JACKET = [
    (0.895, 0.186, 0.136, 2.3, 0.000),     # elastic hem
    (0.955, 0.190, 0.140, 2.3, 0.000),
    (0.978, 0.228, 0.172, 2.4, -0.006),    # shell blouses out over the hem
    (1.030, 0.231, 0.172, 2.4, -0.007),
    (1.100, 0.232, 0.168, 2.4, -0.006),
    (1.255, 0.226, 0.156, 2.4, -0.003),
    (1.285, 0.224, 0.154, 2.4, -0.002),    # reflective chest stripe sits in this band
    (1.380, 0.216, 0.146, 2.4, 0.004),
    (1.425, 0.206, 0.138, 2.3, 0.006),
    (1.458, 0.172, 0.124, 2.1, 0.004),
    (1.482, 0.118, 0.120, 2.0, 0.000),     # collar base
    (1.515, 0.112, 0.120, 2.0, -0.003),
]
JACKET_MATS = ["JacketTrim", "Jacket", "Jacket", "Jacket", "Jacket", "Reflective",
               "JacketYoke", "JacketYoke", "JacketYoke", "JacketYoke", "Jacket"]
COLLAR_TOP, COLLAR_TILT = 1.590, 0.014
COLLAR_RX, COLLAR_RY = 0.110, 0.122
HEAD_CY = -0.006
HEAD_SCALE = 1.06                   # head + headwear are built life-size, then enlarged a touch
HEAD_PIVOT_Z = 1.500
HAND_SCALE = 1.00
SHOE_SCALE = 1.05

SHOULDER = Vector((0.190, 0.0, 1.400))
UPPER_ARM, FOREARM = 0.270, 0.250   # shoulder -> elbow -> wrist
# the elastic cuff: (distance from the elbow, front-back radius, up-down radius)
CUFF = ((0.219, 0.040, 0.035), (0.234, 0.0345, 0.0285), (0.249, 0.0355, 0.0295))
LEG_X = 0.100

# skull control profile: (z, rx, ry, cy offset)
HEAD_RINGS = [(1.498, 0.030, 0.034, -0.008), (1.512, 0.058, 0.068, -0.004),
              (1.540, 0.076, 0.088, 0.0), (1.580, 0.089, 0.101, 0.0),
              (1.635, 0.095, 0.108, 0.0), (1.690, 0.093, 0.105, 0.0),
              (1.730, 0.072, 0.082, 0.0), (1.746, 0.040, 0.046, 0.0)]


def jacket_at(z):
    for (z0, rx0, ry0, p0, c0), (z1, rx1, ry1, p1, c1) in zip(JACKET, JACKET[1:]):
        if z0 <= z <= z1:
            t = (z - z0) / (z1 - z0)
            return (rx0 + (rx1 - rx0) * t, ry0 + (ry1 - ry0) * t,
                    p0 + (p1 - p0) * t, (ry1 - ry0) / (z1 - z0), c0 + (c1 - c0) * t)
    z0, rx, ry, p, c = JACKET[-1] if z > JACKET[-1][0] else JACKET[0]
    return rx, ry, p, 0.0, c


def gather(z, t):
    """How far the shell is bunched in/out (fraction of its radius) where the
    elastic hem gathers it.  Fades out up the body and across the zip."""
    a = 0.026 * max(0.0, 1.0 - abs(z - 0.985) / 0.090) if z > 0.96 else 0.0
    if a <= 0.0:
        return 0.0
    front = math.exp(-((math.sin(t) + 1.0) / 0.10) ** 2)
    return a * (math.sin(11 * t) + 0.5 * math.sin(17 * t + 1.3)) * (1.0 - front)


def chest_point(x, z, lift=0.0):
    """Point on the FRONT of the jacket at (x, z) plus its outward normal."""
    rx, ry, p, slope, cy = jacket_at(z)
    f = max(1.0 - abs(x / rx) ** p, 1e-4)
    y = -ry * f ** (1.0 / p)
    y *= 1.0 + gather(z, math.atan2(y, x))
    n = Vector((math.copysign(abs(x / rx) ** (p - 1) / rx, x) if x else 0.0,
                -abs(y / ry) ** (p - 1) / ry, 0.0)).normalized()
    n = (n + Vector((0, 0, -slope))).normalized()
    return Vector((x, y + cy, z)) + n * lift, n


def skull(theta_deg, z, lift=0.0):
    """Point on the side of the head at an angle round it (-90 = face, 90 =
    back) and a height, plus the outward normal there."""
    z = min(max(z, HEAD_RINGS[0][0]), HEAD_RINGS[-1][0])
    rx, ry, dc = HEAD_RINGS[-1][1:]
    for (z0, a0, b0, c0), (z1, a1, b1, c1) in zip(HEAD_RINGS, HEAD_RINGS[1:]):
        if z0 <= z <= z1:
            t = (z - z0) / (z1 - z0)
            rx, ry, dc = a0 + (a1 - a0) * t, b0 + (b1 - b0) * t, c0 + (c1 - c0) * t
            break
    t = math.radians(theta_deg)
    n = Vector((math.cos(t) / rx, math.sin(t) / ry, 0.0)).normalized()
    return Vector((rx * math.cos(t), HEAD_CY + dc + ry * math.sin(t), z)) + n * lift, n


DOME_C = Vector((0.0, HEAD_CY, 1.640))


def dome(d, lift=0.0):
    """Point on the top of the head in direction d from its centre."""
    a, b, c = 0.0955, 0.108, 0.106
    n = Vector((d.x / a, d.y / b, d.z / c)).normalized()
    return DOME_C + Vector((d.x * a, d.y * b, d.z * c)) + n * lift, n


def side_xf(side):
    return Matrix.Scale(-1, 4, (1, 0, 0)) if side < 0 else Matrix.Identity(4)


def frame_xf(origin, x, y, z, scale=1.0):
    """4x4 that maps local axes onto the given world axes at origin."""
    m = Matrix((x, y, z)).transposed().to_4x4()
    return Matrix.Translation(origin) @ m @ Matrix.Scale(scale, 4)


def arm_axes():
    """Shoulder, elbow, wrist and the two bone directions of the LEFT arm."""
    d1 = Vector((math.cos(ARM_DOWN), 0.0, -math.sin(ARM_DOWN)))
    up1 = Vector((math.sin(ARM_DOWN), 0.0, math.cos(ARM_DOWN)))
    d2 = Matrix.Rotation(-ELBOW_BEND, 3, up1) @ d1
    S = SHOULDER + Vector((0, 0, -0.006))
    E = S + d1 * UPPER_ARM
    return S, E, E + d2 * FOREARM, d1, d2


class Character:
    """The parts of one tourist, all drawing from one atlas."""

    def __init__(self, pal, index):
        self.pal, self.index = pal, index
        self.atlas = Atlas()
        self.parts = {}
        self.rnd = random.Random(index * 977 + 5)

    def part(self, name, free=None, head=False, mirror=False, attach=None):
        """head: scaled with the head.  mirror: built for the left side only
        and copied across.  attach: ("soft" | "rigid", target part[, anchor])
        - follows that part when it is simulated as cloth."""
        if name not in self.parts:
            b = Builder(self.atlas, name, free)
            b.head, b.mirror, b.attach = head, mirror, attach
            self.parts[name] = b
        return self.parts[name]


def build_torso(ch):
    b = ch.part("jacket")
    rings = [radial(Zr(z, rx, ry, cy=cy, p=p), lambda t, z=z: gather(z, t))
             for z, rx, ry, p, cy in JACKET]

    def rim(t):             # the collar's top edge is cloth, not a machined ring
        return Vector((0, 0, 0.004 * math.sin(2 * t + 0.6) + 0.003 * math.sin(3 * t)))
    # funnel collar zipped right up over the chin, then back down inside
    rings += [radial(Zr(1.540, 0.1115, 0.1205, cy=HEAD_CY, tilt=0.004),
                     lambda t: 0.014 * math.sin(3 * t + 1.0)),
              radial(Zr(1.566, 0.1105, 0.1212, cy=HEAD_CY, tilt=0.009),
                     lambda t: 0.014 * math.sin(4 * t)),
              warp(Zr(COLLAR_TOP, COLLAR_RX, COLLAR_RY, cy=HEAD_CY, tilt=COLLAR_TILT), rim),
              warp(Zr(COLLAR_TOP, COLLAR_RX - 0.011, COLLAR_RY - 0.011, cy=HEAD_CY,
                      tilt=COLLAR_TILT), rim),
              Zr(1.530, 0.092, 0.102, cy=HEAD_CY)]
    body = b.loft(rings, 16, JACKET_MATS + ["Jacket"] * 3 + ["JacketTrim", "Inside"], cap0="Inside",
                  stitch=True, seam_angles=(0, 180), mesh=CLOTH_MESH)
    b.cloth_island = body
    # the sportswear label: big across the shoulders, small on the left chest
    body.decal("brand_stack", 90, 6.84, 0.090, text=BRAND, color="Jacket")
    body.decal("brand", -57, 6.63, 0.017, text=BRAND, color="Jacket")

    s = ch.part("jacket_soft", attach=("soft", "jacket"))
    # zip: a narrow strip up the centre front, with a pull tab under the nose
    path = [chest_point(0.0, z, 0.001) for z in
            (0.900, 0.955, 0.978, 1.03, 1.10, 1.255, 1.285, 1.38, 1.425, 1.458, 1.482, 1.515)]
    top = Vector((0.0, HEAD_CY - COLLAR_RY - 0.001, COLLAR_TOP + COLLAR_TILT - 0.004))
    path.append((top, Vector((0, -1, 0))))
    s.ribbon(path, 0.018, 0.005, "Zipper", style="zip", td=1.5)
    s.box(top + Vector((0, -0.006, -0.022)), 0.012, 0.005, 0.028, "Zipper", round=0.002)
    # slanted hand-pocket welts
    for sd in (-1, 1):
        path = [chest_point(sd * x, z, 0.004) for x, z in
                ((0.085, 1.020), (0.108, 1.065), (0.128, 1.110), (0.145, 1.150))]
        s.ribbon(path if sd > 0 else path[::-1], 0.014, 0.004, "JacketTrim")


def build_ear(b, side):
    """A simple but ear-shaped ear: a shallow dish with a rolled rim (helix),
    a hollow (concha), a fuller lobe, and the small flap in front (tragus).
    The dish faces out and slightly forward, so its back edge stands off the
    head the way a real ear does."""
    cy = HEAD_CY
    axis = Vector((1.0, -0.34, 0.0)).normalized()          # the way the dish faces
    back = Vector((0, 0, 1)).cross(axis).normalized()      # toward the back of the head
    up = Vector((0, 0, 1))
    c0 = Vector((0.086, cy + 0.020, 1.630))

    def ring(out, r_back, r_up, lift=0.0, slide=0.0):
        ctr = c0 + axis * out + up * lift + back * slide
        r = (ctr, back * r_back, up * r_up, 2.0)
        return radial(r, lambda t: 0.10 * math.sin(t))     # egg outline, wider at the top

    b.loft([ring(-0.010, 0.0085, 0.0190),                  # root, inside the head
            ring(0.0050, 0.0150, 0.0285),
            ring(0.0100, 0.0168, 0.0308),                  # outside of the rim
            ring(0.0122, 0.0156, 0.0296),                  # crest of the rim
            ring(0.0110, 0.0128, 0.0262, 0.0015),          # inside of the rim
            ring(0.0068, 0.0108, 0.0220, 0.0035),          # wall of the hollow
            ring(0.0042, 0.0070, 0.0140, 0.0055, -0.0015)],  # floor (high, so the lobe is full)
           10, "Skin", cap0="Skin", cap1="Skin", xf=side_xf(side), phase=0.0, seg=SEG * 0.25)
    t0 = c0 + back * -0.0125 + axis * 0.004 + up * -0.001  # tragus
    b.tube(t0, t0 + axis * 0.0045 + back * 0.004, 0.0052, 0.0040, 4, "Skin",
           xf=side_xf(side))


def build_head(ch):
    cy = HEAD_CY
    b = ch.part("head", free="Skin", head=True)
    b.loft([Zr(1.440, 0.050, 0.052, cy=cy + 0.01), Zr(1.540, 0.050, 0.054, cy=cy + 0.01)],
           8, "Skin", cap0="Skin", cap1="Skin")
    b.loft([Zr(z, rx, ry, cy=cy + dc) for z, rx, ry, dc in HEAD_RINGS],
           12, "Skin", cap0="Skin", cap1="Skin")
    # clay added to the egg before it is all fused: brow, cheekbones, jaw corners
    b.tube((-0.050, cy - 0.086, 1.672), (0.050, cy - 0.086, 1.672), 0.016, 0.016, 6, "Skin",
           mid=(0.5, 0.019), flat=0.8)
    for s in (-1, 1):
        b.tube((0.050, cy - 0.074, 1.606), (0.076, cy - 0.036, 1.612), 0.021, 0.019, 6,
               "Skin", xf=side_xf(s))
        b.tube((0.066, cy + 0.004, 1.560), (0.060, cy - 0.050, 1.540), 0.022, 0.020, 6,
               "Skin", xf=side_xf(s))
    # nose: bridge running down from the brow, a fuller tip, nostril wings
    nb = Vector((0.0, cy - 0.092, 1.618))
    ax = Vector((0.0, -1.0, -0.36))
    e = ax.normalized()
    b.loft([Fr(nb - e * 0.012, ax, 0.019, 0.028), Fr(nb, ax, 0.021, 0.030),
            Fr(nb + e * 0.030, ax, 0.018, 0.021), Fr(nb + e * 0.048, ax, 0.0135, 0.0135),
            Fr(nb + e * 0.056, ax, 0.006, 0.006)],
           6, "Skin", cap0="Skin", cap1="Skin", seg=SEG * 0.4)
    b.tube((0.0, cy - 0.094, 1.664), (0.0, cy - 0.110, 1.626), 0.0085, 0.0090, 5, "Skin")
    for s in (-1, 1):
        b.tube((0.011, cy - 0.099, 1.606), (0.013, cy - 0.113, 1.602), 0.0115, 0.0100,
               5, "Skin", xf=side_xf(s))
        build_ear(b, s)
    b.reserve(td=1.0)

    # oversized sunglasses: two big rounded lenses, each proud of a coloured frame
    g = ch.part("glasses", head=True)
    gz0, gz1 = 1.592, 1.660
    for a0, a1 in ((-161, -95), (-85, -19)):
        g.arc_slab(gz0 - 0.007, gz1 + 0.007, 0.098, 0.112, cy, a0, a1, 8, 0.007,
                   "Frame", lens=3.2)
        g.arc_slab(gz0, gz1, 0.0995, 0.1135, cy, a0 + 4.5, a1 - 4.5, 8, 0.0085,
                   "Lens", lens=3.2)
    g.arc_slab(1.636, 1.654, 0.098, 0.112, cy, -97, -83, 1, 0.006, "Frame")
    for a0, a1 in ((-188, -159), (-21, 8)):
        g.arc_slab(1.640, 1.654, 0.098, 0.112, cy, a0, a1, 3, 0.005, "Frame")


# ------------------------------------------------------------------- hair
def strand(b, path, width, thick, key):
    """One lock of hair: a flat tapered ribbon of cloth-like geometry laid
    along (point, scalp normal) pairs.  All locks sharing a key share the
    same piece of texture."""
    b.shared(key)
    m = len(path)
    rings = []
    for i, (p, n) in enumerate(path):
        s = i / (m - 1)
        tan = path[min(i + 1, m - 1)][0] - path[max(i - 1, 0)][0]
        taper = (1.0 - 0.62 * s ** 3.0) * (0.55 + 0.45 * min(1.0, s / 0.18))
        rings.append(Pr(p, tan, width * taper, thick * (1.0 - 0.55 * s ** 3.0), 2.0, ref=n))
    b.loft(rings, 6, "Hair", cap0="Hair", cap1="Hair", exact=True, seg=0.016, phase=0.0)
    b.end_shared()


def hanging_locks(b, rnd, th0, th1, count, z_top, z_bot, width, lift, flick=0.008,
                  drift=9.0, tag="a"):
    """A row of locks growing down the side of the head from z_top to about
    z_bot, between two angles, each with its own length, sway and kick."""
    for i in range(count):
        th = th0 + (th1 - th0) * (i + rnd.uniform(0.15, 0.85)) / count
        zb = z_bot + rnd.uniform(-0.008, 0.014)
        dr = rnd.uniform(-drift, drift)
        l0 = lift + rnd.uniform(0.0, 0.003)
        fl = rnd.uniform(0.2, 1.0) * flick
        wav = rnd.uniform(-3.0, 3.0)
        path = []
        for j in range(6):
            s = j / 5.0
            path.append(skull(th + dr * s * s + wav * math.sin(s * 5.0),
                              z_top + (zb - z_top) * s, l0 + 0.005 * s + fl * s ** 3))
        strand(b, path, width * rnd.uniform(0.8, 1.25), 0.0034, "lock_%s%d" % (tag, i % 3))


def swept_locks(b, rnd, count, az0, az1, el0, el1, end, width, tag="s"):
    """Locks combed over the top of the head from the hairline to one point
    (where the hair is tied)."""
    end = Vector(end).normalized()
    for i in range(count):
        az = math.radians(az0 + (az1 - az0) * (i + rnd.uniform(0.1, 0.9)) / count)
        el = math.radians(rnd.uniform(el0, el1))
        d0 = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
        side = rnd.uniform(-0.10, 0.10)
        path = []
        for j in range(7):
            s = j / 6.0
            d = d0.slerp(end, s * 0.97)
            d = (d + d.cross(Vector((0, 0, 1))) * side * math.sin(s * PI)).normalized()
            path.append(dome(d, 0.003 + rnd.uniform(0.0, 0.002) + 0.004 * math.sin(s * PI)))
        strand(b, path, width * rnd.uniform(0.8, 1.3), 0.0034, "lock_%s%d" % (tag, i % 3))


def build_hair(ch):
    """Hair made of individual locks, cut differently for each tourist."""
    b = ch.part("hair", head=True)
    rnd, kind = ch.rnd, ch.pal["hat"]
    if kind == "bucket":            # collar-length, pushed out from under the hat
        b.arc_slab(1.598, 1.700, 0.094, 0.106, HEAD_CY, 24, 156, 10, 0.004, "Hair")   # underlayer
        hanging_locks(b, rnd, 22, 158, 48, 1.705, 1.578, 0.0105, 0.0045, 0.011, tag="a")
        hanging_locks(b, rnd, 28, 152, 40, 1.705, 1.602, 0.0100, 0.0085, 0.012, tag="b")
        hanging_locks(b, rnd, 38, 142, 26, 1.705, 1.628, 0.0092, 0.0120, 0.010, tag="c")
        for th0, th1 in ((-6, 9), (171, 186)):                  # sideburns
            hanging_locks(b, rnd, th0, th1, 4, 1.700, 1.612, 0.0060, 0.0020, 0.002, 3.0, "d")
    elif kind == "cap":             # cropped short and thick
        b.arc_slab(1.588, 1.700, 0.0935, 0.1055, HEAD_CY, 22, 158, 10, 0.003, "Hair")  # underlayer
        hanging_locks(b, rnd, 40, 140, 30, 1.640, 1.578, 0.0070, 0.0020, 0.003, 6.0, "e")
        hanging_locks(b, rnd, 24, 156, 44, 1.676, 1.600, 0.0072, 0.0030, 0.004, 6.0, "a")
        hanging_locks(b, rnd, 24, 156, 40, 1.700, 1.628, 0.0072, 0.0060, 0.005, 6.0, "b")
        hanging_locks(b, rnd, 32, 148, 26, 1.700, 1.652, 0.0068, 0.0090, 0.004, 6.0, "c")
        for th0, th1 in ((-8, 9), (171, 188)):
            hanging_locks(b, rnd, th0, th1, 5, 1.695, 1.622, 0.0055, 0.0018, 0.001, 3.0, "d")
    elif kind == "visor":           # combed back over the crown into a bun
        build_hair_top(b)
        tie = (0.0, 0.80, 0.60)
        swept_locks(b, rnd, 30, -168, -12, 28, 40, tie, 0.0125, "s")    # front hairline
        swept_locks(b, rnd, 16, -30, 40, 4, 22, tie, 0.0125, "t")       # left temple and side
        swept_locks(b, rnd, 16, 140, 210, 4, 22, tie, 0.0125, "t")      # right
        swept_locks(b, rnd, 16, 40, 140, -22, 2, tie, 0.0120, "u")      # nape, combed up
        bun = Vector((0.0, HEAD_CY + 0.118, 1.716))
        b.loft([Zr(bun.z - 0.040, 0.016, 0.016, cy=bun.y), Zr(bun.z - 0.022, 0.040, 0.038, cy=bun.y),
                Zr(bun.z + 0.010, 0.043, 0.041, cy=bun.y), Zr(bun.z + 0.036, 0.020, 0.020, cy=bun.y)],
               8, "Hair", cap0="Hair", cap1="Hair", seg=SEG * 0.5)
        for i in range(14):         # locks wound round the bun
            ax = Vector((rnd.uniform(-0.5, 0.5), rnd.uniform(-0.3, 0.3), 1.0)).normalized()
            e1 = ax.cross(Vector((0, 1, 0))).normalized()
            e2 = ax.cross(e1)
            a0 = rnd.uniform(0.0, TAU)
            rad = rnd.uniform(0.040, 0.047)
            off = rnd.uniform(-0.022, 0.024)
            path = []
            for j in range(8):
                a = a0 + j / 7.0 * rnd.uniform(3.6, 5.2)
                r = rad * math.sqrt(max(0.15, 1.0 - (off / 0.05) ** 2))
                n = (e1 * math.cos(a) + e2 * math.sin(a))
                path.append((bun + ax * off + n * r, n))
            strand(b, path, 0.0085, 0.0045, "lock_v%d" % (i % 3))
        b.loft([Zr(bun.z - 0.046, 0.026, 0.026, cy=bun.y - 0.014),
                Zr(bun.z - 0.034, 0.026, 0.026, cy=bun.y - 0.014)], 8, "HatBand",
               cap0="HatBand", cap1="HatBand")                          # hair tie
        hanging_locks(b, rnd, 44, 136, 7, 1.640, 1.575, 0.0042, 0.0040, 0.010, 14.0, "w")  # wisps
        for th0, th1 in ((-8, 6), (174, 188)):
            hanging_locks(b, rnd, th0, th1, 3, 1.672, 1.596, 0.0045, 0.0030, 0.006, 6.0, "w")
    else:                           # hood up: a fringe falling across the forehead
        hanging_locks(b, rnd, -152, -28, 18, 1.738, 1.690, 0.0105, 0.0030, 0.004, 22.0, "a")
        hanging_locks(b, rnd, -146, -34, 14, 1.738, 1.700, 0.0100, 0.0065, 0.005, 26.0, "b")
        for th0, th1 in ((-26, 6), (174, 206)):
            hanging_locks(b, rnd, th0, th1, 6, 1.712, 1.640, 0.0080, 0.0030, 0.004, 8.0, "c")


def build_hair_top(b):
    """Scalp-hugging layer under the combed-back locks, so no skin shows."""
    cy = HEAD_CY
    b.loft([Zr(1.640, 0.0975, 0.1105, cy=cy), Zr(1.690, 0.0955, 0.1075, cy=cy),
            Zr(1.730, 0.0745, 0.0845, cy=cy), Zr(1.748, 0.0420, 0.0480, cy=cy),
            Zr(1.752, 0.0150, 0.0170, cy=cy)],
           12, "Hair", cap1="Hair")


def build_bill(b, z, length, mat):
    """Peak for the cap / visor: a thin tongue sloping down to the front,
    arched across like a worn-in peak."""
    cy = HEAD_CY
    half = length * 0.5 + 0.04
    c = cy - 0.085 - length * 0.5

    def arch(t):
        return Vector((0, 0, -0.022 * math.cos(t) ** 2))
    b.loft([warp(Zr(z + 0.002, 0.092, half - 0.004, cy=c, tilt=-0.024, p=2.6), arch),
            warp(Zr(z, 0.097, half, cy=c, tilt=-0.024, p=2.6), arch),
            warp(Zr(z + 0.008, 0.097, half, cy=c, tilt=-0.024, p=2.6), arch),
            warp(Zr(z + 0.011, 0.092, half - 0.004, cy=c, tilt=-0.024, p=2.6), arch)],
           14, mat, cap0=mat, cap1=mat, stitch=True, stitch_ci=(1.3, 1.6))


def build_hat(ch):
    b = ch.part("hat", head=True)
    cy, kind = HEAD_CY, ch.pal["hat"]
    if kind == "bucket":
        up = 0.008

        def flop(t):        # floppy brim: dips front and back, sags unevenly
            return Vector((0, 0, -0.010 * math.cos(2 * t) - 0.004
                           + 0.010 * math.sin(t + 0.9) * math.cos(3 * t)
                           + 0.004 * math.sin(5 * t + 0.4)))

        def dent(t):        # the crown is soft, so it is never a clean drum
            return 0.020 * math.sin(2 * t + 0.8) + 0.015 * math.sin(3 * t + 2.0)
        # one profile: under the brim -> brim edge -> top of brim -> crown -> lid
        b.loft([Zr(1.676 + up, 0.106, 0.118, cy=cy),
                warp(Zr(1.650 + up, 0.198, 0.212, cy=cy), flop),
                warp(Zr(1.659 + up, 0.200, 0.214, cy=cy), flop),
                Zr(1.690 + up, 0.113, 0.125, cy=cy),
                Zr(1.722 + up, 0.111, 0.123, cy=cy),
                radial(Zr(1.770 + up, 0.104, 0.116, cy=cy), dent),
                radial(Zr(1.790 + up, 0.090, 0.100, cy=cy), dent),
                Zr(1.797 + up, 0.066, 0.074, cy=cy)],
               18, ["Hat", "Hat", "Hat", "HatBand", "Hat", "Hat", "Hat"], cap1="Hat",
               stitch=True, seam_angles=(0, 180),
               stitch_ci=(0.22, 0.42, 0.62, 0.82, 2.2, 2.4, 2.6, 2.8))
    elif kind == "cap":
        b.loft([Zr(1.672, 0.104, 0.116, cy=cy), Zr(1.690, 0.108, 0.120, cy=cy),
                Zr(1.742, 0.104, 0.116, cy=cy), Zr(1.782, 0.084, 0.094, cy=cy),
                Zr(1.800, 0.046, 0.052, cy=cy), Zr(1.804, 0.016, 0.018, cy=cy)],
               16, "Hat", cap1="Hat", stitch=True,
               seam_angles=(-60, 0, 60, 120, 180, 240)) \
            .decal("emblem", -90, 1.55, 0.040, color="HatBand")
        b.loft([Zr(1.801, 0.015, 0.015, cy=cy), Zr(1.810, 0.013, 0.013, cy=cy)],
               6, "HatBand", cap1="HatBand")
        build_bill(b, 1.672, 0.115, "HatBand")
    elif kind == "visor":
        b.loft([Zr(1.668, 0.110, 0.122, cy=cy), Zr(1.708, 0.111, 0.123, cy=cy),
                Zr(1.708, 0.1055, 0.1175, cy=cy), Zr(1.668, 0.1055, 0.1175, cy=cy)],
               16, ["HatBand", "HatBand", "Inside"], stitch=True, stitch_ci=(0.15, 0.85))
        build_bill(b, 1.668, 0.135, "Hat")
    elif kind == "hood":
        # the jacket's own hood, pulled up: a tunnel that opens round the face
        def sag(t):         # soft cloth: flattened on top, bunched at the sides
            return 0.03 * math.sin(3 * t + 0.5) + 0.02 * math.sin(5 * t)
        b.loft([Yr(cy + 0.134, 0.040, 1.640, 1.700, p=2.2),
                radial(Yr(cy + 0.122, 0.082, 1.596, 1.742, p=2.3), sag),
                radial(Yr(cy + 0.086, 0.112, 1.562, 1.774, p=2.4), sag),
                radial(Yr(cy + 0.000, 0.124, 1.548, 1.792, p=2.4), sag),
                radial(Yr(cy - 0.075, 0.122, 1.556, 1.786, p=2.4), sag),
                Yr(cy - 0.128, 0.110, 1.572, 1.770, p=2.4),
                Yr(cy - 0.128, 0.097, 1.586, 1.757, p=2.4),
                Yr(cy - 0.040, 0.102, 1.580, 1.762, p=2.4)],
               16, ["Jacket", "Jacket", "Jacket", "Jacket", "Jacket", "JacketTrim",
                    "Inside"], cap0="Jacket", stitch=True, seam_angles=(90,))
        for s in (-1, 1):                       # drawstring toggles
            b.tube((0.050, cy - 0.132, 1.578), (0.056, cy - 0.140, 1.520), 0.0045, 0.0045,
                   4, "Reflective", xf=side_xf(s))


# ------------------------------------------------------------------- arms
def build_sleeve(ch):
    """The left sleeve, set into the body: it leaves the armhole facing
    straight out of the torso and turns down the arm.  It is cut longer than
    the arm, so once it is simulated it piles up above the cuff.  angle 0
    round the sleeve is the back, 180 the front, 270 the underarm seam."""
    b = ch.part("sleeve_L", mirror=True)
    S, E, wrist, d1, d2 = arm_axes()
    out = Vector((1.0, 0.0, 0.0))
    fold = min(1.0, ELBOW_BEND / math.radians(17.0))
    q0, q1, q2 = S - out * 0.050, S + out * 0.014, S + d1 * 0.095
    st = []
    for t, ry, rz in ((0.0, 0.030, 0.034), (0.25, 0.058, 0.060), (0.5, 0.072, 0.070),
                      (0.75, 0.077, 0.071), (1.0, 0.078, 0.072)):
        st.append((q0 * (1 - t) ** 2 + q1 * 2 * t * (1 - t) + q2 * t * t, ry, rz, None))
    st += [(S + d1 * 0.130, 0.077, 0.072, None),
           (S + d1 * 0.152, 0.077, 0.072, None),
           (S + d1 * 0.205, 0.074, 0.069, lambda t: 0.03 * math.sin(3 * t + 0.5)),
           # the crook of the elbow: cloth bunches in front, pulls tight behind
           (S + d1 * 0.246, 0.071, 0.067, lambda t: 0.07 * fold * lump(t, 180, 60)),
           (E, 0.068, 0.064,
            lambda t: -0.13 * fold * lump(t, 180, 55) + 0.06 * lump(t, 0, 45)),
           (E + d2 * 0.030, 0.071, 0.067, lambda t: 0.08 * fold * lump(t, 180, 60)),
           (E + d2 * 0.075, 0.070, 0.066, lambda t: 0.025 * math.sin(3 * t + 2.0)),
           (E + d2 * 0.130, 0.069, 0.065, lambda t: 0.03 * math.sin(4 * t + 0.4)),
           (E + d2 * 0.154, 0.066, 0.063,
            lambda t: 0.04 * (math.sin(5 * t + 1.0) + 0.5 * math.sin(8 * t))),
           (E + d2 * 0.176, 0.061, 0.058,
            lambda t: 0.05 * (math.sin(5 * t + 2.2) + 0.6 * math.sin(7 * t + 1.0))),
           (E + d2 * 0.193, 0.068, 0.065,
            lambda t: 0.05 * (math.sin(6 * t + 0.3) + 0.6 * math.sin(9 * t + 2.0))),
           (E + d2 * 0.208, 0.058, 0.054,
            lambda t: 0.05 * (math.sin(6 * t + 1.7) + 0.5 * math.sin(10 * t))),
           # elastic cuff: stops AT the wrist (the hand starts 6 mm short of
           # FOREARM) and is only a little looser than it, so no part of the
           # hand - the base of the thumb is the widest - can reach its edge
           ] + [(E + d2 * f, ry, rz, None) for f, ry, rz in CUFF]
    rings = []
    for i, (c, ry, rz, f) in enumerate(st):
        tan = st[min(i + 1, len(st) - 1)][0] - st[max(i - 1, 0)][0]
        r = Pr(c, tan, ry, rz)
        rings.append(radial(r, f) if f else r)
    b.cloth_island = b.loft(
        rings, 12, ["JacketYoke"] * 5 + ["Reflective"] + ["Jacket"] * 11 + ["JacketTrim"] * 2,
        cap0="JacketYoke", cap1="Inside", stitch=True, seam_angles=(270,), mesh=CLOTH_MESH)


def digit(b, nb, h, base, yaw, pitch, lengths, radii, curls, n=8, roll=0.0, lean=0.0,
          wide=1.0):
    """One finger or thumb as clay, in hand space.  A finger is not a tube:
    its back runs nearly straight with a slight hump over each joint, the
    joints are wider than the bone between them, and the palm side is a row of
    soft pads pinched in at every joint, ending in a full fingertip that
    flattens toward the nail.  radii has one more entry than lengths (base,
    each joint, tip).  lean bends the finger sideways a little at every joint
    (fingers curve toward the middle one).  Returns the joint positions for
    the painter."""
    pts, dirs = [Vector(base)], []
    for ln, c in zip(lengths, curls):
        pitch += c
        d = Vector((math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw),
                    -math.sin(pitch)))
        dirs.append(d)
        pts.append(pts[-1] + d * ln)
        yaw += lean

    def frame(d):
        d = d.normalized()
        u = Vector((0, 0, 1)).cross(d).normalized()
        v = d.cross(u)
        if roll:
            rot = Matrix.Rotation(roll, 3, d)
            u, v = rot @ u, rot @ v
        return u, v

    def ring(c, tan, ry, rz, drop, hump, flat):
        """Cross-section: centre dropped toward the palm, back flattened by
        'flat', raised by 'hump' over a joint.  Angle 90 is the back."""
        u, v = frame(tan)
        r = (c - v * drop, u * ry, v * rz, 2.3)
        return radial(r, lambda t: hump * lump(t, 90, 42) - flat * lump(t, 90, 62))

    rings = []
    last = len(lengths) - 1
    for i in range(len(lengths)):
        a, c2, r0, r1 = pts[i], pts[i + 1], radii[i], radii[i + 1]
        if i < last:
            for t in (0.0, 0.25, 0.5, 0.75):
                r = r0 + (r1 - r0) * t
                pad = math.sin(PI * t) ** 0.9                  # 0 at the joints, 1 between
                joint = math.cos(PI * t) ** 2
                tan = (dirs[i - 1] + dirs[i]) if (t == 0.0 and i) else dirs[i]
                rings.append(ring(a.lerp(c2, t), tan, r * (0.96 + 0.08 * joint),
                                  r * (0.83 + 0.14 * pad), r * (0.14 * pad - 0.02),
                                  0.07 * joint * (1.0 if i else 0.4), 0.05))
        else:
            # the end joint: fullest two-thirds of the way along, then rounds off
            # underneath while the top stays flat for the nail
            for t, lat, pad, tz, flat in ((0.00, 1.04, 0.00, 1.00, 0.05), (0.22, 0.99, 0.50, 1.00, 0.07),
                                          (0.45, 0.99, 0.90, 1.00, 0.10), (0.66, 1.00, 1.00, 0.98, 0.12),
                                          (0.82, 0.90, 0.80, 0.90, 0.12), (0.93, 0.68, 0.45, 0.70, 0.08),
                                          (1.00, 0.30, 0.10, 0.34, 0.00)):
                r = r0 + (r1 - r0) * min(t, 0.66) / 0.66
                tan = (dirs[i - 1] + dirs[i]) if t == 0.0 else dirs[i]
                rings.append(ring(a.lerp(c2, t), tan, r * lat * wide, r * (0.80 + 0.17 * pad) * tz,
                                  r * (0.16 * pad - 0.02), 0.07 if t == 0.0 else 0.0, flat))
    b.loft(rings, n, "Skin", cap0="Skin", cap1="Skin", xf=h, seg=SEG * 0.3)
    # nail, bedded into the back of the last joint
    tan = dirs[-1].normalized()
    u, v = frame(tan)
    r1 = radii[-1]
    L = lengths[-1]
    pos = pts[-2].lerp(pts[-1], 0.56) + v * (r1 * 0.66)
    nb.loft([Pr(pos - tan * L * 0.25, tan, r1 * 0.44 * wide, 0.0005, 3.0, ref=v),
             Pr(pos - tan * L * 0.18, tan, r1 * 0.60 * wide, 0.0011, 3.0, ref=v),
             Pr(pos + tan * L * 0.13, tan, r1 * 0.62 * wide, 0.0011, 3.0, ref=v),
             Pr(pos + tan * L * 0.21, tan, r1 * 0.50 * wide, 0.0006, 2.4, ref=v)],
            6, "Nail", cap0="Nail", cap1="Nail", xf=h, seg=SEG * 0.2, style="nail", td=1.6)
    return dict(pts=[list(p) for p in pts], r=list(radii), roll=roll)


def build_hand(ch):
    """The left hand as clay in its own space (+X to the fingertips, -Y the
    thumb side, +Z the back of the hand), measured off a real hand: about
    82 mm across the knuckles, middle finger 81 mm.  All of it is fused into
    one skin afterwards, so the pieces only need to overlap.
    Round the palm, angle 0 is the little-finger edge, 90 the back, 180 the
    thumb edge, 270 the palm.  Every form here is broad and shallow on
    purpose: sharp or small ones came out lumpy."""
    b = ch.part("hand_L", free="Skin", mirror=True)
    nb = ch.part("nails_L", mirror=True)
    S, E, wrist, d1, d2 = arm_axes()
    hy = Vector((0, 0, 1)).cross(d2).normalized()
    h = frame_xf(wrist - d2 * 0.006, d2, hy, d2.cross(hy), HAND_SCALE)
    fine = SEG * 0.35
    FY = (-0.0275, -0.0092, 0.0092, 0.0266)         # where the four fingers sit across the hand

    def palm(x, ry, rz, cz=0.0, shear=0.0, p=2.5, f=None, bones=0.0):
        # shear slants the ring so the index side reaches further than the little finger.
        # bones raises the four knuckles / hand bones on the back, with shallow valleys between.
        r = (Vector((x, 0, cz)), Vector((shear, ry, 0)), Vector((0, 0, rz)), p)

        def fn(t):
            out = f(t) if f else 0.0
            if bones and math.sin(t) > 0.0:
                y = math.cos(t)
                out += bones * math.sin(t) ** 0.5 * (
                    sum(math.exp(-((y - k / ry) / 0.16) ** 2) for k in FY) - 0.45)
            return out
        return radial(r, fn) if (f or bones) else r

    b.loft([palm(-0.055, 0.0230, 0.0185, p=2.1),                      # forearm, up the sleeve
            palm(-0.022, 0.0236, 0.0170, p=2.2),
            palm(-0.005, 0.0250, 0.0152, p=2.3,                       # the knob of the wrist bone
                 f=lambda t: 0.11 * lump(t, 48, 26)),
            palm(0.006, 0.0260, 0.0146, p=2.3),                       # wrist: flat and narrow
            palm(0.020, 0.0288, 0.0158, -0.001,                       # heel pads either side
                 f=lambda t: 0.08 * lump(t, 315, 38) + 0.06 * lump(t, 225, 38)),
            palm(0.040, 0.0352, 0.0158, -0.002, -0.003, bones=0.020,
                 f=lambda t: 0.08 * lump(t, 312, 42) - 0.05 * lump(t, 268, 24)),
            palm(0.062, 0.0386, 0.0143, -0.002, -0.006, bones=0.045,  # the cup of the palm
                 f=lambda t: -0.07 * lump(t, 268, 34) + 0.04 * lump(t, 318, 30)),
            palm(0.080, 0.0396, 0.0124, -0.003, -0.009, bones=0.110,  # knuckles; pads under them
                 f=lambda t: 0.07 * lump(t, 270, 70)),
            palm(0.090, 0.0388, 0.0098, -0.004, -0.010, p=2.6, bones=0.050),
            palm(0.097, 0.0358, 0.0058, -0.005, -0.010, p=2.4)],
           16, "Skin", cap0="Skin", cap1="Skin", xf=h, seg=fine)
    # the web of skin between thumb and forefinger
    b.tube((0.046, -0.032, -0.005), (0.066, -0.035, -0.005), 0.0072, 0.0060, 5, "Skin",
           xf=h, flat=0.6)

    k = FINGER_CURL / math.radians(15.0)        # 1 in the relaxed pose
    d2r = math.radians
    digits = []
    # base (x, y, z)  yaw  length  radius  curl at each of the three joints (a hand at
    # rest curls more toward the little finger)  sideways lean per joint
    for base, yaw, ln, r, curl, lean in (
            ((0.082, FY[0], -0.004), d2r(-5), 0.073, 0.0084, (9, 15, 10), d2r(1.6)),
            ((0.084, FY[1], -0.004), d2r(-1), 0.081, 0.0087, (13, 21, 12), d2r(0.3)),
            ((0.079, FY[2], -0.004), d2r(3), 0.075, 0.0081, (17, 25, 14), d2r(-0.8)),
            ((0.071, FY[3], -0.005), d2r(9), 0.059, 0.0071, (21, 29, 16), d2r(-2.2))):
        digits.append(digit(b, nb, h, base, yaw, d2r(2),
                            (ln * 0.47, ln * 0.29, ln * 0.24),
                            (r, r * 0.94, r * 0.87, r * 0.80),
                            tuple(d2r(c) * k for c in curl), lean=lean))
    # thumb: its fat base (the pad of the palm) then two joints; broader and flatter at the end
    thumb = digit(b, nb, h, (0.010, -0.016, -0.008), d2r(-38), d2r(5),
                  (0.036, 0.032, 0.030, 0.026), (0.0112, 0.0142, 0.0108, 0.0097, 0.0087),
                  (0.0, d2r(4), d2r(6) * k, d2r(9) * k), n=8, roll=d2r(62), wide=1.14)
    # (roll: about the thumb's own length, positive turns the back of the thumb from
    # facing up, like the fingers', round to face the thumb side of the hand - so the
    # nail is on the outside and the pad faces the fingers.  Negative puts the nail
    # against the fingers, which only shows when the hand closes.)
    thumb["thumb"] = True
    digits.append(thumb)
    b.reserve(td=2.2)
    ch.hand = dict(inv=[x for row in h.inverted() for x in row],
                   xf=[x for row in h for x in row], digits=digits)


# ------------------------------------------------------------------- legs
def build_shorts(ch):
    """The shorts as ONE garment, cut the way shorts are: two legs that meet
    in a seam under the crotch and carry on up as a single waist.  (They used
    to be a hip block with two leg tubes pushed onto it, and looked it.)

    Each leg is a tube from the hem up to the crotch ring.  On that last ring
    the third of the points facing the other leg are pulled onto the centre
    plane - x = 0 - where the two legs share them: that row is the crotch seam.
    What is left of the two rings, the outsides, is one closed loop, and the
    waist is lofted straight up from it."""
    b = ch.part("shorts")
    cx = LEG_X
    ctrl = [radial(Zr(0.515, 0.101, 0.107, cx + 0.010, 0.008, 2.6),
                   lambda t: 0.020 * math.sin(3 * t + 1.0) + 0.012 * math.sin(5 * t)),
            radial(Zr(0.538, 0.103, 0.109, cx + 0.010, 0.008, 2.6),
                   lambda t: 0.018 * math.sin(3 * t + 1.0) + 0.010 * math.sin(5 * t)),
            Zr(0.620, 0.104, 0.114, cx + 0.009, 0.007, 2.6),
            Zr(0.700, 0.104, 0.118, cx + 0.009, 0.006, 2.6),
            Zr(0.760, 0.102, 0.122, cx + 0.007, 0.005, 2.6),
            Zr(0.812, 0.100, 0.124, cx + 0.004, 0.004, 2.6)]
    per = 0.0
    for r in ctrl:
        q = ring_points(r, 48, 0.0)
        per = max(per, sum((q[(k + 1) % 48] - q[k]).length for k in range(48)))
    N = max(12, int(round(per / CLOTH_MESH / 2.0)) * 2)
    rings = [ring_points(r, N, 0.5) for r in ctrl]
    # the crotch ring: points whose angle is within 60 degrees of 'toward the other leg'
    ang = [360.0 * (k + 0.5) / N for k in range(N)]
    inner = [k for k in range(N) if 120.0 <= ang[k] <= 240.0]
    kB, kF = inner[0], inner[-1]                    # back and front ends of the seam
    outer = list(range(kF + 1, N)) + list(range(0, kB))
    # Reshape the crotch ring into a "D": its inner third lies along the seam on the
    # centre plane, evenly spaced front to back, and the rest is evenly spaced round
    # the outside of HALF a waist section.  The two legs' rings then add up to
    # exactly one smooth waist outline.  (Just dragging the inner points sideways
    # onto the centre plane left a 6 cm jump beside each seam end, and the cloth
    # bunched into a tab there.)
    wrx, wry, wp, wcy, zt = 0.198, 0.127, 2.6, 0.004, 0.812
    for j, k in enumerate(inner):                   # seam: back (120 deg) to front (240 deg)
        f = j / (len(inner) - 1)
        y = wcy + wry * (1.0 - 2.0 * f)
        rings[-1][k] = Vector((0.0, y, 0.786 + 0.022 * (1.0 - 2.0 * f) ** 2))
    for j, k in enumerate(outer):                   # outside: front, round the hip, to the back
        t = math.radians(270.0 + 180.0 * (j + 1) / (len(outer) + 1))
        r = (abs(math.cos(t) / wrx) ** wp + abs(math.sin(t) / wry) ** wp) ** (-1.0 / wp)
        rings[-1][k] = Vector((r * math.cos(t), wcy + r * math.sin(t), zt))
    mats = ["ShortsDark", "Shorts", "Shorts", "Shorts", "Shorts"]
    left = b.loft(rings, N, mats, points=True, mesh=CLOTH_MESH, stitch=True,
                  seam_angles=(0, 180))
    top_l = left.loops[1]
    shared = [top_l[k] if k in inner else None for k in range(N)]
    right = b.loft(rings, N, mats, points=True, mesh=CLOTH_MESH, stitch=True,
                   seam_angles=(0, 180), xf=side_xf(-1), verts1=shared)
    top_r = right.loops[1]
    b.legs = [(left, False), (right, True)]

    # the waist: front seam point, round the outside of the left leg, back seam
    # point, round the outside of the right leg
    loop = [top_l[kF]] + [top_l[k] for k in outer] + [top_l[kB]] + [top_r[k] for k in outer[::-1]]
    base = [v.co.copy() for v in loop]
    # direction of each loop point from the middle, unwrapped to run 270 -> 630 degrees
    polar = [math.degrees(math.atan2(p.y - wcy, p.x)) % 360.0 for p in base]
    polar[0] = 270.0
    for i in range(1, len(polar)):
        while polar[i] < polar[i - 1]:
            polar[i] += 360.0

    def waist(z, rx, ry, p):
        out = []
        for a in polar:
            t = math.radians(a)
            r = (abs(math.cos(t) / rx) ** p + abs(math.sin(t) / ry) ** p) ** (-1.0 / p)
            out.append(Vector((r * math.cos(t), wcy + r * math.sin(t), z)))
        return out
    nw = len(loop)
    w = b.loft([base, waist(0.862, 0.190, 0.130, 2.6), waist(0.902, 0.180, 0.127, 2.5),
                waist(0.950, 0.172, 0.121, 2.4), waist(1.000, 0.166, 0.118, 2.4)],
               nw, "Shorts", points=True, mesh=CLOTH_MESH, verts0=loop, stitch=True,
               seam_idx=(0, len(outer) + 1))        # fly seam in front, seat seam behind

    # back patch pockets, stitched on in the texture (a raised slab on simulated
    # cloth gets poked through and torn open)
    def u_at(deg):
        for i in range(nw - 1):
            if polar[i] <= deg <= polar[i + 1]:
                f = (deg - polar[i]) / max(polar[i + 1] - polar[i], 1e-6)
                return w.U[i] + (w.U[i + 1] - w.U[i]) * f
        return 0.5
    for deg in (360.0 + 54.0, 360.0 + 126.0):
        w.decals.append(dict(kind="pocket", u=u_at(deg), v=w.v_at(0.95), h=0.064,
                             perim=lerp_table(w.ctrl_perim, 0.95), color=[0.74, 0.70, 0.60],
                             opacity=0.85))
    # the hems are open, so the inside of a leg can be seen when a knee lifts: each
    # gets a lining after the cloth has settled (see add_lining), coloured from here
    b.lining = b._island("cap", 0.03, 0.03)
    b.lining.bands = [(0.0, 1.0, "ShortsDark", None)]

    # cargo pocket on each thigh: bellows body, centre pleat, flap, button
    for side, tag in ((1, "L"), (-1, "R")):
        xf = side_xf(side)
        p = ch.part("pocket_" + tag, attach=("rigid", "shorts", (side * (cx + 0.100), 0.008, 0.640)))
        p.shared("cargo")
        p.box((cx + 0.107, 0.008, 0.632), 0.026, 0.100, 0.124, "Shorts", xf=xf)
        p.box((cx + 0.120, 0.008, 0.626), 0.008, 0.030, 0.108, "ShortsDark", xf=xf, round=0.003)
        p.box((cx + 0.111, 0.008, 0.692), 0.030, 0.108, 0.040, "ShortsDark", xf=xf)
        p.tube((cx + 0.124, 0.008, 0.682), (cx + 0.129, 0.008, 0.682), 0.0075, 0.0070,
               5, "Zipper", xf=xf, dome=False)
        p.end_shared()


def build_legs(ch):
    cx = LEG_X
    build_shorts(ch)

    g = ch.part("leg_L", mirror=True)
    # bare leg: calf muscle behind, shin edge in front, kneecap, ankle bones
    g.loft([Zr(0.270, 0.046, 0.050, cx, 0.012),
            Zr(0.330, 0.051, 0.058, cx, 0.016),
            radial(Zr(0.400, 0.057, 0.064, cx, 0.018),
                   lambda t: 0.12 * lump(t, 90, 55) - 0.05 * lump(t, 270, 40)
                   + 0.04 * lump(t, 20, 30)),
            radial(Zr(0.452, 0.052, 0.056, cx, 0.012), lambda t: -0.04 * lump(t, 90, 40)),
            radial(Zr(0.494, 0.055, 0.058, cx, 0.008),
                   lambda t: 0.15 * lump(t, 270, 36) + 0.04 * lump(t, 180, 30)
                   + 0.04 * lump(t, 0, 30)),
            radial(Zr(0.530, 0.058, 0.063, cx, 0.006), lambda t: 0.05 * lump(t, 270, 40)),
            Zr(0.600, 0.068, 0.074, cx, 0.006),
            Zr(0.720, 0.076, 0.082, cx + 0.002, 0.006),    # thigh, on up inside the shorts
            Zr(0.790, 0.066, 0.074, cx + 0.006, 0.005),
            Zr(0.850, 0.046, 0.054, cx + 0.008, 0.004)],
           12, "Skin")
    # tube sock that has slipped down a bit, with a striped turned-over cuff
    g.loft([Zr(0.095, 0.047, 0.052, cx, 0.014),
            Zr(0.150, 0.049, 0.053, cx, 0.013),
            radial(Zr(0.184, 0.053, 0.057, cx, 0.012), lambda t: 0.03 * math.sin(4 * t)),
            radial(Zr(0.200, 0.049, 0.053, cx, 0.012), lambda t: 0.03 * math.sin(4 * t + 2)),
            radial(Zr(0.224, 0.054, 0.058, cx, 0.012), lambda t: 0.03 * math.sin(5 * t + 1)),
            Zr(0.246, 0.050, 0.054, cx, 0.011),
            Zr(0.283, 0.054, 0.058, cx, 0.011), Zr(0.283, 0.061, 0.065, cx, 0.011),
            Zr(0.297, 0.061, 0.065, cx, 0.011), Zr(0.311, 0.061, 0.065, cx, 0.011),
            Zr(0.325, 0.061, 0.065, cx, 0.011), Zr(0.325, 0.050, 0.054, cx, 0.011)],
           12, ["Sock"] * 7 + ["Sock", "SockStripe", "Sock", "Sock"])

    # chunky trainer.  Everything is lofted heel -> toe.
    sx = (Matrix.Translation((cx, 0.012, 0)) @ Matrix.Scale(SHOE_SCALE, 4)
          @ Matrix.Translation((-cx, -0.012, 0)))
    g.loft([Yr(0.100, 0.030, 0.004, 0.012, cx, 3.0), Yr(0.090, 0.045, 0.0, 0.013, cx, 4.0),
            Yr(0.060, 0.055, 0.0, 0.013, cx, 4.0), Yr(-0.090, 0.063, 0.0, 0.013, cx, 4.0),
            Yr(-0.165, 0.060, 0.0, 0.013, cx, 3.4), Yr(-0.196, 0.052, 0.002, 0.014, cx, 3.0),
            Yr(-0.214, 0.038, 0.006, 0.017, cx, 2.6), Yr(-0.223, 0.020, 0.012, 0.021, cx, 2.2)],
           10, "Outsole", cap0="Outsole", cap1="Outsole", xf=sx)             # tread
    g.loft([Yr(0.102, 0.029, 0.014, 0.042, cx, 3.0), Yr(0.092, 0.043, 0.010, 0.050, cx, 4.0),
            Yr(0.060, 0.053, 0.010, 0.052, cx, 4.0), Yr(0.000, 0.057, 0.010, 0.046, cx, 4.0),
            Yr(-0.090, 0.061, 0.010, 0.042, cx, 4.0), Yr(-0.165, 0.058, 0.010, 0.041, cx, 3.4),
            Yr(-0.196, 0.050, 0.011, 0.042, cx, 3.0), Yr(-0.214, 0.036, 0.014, 0.040, cx, 2.6),
            Yr(-0.223, 0.018, 0.020, 0.034, cx, 2.2)],
           10, ["Sole", "Sole", "ShoeAccent", "ShoeAccent", "Sole", "Sole", "Sole", "Sole"],
           cap0="Sole", cap1="Sole", xf=sx)                                  # midsole
    g.loft([Yr(0.092, 0.026, 0.040, 0.096, cx, 3.0), Yr(0.082, 0.038, 0.036, 0.118, cx, 3.0),
            Yr(0.060, 0.046, 0.036, 0.130, cx, 3.0), Yr(0.010, 0.049, 0.036, 0.132, cx, 3.0),
            Yr(-0.050, 0.052, 0.034, 0.106, cx, 3.0), Yr(-0.105, 0.055, 0.032, 0.080, cx, 3.0),
            Yr(-0.160, 0.053, 0.032, 0.070, cx, 2.6), Yr(-0.190, 0.046, 0.032, 0.064, cx, 2.4),
            Yr(-0.208, 0.033, 0.033, 0.056, cx, 2.2), Yr(-0.216, 0.016, 0.036, 0.048, cx, 2.0)],
           10, ["ShoeAccent", "ShoeAccent", "Shoe", "Shoe", "ShoeAccent", "Shoe", "Shoe",
                "Shoe", "Shoe"], cap0="ShoeAccent", cap1="Shoe", xf=sx, stitch=True)
    # padded collar round the ankle, higher at the heel
    g.loft([Zr(0.112, 0.052, 0.058, cx, 0.014), Zr(0.128, 0.057, 0.063, cx, 0.014, tilt=-0.006),
            Zr(0.143, 0.056, 0.062, cx, 0.014, tilt=-0.010),
            Zr(0.147, 0.052, 0.058, cx, 0.014, tilt=-0.010),
            Zr(0.140, 0.0495, 0.0545, cx, 0.014, tilt=-0.008),
            Zr(0.120, 0.049, 0.054, cx, 0.014)],
           10, ["ShoeAccent", "ShoeAccent", "ShoeAccent", "ShoeAccent", "Inside"], xf=sx)
    # tongue leaning back against the shin, heel pull tab, laces
    g.box((0, 0, 0), 0.044, 0.012, 0.052, "Shoe", round=0.006,
          xf=sx @ Matrix.Translation((cx, -0.056, 0.118))
          @ Matrix.Rotation(math.radians(-26), 4, "X"))
    g.box((cx, 0.094, 0.130), 0.018, 0.007, 0.040, "ShoeAccent", xf=sx, round=0.003)
    for i, (y, z) in enumerate(((-0.058, 0.108), (-0.080, 0.097), (-0.102, 0.086),
                                (-0.124, 0.078))):
        # each lace sags across the tongue instead of lying dead straight
        g.tube((cx - 0.030, y, z - 0.004), (cx + 0.030, y + (0.006 if i % 2 else -0.006), z - 0.004),
               0.0042, 0.0042, 4, "Sole", xf=sx, mid=(0.5, 0.0046))


# ------------------------------------------------------------------- gear
NECK_PATH = ((0.115, -0.030, 1.487), (0.117, 0.030, 1.490),
             (0.083, 0.089, 1.492), (0.0, 0.122, 1.493))


def neck_strap(b, chest, mat, width, lift=0.0, style=None, td=1.0):
    """Strap from a point low on the chest, up each side and round the back of
    the collar.  chest = [(x, z), ...] from the bottom up, for the left side."""
    for s in (-1, 1):
        path = [chest_point(s * x, z, 0.006 + lift) for x, z in chest]
        for x, y, z in NECK_PATH:
            nrm = Vector((x, y, 0.0)).normalized() + Vector((0, 0, 0.6))
            path.append((Vector((s * x, y, z + lift)), Vector((s * nrm.x, nrm.y, nrm.z))))
        if s < 0:
            path = path[::-1]
        b.ribbon(path, width, 0.004, mat, style=style, td=td)


def build_gear(ch):
    gear = ch.pal["gear"]
    soft = ch.part("jacket_soft")
    # every member of the group wears the tour lanyard + laminated badge
    badge_c = chest_point(0.0, 1.185, 0.010)[0]
    neck_strap(soft, [(0.010, 1.236), (0.034, 1.330), (0.066, 1.415), (0.092, 1.462)],
               "Lanyard", 0.016, style="lanyard", td=2.0)
    b = ch.part("badge", attach=("rigid", "jacket", tuple(badge_c + Vector((0, 0.01, 0)))))
    b.box(badge_c, 0.070, 0.005, 0.096, "Badge", round=0.004)
    b.plate(badge_c + Vector((0, -0.0029, 0)), (0.0325, 0, 0), (0, 0, 0.0455), "Badge",
            td=3.0).decal("badge", 0, 0, 0.09)
    b.box(badge_c + Vector((0, 0.0, 0.050)), 0.020, 0.007, 0.010, "Zipper", round=0.002)

    if "hippack" in gear:
        # worn at the front, slid toward the character's right hip
        h = ch.part("hippack")
        pc = Vector((-0.050, -0.172, 0.938))

        def stuffed(t):     # a full bag bulges unevenly
            return 0.05 * math.sin(2 * t + 0.7) + 0.03 * math.sin(3 * t)
        h.loft([Xr(-0.112, 0.010, 0.016), Xr(-0.102, 0.030, 0.040),
                radial(Xr(-0.070, 0.044, 0.054), stuffed),
                radial(Xr(0.000, 0.048, 0.058), stuffed),
                radial(Xr(0.070, 0.044, 0.054), stuffed), Xr(0.102, 0.030, 0.040),
                Xr(0.112, 0.010, 0.016)],
               12, "Pack", cap0="Pack", cap1="Pack", xf=Matrix.Translation(pc),
               seg=SEG * 0.6, stitch=True, seam_angles=(90, 270), td=1.5) \
            .decal("label", 180, 2.1, 0.013, text=BRAND, color="Badge", bg="PackTrim",
                   rot=90)
        h.box(pc + Vector((0.0, -0.041, 0.026)), 0.150, 0.012, 0.008, "Zipper", round=0.003)
        h.box(pc + Vector((0.078, -0.047, 0.014)), 0.010, 0.006, 0.026, "Zipper",
              round=0.002)
        h.loft([Zr(0.922, 0.1935, 0.1435, p=2.3), Zr(0.954, 0.1945, 0.1445, p=2.3)],
               16, "PackTrim")
        h.box((0.150, -0.092, 0.938), 0.030, 0.012, 0.040, "Camera", round=0.004)  # buckle

    if "camera" in gear:
        cc = chest_point(0.0, 1.060, 0.036)[0]
        neck_strap(soft, [(0.058, 1.085), (0.074, 1.250), (0.090, 1.400), (0.100, 1.462)],
                   "PackTrim", 0.020, lift=0.003)
        c = ch.part("camera", attach=("rigid", "jacket", tuple(cc + Vector((0, 0.03, 0)))))
        c.box(cc, 0.130, 0.058, 0.080, "Camera", round=0.008)
        c.box(cc + Vector((-0.018, 0.0, 0.048)), 0.050, 0.046, 0.022, "Camera")
        c.box(cc + Vector((0.046, -0.004, 0.044)), 0.018, 0.018, 0.010, "Zipper",
              round=0.003)
        c.box(cc + Vector((0.052, -0.030, 0.0)), 0.022, 0.012, 0.060, "Camera", round=0.005)
        lens = cc + Vector((-0.012, 0.0, -0.002))
        fwd = Vector((0, -1, 0))
        c.loft([Fr(lens + fwd * 0.026, fwd, 0.036), Fr(lens + fwd * 0.050, fwd, 0.036),
                Fr(lens + fwd * 0.050, fwd, 0.039), Fr(lens + fwd * 0.064, fwd, 0.039),
                Fr(lens + fwd * 0.064, fwd, 0.034), Fr(lens + fwd * 0.086, fwd, 0.033),
                Fr(lens + fwd * 0.086, fwd, 0.027), Fr(lens + fwd * 0.080, fwd, 0.026)],
               10, ["Camera", "Zipper", "Zipper", "Zipper", "Camera", "Camera", "Camera"],
               cap1="Lens")

    if "backpack" in gear:
        by = 0.214
        p = ch.part("backpack", attach=("rigid", "jacket", (0.0, 0.150, 1.200)))

        def slump(t):       # soft pack: sags and bulges
            return 0.04 * math.sin(2 * t + 1.1) + 0.03 * math.sin(3 * t + 0.4)
        p.loft([Zr(1.020, 0.100, 0.036, cy=by, p=3.2), Zr(1.040, 0.130, 0.060, cy=by, p=3.4),
                radial(Zr(1.090, 0.142, 0.072, cy=by, p=3.5), slump),
                radial(Zr(1.200, 0.139, 0.070, cy=by - 0.002, p=3.5), slump),
                Zr(1.320, 0.136, 0.066, cy=by - 0.004, p=3.5),
                Zr(1.390, 0.118, 0.052, cy=by - 0.010, p=3.4),
                Zr(1.412, 0.086, 0.030, cy=by - 0.014, p=3.0)],
               14, "Pack", cap0="Pack", cap1="Pack", stitch=True, seam_angles=(0, 180))
        p.loft([Zr(1.050, 0.086, 0.018, cy=by + 0.066, p=3.2),
                Zr(1.064, 0.106, 0.036, cy=by + 0.064, p=3.5),
                Zr(1.200, 0.106, 0.036, cy=by + 0.062, p=3.5),
                Zr(1.222, 0.088, 0.020, cy=by + 0.060, p=3.2)],
               12, "PackTrim", cap0="PackTrim", cap1="PackTrim") \
            .decal("brand", 90, 1.5, 0.030, text=BRAND, color="Pack")
        p.box((0.0, by + 0.064, 1.300), 0.150, 0.010, 0.008, "Zipper", round=0.003)
        p.box((0.0, by - 0.020, 1.425), 0.050, 0.014, 0.030, "PackTrim", round=0.005)  # grab loop
        for s in (-1, 1):                       # shoulder straps
            x = 0.128
            path = [chest_point(s * x, z, 0.006) for z in (1.170, 1.300, 1.400)]
            for y, z, nrm in ((-0.082, 1.462, (0, -0.6, 1)), (-0.020, 1.484, (0, 0, 1)),
                              (0.060, 1.474, (0, 0.5, 1)), (0.128, 1.420, (0, 1, 0.5)),
                              (0.166, 1.330, (0, 1, 0))):
                path.append((Vector((s * x, y, z)), Vector(nrm)))
            soft.ribbon(path if s > 0 else path[::-1], 0.034, 0.008, "PackTrim")


# ------------------------------------------------------------------- rigging
# The skeleton uses Mixamo's bone names, so Unity maps it to a Humanoid avatar
# by itself and every existing humanoid clip retargets onto it.  Joints are
# placed from the same numbers the model was built from, never estimated from
# the mesh.  Skin weights are written per part by a rule that knows what the
# part is (a sleeve, a finger, a rigid pocket) - not by automatic heat weights,
# which smear across the separate shells this character is made of.
BONE = "mixamorig:"
KNEE_Z, ANKLE_Z, BALL_Y = 0.494, 0.095, -0.105
FINGERS = ("Index", "Middle", "Ring", "Pinky")


def _palm_normal():
    """Which way the palm of the RIGHT hand faces at rest (for curling fingers)."""
    S, E, wrist, d1, d2 = arm_axes()
    hy = Vector((0, 0, 1)).cross(d2).normalized()
    n = -(d2.cross(hy))
    n.x = -n.x
    return n


def sstep(a, b, x):
    """Smooth 0..1 as x goes from a to b (a may be greater than b)."""
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def skeleton(ch):
    """[(bone, head, tail, parent)] for the whole body.  Left side is +X."""
    S, E, wrist, d1, d2 = arm_axes()
    h = Matrix([ch.hand["xf"][i * 4:i * 4 + 4] for i in range(4)])
    out = [("Hips", (0, 0.004, 0.930), (0, 0.004, 1.020), None),
           ("Spine", (0, 0.004, 1.020), (0, 0.004, 1.140), "Hips"),
           ("Spine1", (0, 0.004, 1.140), (0, 0.004, 1.270), "Spine"),
           ("Spine2", (0, 0.004, 1.270), (0, 0.004, 1.455), "Spine1"),
           ("Neck", (0, 0.004, 1.455), (0, 0.004, 1.545), "Spine2"),
           ("Head", (0, 0.004, 1.545), (0, 0.004, 1.800), "Neck")]
    left = [("Shoulder", Vector((0.040, 0.004, 1.415)), S, "Spine2"),
            ("Arm", S, E, "LeftShoulder"),
            ("ForeArm", E, wrist, "LeftArm"),
            ("Hand", wrist, h @ Vector((0.080, 0.0, -0.003)), "LeftForeArm")]
    for name, dg in zip(FINGERS + ("Thumb",), ch.hand["digits"]):
        pts = [h @ Vector(p) for p in dg["pts"]]
        if dg.get("thumb"):
            chain = pts[1:]
        else:               # the knuckle is 8 mm along from where the clay finger is rooted
            chain = [pts[0] + (pts[1] - pts[0]).normalized() * 0.008 * HAND_SCALE] + pts[1:]
        parent = "LeftHand"
        for i in range(3):
            left.append(("Hand%s%d" % (name, i + 1), chain[i], chain[i + 1], parent))
            parent = "LeftHand%s%d" % (name, i + 1)
    # the knee sits a few millimetres in front of the hip-ankle line, so the leg can
    # only be read as bending the right way
    knee = Vector((LEG_X, 0.002, KNEE_Z))
    ankle = Vector((LEG_X, 0.014, ANKLE_Z))
    ball = Vector((LEG_X, 0.012 + (BALL_Y - 0.012) * SHOE_SCALE, 0.022))
    left += [("UpLeg", Vector((LEG_X, 0.004, 0.925)), knee, "Hips"),
             ("Leg", knee, ankle, "LeftUpLeg"),
             ("Foot", ankle, ball, "LeftLeg"),
             ("ToeBase", ball, ball + Vector((0, -0.095, 0)), "LeftFoot")]
    for side in ("Left", "Right"):
        for name, a, b, parent in left:
            a, b = Vector(a), Vector(b)
            if side == "Right":
                a.x, b.x = -a.x, -b.x
                parent = parent.replace("Left", "Right")
            out.append((side + name, a, b, parent))
    return [(n, Vector(a), Vector(b), p) for n, a, b, p in out]


def make_armature(name, bones):
    ad = D.armatures.new(name)
    arm = D.objects.new(name, ad)
    C.scene.collection.objects.link(arm)
    only(arm)
    bpy.ops.object.mode_set(mode="EDIT")
    made = {}
    for n, a, b, parent in bones:
        eb = ad.edit_bones.new(BONE + n)
        eb.head, eb.tail = a, b
        if parent:
            eb.parent = made[parent]
            eb.use_connect = False
        made[n] = eb
    bpy.ops.object.mode_set(mode="OBJECT")
    ad.display_type = "STICK"
    return arm


# ---- weight rules.  Each returns {bone: weight} for a point, left side.
def w_spine(p):
    z, x = p.z, p.x
    t1, t2, t3 = sstep(0.97, 1.07, z), sstep(1.09, 1.19, z), sstep(1.22, 1.32, z)
    t4 = sstep(1.47, 1.56, z) * 0.6           # the collar is sewn to the jacket: it only half follows the neck
    w = {"Hips": 1 - t1, "Spine": t1 * (1 - t2), "Spine1": t1 * t2 * (1 - t3),
         "Spine2": t1 * t2 * t3 * (1 - t4), "Neck": t1 * t2 * t3 * t4}
    sh = sstep(0.10, 0.19, abs(x)) * sstep(1.33, 1.41, z) * 0.45
    if sh > 0:
        w[("Left" if x > 0 else "Right") + "Shoulder"] = w["Spine2"] * sh
        w["Spine2"] *= 1 - sh
    return w


def w_shorts(p):
    """Hips at the waist, a thigh further down; which thigh blends smoothly across
    the crotch seam, so the seam itself stays put between the two legs."""
    t = sstep(0.87, 0.73, p.z)
    left = sstep(-0.030, 0.030, p.x)
    return {"Hips": 1 - t, "LeftUpLeg": t * left, "RightUpLeg": t * (1 - left)}


def w_leg(p):
    if p.z > 0.70:              # top of the thigh: same hips/thigh blend as the shorts over it
        t = sstep(0.87, 0.73, p.z)
        return {"Hips": 1 - t, "LeftUpLeg": t}
    tk = sstep(KNEE_Z + 0.045, KNEE_Z - 0.045, p.z)
    ta = sstep(0.140, 0.075, p.z)
    tt = sstep(BALL_Y + 0.020, BALL_Y - 0.035, p.y) if p.z < 0.115 else 0.0
    return {"LeftUpLeg": 1 - tk, "LeftLeg": tk * (1 - ta), "LeftFoot": tk * ta * (1 - tt),
            "LeftToeBase": tk * ta * tt}


def w_head(p):
    t = sstep(1.500, 1.560, p.z)
    return {"Neck": 1 - t, "Head": t}


def w_sleeve(isl):
    """Per vertex, from how far down the sleeve it is: sewn to the body at the
    armhole, then the upper arm, then the forearm.  The blends are long,
    because cloth does not hinge - it drags."""
    first, n, rings, V = isl.grid
    cv = isl.ctrl_v
    out = []
    for i in range(rings):
        a = sstep(cv[1], cv[6], V[i])
        e = sstep(cv[7], cv[11], V[i])
        w = {"Spine2": (1 - a) * 0.5, "LeftShoulder": (1 - a) * 0.5,
             "LeftArm": a * (1 - e), "LeftForeArm": a * e}
        out += [w] * n
    return out


def digit_chains(hand):
    """Each digit as (bone names, polyline, radii, distance along it to each joint)."""
    out = []
    for name, dg in zip(FINGERS + ("Thumb",), hand["digits"]):
        pts = [Vector(p) for p in dg["pts"]]
        lens = [(b - a).length for a, b in zip(pts, pts[1:])]
        if dg.get("thumb"):
            joints = (0.010, lens[0], lens[0] + lens[1], lens[0] + lens[1] + lens[2])
            root_blend = 0.026
        else:
            joints = (0.008, lens[0], lens[0] + lens[1])
            root_blend = 0.011
        out.append((["LeftHand%s%d" % (name, i + 1) for i in range(3)], pts, lens, dg["r"],
                    joints, root_blend, dg.get("thumb", False)))
    return out


def w_hand(q, chains):
    """q is in hand space.  Forearm up the sleeve, the hand itself, and for
    anything on a finger: which finger, and how far along it."""
    best, hit = 9.0, None
    for bones, pts, lens, rad, joints, root_blend, thumb in chains:
        acc = 0.0
        for i in range(len(lens)):
            a, b = pts[i], pts[i + 1]
            d = (b - a) / lens[i]
            t = min(max((q - a).dot(d), 0.0), lens[i])
            r = rad[i] + (rad[i + 1] - rad[i]) * t / lens[i]
            k = (q - (a + d * t)).length / r
            if k < best:
                best, hit = k, (bones, joints, root_blend, thumb, acc + t)
            acc += lens[i]
    wrist = sstep(-0.014, 0.010, q.x)
    w = {"LeftForeArm": 1 - wrist, "LeftHand": wrist}
    if hit and best < 1.75:
        bones, joints, root_blend, thumb, s = hit
        on = sstep(1.75, 1.20, best) * sstep(joints[0] - root_blend, joints[0] + root_blend, s)
        if thumb:
            b1, b2 = sstep(joints[2] - 0.009, joints[2] + 0.009, s), sstep(joints[3] - 0.007, joints[3] + 0.007, s)
        else:
            b1, b2 = sstep(joints[1] - 0.008, joints[1] + 0.008, s), sstep(joints[2] - 0.0065, joints[2] + 0.0065, s)
        w = {k: v * (1 - on) for k, v in w.items()}
        w[bones[0]] = on * (1 - b1)
        w[bones[1]] = on * b1 * (1 - b2)
        w[bones[2]] = on * b1 * b2
    return w


def w_nail(q, chains):
    """A nail is rigid: all of it goes with the last bone of the nearest finger."""
    best, name = 9.0, None
    for bones, pts, lens, rad, joints, root_blend, thumb in chains:
        d = (q - pts[-1]).length
        if d < best:
            best, name = d, bones[2]
    return {name: 1.0}


def part_weights(n, ob, ch, isl, attach):
    """[{bone: weight}] for every vertex of one (left-side or central) part."""
    vs = ob.data.vertices
    if n == "sleeve_L":
        return w_sleeve(isl)
    if n in ("hand_L", "nails_L"):
        inv = Matrix([ch.hand["inv"][i * 4:i * 4 + 4] for i in range(4)])
        chains = digit_chains(ch.hand)
        if n == "hand_L":
            return [w_hand(inv @ v.co, chains) for v in vs]
        # each nail is its own island of vertices; weight it by its own centre
        return [w_nail(inv @ v.co, chains) for v in vs]
    if n in ("head", "hair", "hat", "glasses"):
        return [w_head(v.co) if n == "head" else {"Head": 1.0} for v in vs]
    if n == "leg_L":
        return [w_leg(v.co) for v in vs]
    if n == "shorts":
        return [w_shorts(v.co) for v in vs]
    if attach and attach[0] == "rigid":         # must not bend: one weighting for the whole part
        rule = w_shorts if attach[1] == "shorts" else w_spine
        w = rule(Vector(attach[2]))
        return [w] * len(vs)
    return [w_spine(v.co) for v in vs]          # jacket and everything strapped to it


def mirror_weights(ws):
    def flip(k):
        return k.replace("Left", "Right") if k.startswith("Left") else k
    return [{flip(k): v for k, v in w.items()} for w in ws]


def skin(ob, arm, weights):
    """Write the weights (at most four bones a vertex, normalised) and hang
    the mesh on the armature."""
    groups = {}
    for i, w in enumerate(weights):
        top = sorted(((v, k) for k, v in w.items() if v > 0.004), reverse=True)[:4]
        total = sum(v for v, k in top) or 1.0
        for v, k in top:
            g = groups.get(k)
            if g is None:
                g = groups[k] = ob.vertex_groups.new(name=BONE + k)
            g.add([i], v / total, "REPLACE")
    ob.parent = arm
    m = ob.modifiers.new("Armature", "ARMATURE")
    m.object = arm


def turn(arm, bone, axis, degrees):
    """Rotate a bone, and everything below it, about a WORLD axis through its
    joint.  (Posing in world axes means bone roll never matters.)"""
    pb = arm.pose.bones[BONE + bone]
    head = pb.head.copy()
    pb.matrix = (Matrix.Translation(head) @ Matrix.Rotation(math.radians(degrees), 4, axis)
                 @ Matrix.Translation(-head) @ pb.matrix)
    C.view_layer.update()


def aim(arm, bone, direction):
    """Point a bone along a world direction, by the shortest turn."""
    pb = arm.pose.bones[BONE + bone]
    head = pb.head.copy()
    q = (pb.tail - pb.head).rotation_difference(Vector(direction))
    pb.matrix = (Matrix.Translation(head) @ q.to_matrix().to_4x4()
                 @ Matrix.Translation(-head) @ pb.matrix)
    C.view_layer.update()


def rest_pose(arm):
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    C.view_layer.update()


def t_pose(arm):
    """The pose Unity wants to see when it builds the avatar: arms straight
    out, palms down, fingers flat.  The mesh is still bound in its A-pose."""
    rest_pose(arm)
    for side, sx in (("Left", 1.0), ("Right", -1.0)):
        out = Vector((sx, 0.0, 0.0))
        for b in ("Arm", "ForeArm", "Hand"):
            aim(arm, side + b, out)
        # roll the hand about the arm until its back faces straight up
        pb = arm.pose.bones[BONE + side + "Hand"]
        S, E, wrist, d1, d2 = arm_axes()
        hy = Vector((0, 0, 1)).cross(d2).normalized()
        back = d2.cross(hy)                      # back of the left hand at rest
        if sx < 0:
            back.x = -back.x
        now = (pb.matrix @ pb.bone.matrix_local.inverted()).to_3x3() @ back
        ang = math.atan2(now.cross(Vector((0, 0, 1))).dot(out), now.dot(Vector((0, 0, 1))))
        turn(arm, side + "Hand", out, math.degrees(ang))
        for f in FINGERS:
            for i in (1, 2, 3):
                aim(arm, "%sHand%s%d" % (side, f, i), out)
        thumb = Vector((sx * 0.72, -0.69, -0.08))
        for i in (1, 2, 3):
            aim(arm, "%sHandThumb%d" % (side, i), thumb)
        for b in ("UpLeg", "Leg"):
            aim(arm, side + b, (0, 0, -1))


def export_fbx(arm, meshes, path):
    """T-posed FBX for Unity.  Unity builds the Humanoid avatar from the node
    transforms in the file, which are the pose at the moment of export."""
    t_pose(arm)
    for o in C.view_layer.objects:
        o.select_set(False)
    for o in [arm] + meshes:
        o.select_set(True)
    C.view_layer.objects.active = arm
    loc = arm.location.copy()
    arm.location = (0, 0, 0)
    C.view_layer.update()
    bpy.ops.export_scene.fbx(
        filepath=path, use_selection=True, object_types={"ARMATURE", "MESH"},
        apply_scale_options="FBX_SCALE_ALL", axis_up="Y", axis_forward="-Z",
        bake_space_transform=True, add_leaf_bones=False, use_armature_deform_only=True,
        bake_anim=False, mesh_smooth_type="OFF", use_tspace=False, path_mode="AUTO")
    arm.location = loc
    rest_pose(arm)


# ----------------------------------------------------------------- assembly
def make_proxies():
    """Rough stand-ins for the body under the clothes, for the cloth to fall
    against.  Never rendered, never exported."""
    at = Atlas()
    out = {}

    def done(b):
        return b

    t = Builder(at, "proxy_torso")
    t.loft([Zr(0.80, 0.150, 0.105), Zr(0.95, 0.150, 0.105), Zr(1.10, 0.168, 0.118, cy=-0.004),
            Zr(1.28, 0.196, 0.128), Zr(1.38, 0.200, 0.130, cy=0.004),
            Zr(1.425, 0.192, 0.124, cy=0.006), Zr(1.458, 0.160, 0.112, cy=0.004),
            Zr(1.482, 0.108, 0.108), Zr(1.60, 0.090, 0.090)], 14, "Skin",
           cap0="Skin", cap1="Skin")
    sd = Builder(at, "proxy_side")
    sd.loft([Zr(0.80, 0.140, 0.100), Zr(1.10, 0.150, 0.110), Zr(1.30, 0.162, 0.115),
             Zr(1.40, 0.150, 0.105), Zr(1.46, 0.100, 0.090)], 12, "Skin",
            cap0="Skin", cap1="Skin")
    S, E, wrist, d1, d2 = arm_axes()
    a = Builder(at, "proxy_arm")
    pts = [(S + d1 * 0.04, 0.044), (S + d1 * 0.15, 0.045), (E, 0.040), (E + d2 * 0.12, 0.036),
           (wrist, 0.022)]
    a.loft([Pr(c, pts[min(i + 1, 4)][0] - pts[max(i - 1, 0)][0], r, r)
            for i, (c, r) in enumerate(pts)], 8, "Skin", cap0="Skin", cap1="Skin")
    th = Builder(at, "proxy_thigh")
    th.loft([Zr(0.44, 0.056, 0.060, LEG_X, 0.008), Zr(0.52, 0.060, 0.066, LEG_X, 0.008),
             Zr(0.70, 0.076, 0.084, LEG_X, 0.006), Zr(0.92, 0.088, 0.094, LEG_X - 0.006, 0.004)],
            10, "Skin", cap0="Skin", cap1="Skin")
    at.pack()
    for b in (t, sd, a, th):
        o = b.to_object("")
        o.hide_render = True
        out[b.name[6:]] = o
    out["thigh_R"] = mirror_copy(out["thigh"], "proxy_thigh_R")
    out["thigh_R"].hide_render = True
    return out


def assemble(pal, index, proxies):
    name = "Tourist_" + pal["name"]
    print(name)
    ch = Character(pal, index)
    build_torso(ch)
    build_head(ch)
    build_hair(ch)
    build_hat(ch)
    build_sleeve(ch)
    build_hand(ch)
    build_legs(ch)
    build_gear(ch)
    pivot = Vector((0.0, HEAD_CY, HEAD_PIVOT_Z))
    for b in ch.parts.values():
        if b.head:
            b.scale(pivot, HEAD_SCALE)
    density = ch.atlas.pack()
    meta = {n: (b.free_island, b.attach, b.mirror, b.cloth_island) for n, b in ch.parts.items()}
    lining = ch.parts["shorts"].lining
    legs = ch.parts["shorts"].legs
    head_parts = {n for n, b in ch.parts.items() if b.head}
    obs = {n: b.to_object(name + "_") for n, b in ch.parts.items()}

    # flesh: fuse the clay into one skin
    organic(obs["head"], meta["head"][0], 0.0012 / DETAIL, 4, int(9000 * DETAIL))
    organic(obs["hand_L"], meta["hand_L"][0], 0.0007 / DETAIL, 9, int(7200 * DETAIL),
            quads=True)
    print("  hand: %d tris" % tri_count(obs["hand_L"]))
    # measure, don't eyeball: how much of the cuff opening does the hand fill?
    S_, E_, wrist_, d1_, d2_ = arm_axes()
    cu = Vector((0, 0, 1)).cross(d2_).normalized()
    cv = d2_.cross(cu)
    worst = 0.0
    for v in obs["hand_L"].data.vertices:
        w = v.co - E_
        f = w.dot(d2_)
        if CUFF[0][0] <= f <= CUFF[-1][0]:
            for (f0, a0, b0), (f1, a1, b1) in zip(CUFF, CUFF[1:]):
                if f0 <= f <= f1:
                    t = (f - f0) / (f1 - f0)
                    ry, rz = a0 + (a1 - a0) * t, b0 + (b1 - b0) * t
                    worst = max(worst, math.hypot(w.dot(cu) / ry, w.dot(cv) / rz))
    print("  hand fills %.0f%% of the cuff opening%s" %
          (worst * 100, "  ** CLIPPING **" if worst >= 1.0 else ""))

    # cloth: let the garments settle, then put everything worn on them back on
    if DO_CLOTH:
        binders = {t: Binder(obs[t]) for t in ("jacket", "shorts")}
        jk = obs["jacket"]
        isl = meta["jacket"][3]
        rim = isl.ctrl_v[14] - 1e-4
        # held: the elastic hem, the seam at the base of the collar, the collar's
        # top edge and its lining.  Everything between is free to fold.
        pins = {v.index: 1.0 for v in jk.data.vertices
                if v.co.z < 0.957 or 1.470 < v.co.z < 1.498 or v.co.z > 1.582}
        pins.update(isl.weights(lambda v: 1.0 if v >= rim else 0.0))
        simulate(jk, "jacket", pins, [proxies["torso"]], 0.045, 4.0, 1.5, 25)
        isl = meta["sleeve_L"][3]
        lo, hi = isl.ctrl_v[2], isl.ctrl_v[17]
        simulate(obs["sleeve_L"], "sleeve",
                 isl.weights(lambda v: 1.0 if v <= lo or v >= hi else 0.0),
                 [proxies["side"], proxies["arm"]], 0.05, 3.0, 1.0, 25)
        sh = obs["shorts"]
        # the waistband, up under the jacket, is held; legs and seat hang free
        simulate(sh, "shorts", {v.index: 1.0 for v in sh.data.vertices if v.co.z > 0.885},
                 [proxies["thigh"], proxies["thigh_R"], proxies["torso"]],
                 0.018, 6.0, 0.0, 22, mass=0.25)
        for n, (fi, attach, mir, ci) in meta.items():
            if attach and attach[0] == "soft":
                binders[attach[1]].soft(obs[n])
            elif attach:
                binders[attach[1]].rigid(obs[n], attach[2])

    for leg_isl, mirrored in legs:
        add_lining(obs["shorts"], leg_isl, lining, leg_isl.ctrl_v[3], flip=mirrored)

    # skin weights, worked out part by part while each part still knows what it is
    weights = {n: part_weights(n, obs[n], ch, meta[n][3], meta[n][1]) for n in obs}
    for n in list(obs):
        if meta[n][2]:
            other = n[:-1] + "R"
            obs[other] = mirror_copy(obs[n], name + "_" + other)
            weights[other] = mirror_weights(weights[n])

    def join(names, mesh_name):
        bm = bmesh.new()
        ws = []
        for n in names:
            bm.from_mesh(obs[n].data)
            ws += weights[n]
        me = D.meshes.new(mesh_name)
        bm.to_mesh(me)
        bm.free()
        o = D.objects.new(mesh_name, me)
        C.scene.collection.objects.link(o)
        return o, ws

    # Three meshes, because the game shows and hides them separately:
    #   _Head (with hair, hat, glasses) is hidden from its owner's first-person camera;
    #   _Arms (sleeves, hands, nails) is all the owner still sees of themself while
    #         carried by the Jailor - the game keeps any renderer with "arm" in its name;
    #   _Body is everything else.
    arm_parts = {n for n in obs if n.split("_")[0] in ("sleeve", "hand", "nails")}
    ob, body_w = join([n for n in obs if n not in head_parts and n not in arm_parts],
                      name + "_Body")
    arms, arms_w = join(sorted(arm_parts), name + "_Arms")
    head, head_w = join([n for n in obs if n in head_parts], name + "_Head")
    for o in obs.values():
        data = o.data
        D.objects.remove(o, do_unlink=True)
        D.meshes.remove(data)
    me = ob.data

    os.makedirs(TEX_DIR, exist_ok=True)
    ao = ""
    if DO_AO:
        ao = os.path.join(TEX_DIR, name + "_AO.png")
        if DO_PAINT:
            bake_ao([ob, arms, head], ao)
    hand_isl = meta["hand_L"][0]
    pos = os.path.join(tempfile.gettempdir(), name + "_handpos.npy")
    if DO_PAINT:
        bake_position(arms, pos, hand_isl.rect)
    hand_isl.extra = dict(role="hand", pos=pos, pos_scale=AO_SIZE / ATLAS)
    layout = dict(name=name, index=index, size=ATLAS, pad=PAD, density=density, font=FONT,
                  palette=full_palette(pal), brand=BRAND, ao=ao, hand=ch.hand,
                  islands=[i.to_json() for i in ch.atlas.unique])
    path = os.path.join(TEX_DIR, name + "_layout.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(layout, fh)
    arm = make_armature(name, skeleton(ch))
    skin(ob, arm, body_w)
    skin(arms, arm, arms_w)
    skin(head, arm, head_w)
    print("  %d tris (body %d + arms %d + head %d), %d bones, atlas %d px at %.0f px per metre" %
          (tri_count(ob) + tri_count(arms) + tri_count(head), tri_count(ob), tri_count(arms),
           tri_count(head), len(arm.data.bones), ATLAS, density))
    return dict(name=name, arm=arm, meshes=[ob, arms, head], hand=ch.hand), path


# ===================================================================== scene
for o in list(D.objects):
    D.objects.remove(o, do_unlink=True)
for blk in (D.meshes, D.materials, D.cameras, D.lights, D.images):
    for x in list(blk):
        if x.users == 0:
            blk.remove(x)

sc = C.scene
world = D.worlds.get("World") or D.worlds.new("World")
sc.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
world.light_settings.distance = 0.30        # reach of the baked contact shadows, metres

proxies = make_proxies()
SPACING = 1.15
chars, layouts = [], []
for i, pal in enumerate(PALETTES):
    for c in chars:                         # keep finished characters out of the next bake
        for o in c["meshes"]:
            o.hide_render = True
    ob, layout = assemble(pal, i + 1, proxies)
    chars.append(ob)
    layouts.append(layout)
for o in proxies.values():
    data = o.data
    D.objects.remove(o, do_unlink=True)
    D.meshes.remove(data)
for i, c in enumerate(chars):
    for o in c["meshes"]:
        o.hide_render = False
    c["arm"].location = ((i - 1.5) * SPACING, 0, 0)
    c["arm"].hide_render = True
hero = chars[0]

# paint the atlases (system Python, all four at once), then hook them up
if DO_PAINT:
    painter = os.path.join(ROOT_DIR, "paint_tourist_atlas.py")
    procs = [subprocess.Popen([PYTHON, painter, p], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) for p in layouts]
    for pr in procs:
        out = pr.communicate()[0]
        print(out.strip())
        if pr.returncode:
            raise SystemExit("texture painter failed")
for c in chars:
    mat = make_material(c["name"])
    for o in c["meshes"]:
        o.data.materials.append(mat)

if DO_EXPORT:
    os.makedirs(EXPORT_DIR, exist_ok=True)
    for c in chars:
        path = os.path.join(EXPORT_DIR, c["name"] + ".fbx")
        export_fbx(c["arm"], c["meshes"], path)
        print("exported", path)

# ------------------------------------------------------------------- render
for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
    try:
        sc.render.engine = eng
        break
    except Exception:
        continue
sc.render.image_settings.file_format = "PNG"
try:
    sc.eevee.taa_render_samples = 64
except Exception:
    pass
try:
    sc.view_settings.view_transform = "Standard"
except Exception:
    pass

rig = D.objects.new("LightRig", None)
sc.collection.objects.link(rig)


def light(name, kind, loc, rot, energy, size=3.0, color=(1, 1, 1)):
    ld = D.lights.new(name, kind)
    ld.energy, ld.color = energy, color
    if kind == "AREA":
        ld.size = size
    elif kind == "SPOT":
        ld.spot_size, ld.spot_blend, ld.shadow_soft_size = math.radians(size), 0.35, 0.02
    o = D.objects.new(name, ld)
    o.location, o.rotation_euler = loc, [math.radians(a) for a in rot]
    sc.collection.objects.link(o)
    o.parent = rig
    return o


studio = [light("Key", "AREA", (-2.3, -3.1, 3.5), (48, 0, -36), 230, 2.2),
          light("Fill", "AREA", (3.0, -2.6, 1.5), (78, 0, 48), 55, 3.5),
          light("Rim", "AREA", (0.4, 3.6, 2.8), (126, 0, 184), 150),
          light("Bounce", "AREA", (0.0, -1.6, -1.1), (-20, 0, 0), 20, 4.0)]
# "in the maze" lighting: one teammate's flashlight and almost nothing else
torch = light("Torch", "SPOT", (0.9, -3.2, 1.45), (88, 0, 16), 900, 38, (1.0, 0.93, 0.80))

floor_me = D.meshes.new("Floor")
floor_me.from_pydata([(-9, -9, 0), (9, -9, 0), (9, 5, 0), (-9, 5, 0),
                      (-9, 5, 8), (9, 5, 8)], [], [(0, 1, 2, 3), (3, 2, 5, 4)])
floor = D.objects.new("Floor", floor_me)
sc.collection.objects.link(floor)
fm = D.materials.new("Floor")
fm.use_nodes = True
fm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.20, 0.20, 0.21, 1)
fm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
floor_me.materials.append(fm)

cam_d = D.cameras.new("Cam")
cam = D.objects.new("Cam", cam_d)
sc.collection.objects.link(cam)
sc.camera = cam


def shot(name, target, yaw, dist, lens=85.0, res=(800, 1100), mood=False, pitch=0.0):
    a = math.radians(yaw)
    floor.rotation_euler = (0, 0, 0 if mood else a)
    rig.rotation_euler = (0, 0, 0 if mood else a)
    rig.location = (target[0], target[1], 0)
    for l in studio:
        l.hide_render = mood
    torch.hide_render = not mood
    bg.inputs[0].default_value = (0.02, 0.022, 0.03, 1) if mood else (0.34, 0.34, 0.36, 1)
    bg.inputs[1].default_value = 0.25 if mood else 0.5
    cam_d.lens = lens
    p = math.radians(pitch)
    cam.location = (target[0] + math.sin(a) * dist * math.cos(p),
                    target[1] - math.cos(a) * dist * math.cos(p),
                    target[2] + math.sin(p) * dist)
    cam.rotation_euler = (PI * 0.5 - p, 0.0, a)
    sc.render.resolution_x, sc.render.resolution_y = res
    C.view_layer.update()
    sc.render.filepath = os.path.join(PREVIEW, name)
    bpy.ops.render.render(write_still=True)
    print("  render:", name)


def solo(c):
    for q in chars:
        for o in q["meshes"]:
            o.hide_render = c is not None and q is not c


PALM_R = _palm_normal()


def close_hand(c, side, mcp, pip, dip, oppose, thumb, label):
    # oppose: how far (0..1) the thumb swings toward the forefinger; thumb: the bend
    # of its two end joints, degrees
    """Close a hand the way a hand closes.  Each finger bends most at its
    middle joint, a fair amount at the knuckle and least at the tip; fingers
    toward the little finger close a bit more.  The thumb first swings across
    in front of the palm (opposition), then bends over the fingers.
    Every bone turns about its own hinge: (bone x palm normal) for a finger,
    (bone x thumb-pad normal) for the thumb, so a positive angle always closes.
    Prints measurements, because a hand that bends the wrong way is easy to
    wave through in a render."""
    arm, hand = c["arm"], c["hand"]
    sx = 1.0 if side == "Left" else -1.0
    h3 = Matrix([hand["xf"][i * 4:i * 4 + 4] for i in range(4)]).to_3x3()

    def rest(v):            # a hand-space direction, in armature space, at rest
        w = h3 @ Vector(v)
        w.x *= sx
        return w.normalized()

    hb = arm.pose.bones[BONE + side + "Hand"]
    R = (hb.matrix @ hb.bone.matrix_local.inverted()).to_3x3()
    palm = (R @ rest((0, 0, -1))).normalized()
    palm_mid = hb.head.lerp(hb.tail, 0.55) + palm * 0.012
    for n, f in enumerate(FINGERS):
        more = 1.0 + 0.05 * n
        # ONE hinge per finger, taken before anything bends.  Working it out again
        # from each bone as it curls goes wrong: past 90 degrees (bone x palm)
        # changes sign and the outer joints fold backwards.
        k = arm.pose.bones[BONE + "%sHand%s1" % (side, f)]
        hinge = (k.tail - k.head).cross(palm).normalized()
        for i, ang in ((1, mcp), (2, pip), (3, dip)):
            turn(arm, "%sHand%s%d" % (side, f, i), hinge, ang * more)
    # thumb.  Three moves, as in a real hand: swing across toward the forefinger,
    # turn on its own axis until the pad (not the nail) faces the fingers, then bend
    # the two end joints toward that pad.
    tp = [Vector(p) for p in hand["digits"][4]["pts"]]
    d = (tp[2] - tp[1]).normalized()
    u = Vector((0, 0, 1)).cross(d).normalized()
    pad0 = rest(-(Matrix.Rotation(hand["digits"][4]["roll"], 3, d) @ d.cross(u)))
    ix = arm.pose.bones[BONE + side + "HandIndex2"]
    md = arm.pose.bones[BONE + side + "HandMiddle2"]
    fingers_mid = md.head.lerp(md.tail, 0.5)
    target = ix.head.lerp(ix.tail, 0.5) + palm * 0.016
    t1 = arm.pose.bones[BONE + side + "HandThumb1"]
    axis, angle = (t1.tail - t1.head).rotation_difference(target - t1.head).to_axis_angle()
    turn(arm, side + "HandThumb1", axis, math.degrees(angle) * oppose)

    def pad_now(pb):
        return ((pb.matrix @ pb.bone.matrix_local.inverted()).to_3x3() @ pad0).normalized()
    tdir = (t1.tail - t1.head).normalized()
    pad, want = pad_now(t1), fingers_mid - t1.tail
    pad = (pad - tdir * pad.dot(tdir)).normalized()
    want = (want - tdir * want.dot(tdir)).normalized()
    twist = math.atan2(pad.cross(want).dot(tdir), pad.dot(want))
    turn(arm, side + "HandThumb1", tdir, math.degrees(twist) * 0.8)
    hinge = tdir.cross(pad_now(t1)).normalized()
    for i, ang in ((2, thumb[0]), (3, thumb[1])):
        turn(arm, "%sHandThumb%d" % (side, i), hinge, ang)
    gap = [(arm.pose.bones[BONE + "%sHand%s3" % (side, f)].tail - palm_mid).length for f in FINGERS]
    t3 = arm.pose.bones[BONE + side + "HandThumb3"]
    reach = min((t3.tail - b.head.lerp(b.tail, 0.5)).length for b in (ix, md))
    nail_out = pad_now(t3).dot((fingers_mid - t3.tail).normalized())   # +1 = pad squarely on the fingers
    bad = label == "fist" and (max(gap) > 0.045 or reach > 0.045) or nail_out < 0.2
    print("  %s %s: fingertips %s mm from the middle of the palm, thumb tip %.0f mm from the "
          "nearest finger, thumb pad faces the fingers %.2f (1 = squarely)%s"
          % (side, label, ", ".join("%.0f" % (g * 1000) for g in gap), reach * 1000, nail_out,
             "  ** NOT CLOSING PROPERLY **" if bad else ""))


def pose_action(c):
    """Mid-stride, torch gripped in the left hand, right hand in a fist,
    looking over the shoulder - exercises shoulder, elbow, wrist, fingers,
    hip, knee, ankle, spine and neck in one picture.
    (A positive turn about +X swings a hanging limb BACKWARD.)"""
    arm = c["arm"]
    rest_pose(arm)
    X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    turn(arm, "Spine1", Z, 12)
    turn(arm, "Spine2", Z, 8)
    turn(arm, "Head", Z, -32)
    turn(arm, "Head", X, -8)
    turn(arm, "LeftArm", X, -58)                # arm swings forward and up
    turn(arm, "LeftForeArm", X, -52)
    turn(arm, "LeftHand", X, -10)
    turn(arm, "RightArm", X, 20)
    turn(arm, "RightForeArm", X, -28)
    close_hand(c, "Left", 48, 62, 30, 0.55, (14, 22), "grip")
    close_hand(c, "Right", 78, 98, 58, 0.92, (26, 40), "fist")
    turn(arm, "LeftUpLeg", X, -36)
    turn(arm, "LeftLeg", X, 44)
    turn(arm, "RightUpLeg", X, 18)
    turn(arm, "RightLeg", X, 16)
    turn(arm, "RightFoot", X, -18)


def pose_crouch(c):
    arm = c["arm"]
    rest_pose(arm)
    X = (1, 0, 0)
    hips = arm.pose.bones[BONE + "Hips"]
    hips.matrix = Matrix.Translation((0, 0.06, -0.33)) @ hips.matrix
    C.view_layer.update()
    turn(arm, "Spine", X, -18)
    turn(arm, "Spine2", X, -10)
    turn(arm, "Head", X, 20)
    for side in ("Left", "Right"):
        turn(arm, side + "UpLeg", X, -86)
        turn(arm, side + "Leg", X, 118)
        turn(arm, side + "Foot", X, -32)
        turn(arm, side + "Arm", X, -34)
        turn(arm, side + "ForeArm", X, -58)


if DO_RENDER:
    os.makedirs(PREVIEW, exist_ok=True)
    hx = hero["arm"].location.x
    body = (hx, 0, 0.93)
    sq = (1000, 1000)
    solo(hero)
    shot("tourist_front", body, 0, 7.4)
    shot("tourist_threequarter", body, 35, 7.4)
    shot("tourist_side", body, 90, 7.4)
    shot("tourist_back", body, 180, 7.4)
    # close-ups for judging form, fabric, stitching and print
    shot("tourist_cu_chest", (hx + 0.02, 0, 1.25), 14, 1.9, lens=70, res=sq, pitch=4)
    shot("tourist_cu_back", (hx, 0, 1.25), 195, 2.2, lens=70, res=sq, pitch=4)
    shot("tourist_cu_arm", (hx + 0.36, -0.02, 1.18), 62, 1.9, lens=70, res=sq, pitch=4)
    shot("tourist_cu_hand", (hx + 0.56, -0.11, 0.95), 62, 0.62, lens=70, res=sq, pitch=8)
    shot("tourist_cu_palm", (hx - 0.56, -0.11, 0.95), 66, 0.62, lens=70, res=sq, pitch=4)
    shot("tourist_cu_hand2", (hx + 0.56, -0.11, 0.95), 120, 0.62, lens=70, res=sq, pitch=20)
    shot("tourist_cu_cuff", (hx + 0.53, -0.08, 1.00), 10, 0.55, lens=70, res=sq, pitch=-18)
    shot("tourist_cu_cuff2", (hx + 0.53, -0.08, 1.00), 205, 0.55, lens=70, res=sq, pitch=-10)
    shot("tourist_cu_legs", (hx, 0, 0.36), 28, 2.4, lens=70, res=sq, pitch=12)
    for o in chars:
        solo(o)
        tag = o["name"].split("_")[1]
        x = o["arm"].location.x
        shot("tourist_head_%s" % tag, (x, 0, 1.63), 28, 2.9, lens=100, res=(700, 700), pitch=2)
        shot("tourist_hair_%s" % tag, (x, 0.02, 1.65), 142, 1.25, lens=70, res=(800, 800),
             pitch=8)
    solo(chars[1])
    shot("tourist_cu_ear", (chars[1]["arm"].location.x + 0.10, 0.0, 1.645), 78, 0.95, lens=70,
         res=sq, pitch=3)
    solo(None)
    shot("tourist_lineup", (0, 0, 0.93), 0, 9.5, lens=70, res=(1600, 1000), pitch=3)
    shot("tourist_lineup_34", (0, 0, 0.93), 32, 10.5, lens=70, res=(1600, 1000), pitch=6)
    shot("tourist_lineup_back", (0, 0, 0.93), 180, 9.5, lens=70, res=(1600, 1000), pitch=3)
    shot("tourist_lineup_dark", (0, 0, 0.93), 14, 9.5, lens=70, res=(1600, 1000),
         mood=True, pitch=3)

if DO_RENDER and DO_POSES:
    # the rig, tried out: each pose from the front and the back, then close-ups
    arm = hero["arm"]
    solo(hero)

    def at(bone, t=1.0):
        pb = arm.pose.bones[BONE + bone]
        p = pb.head.lerp(pb.tail, t)
        return (hx + p.x, p.y, p.z)
    for tag, fn, tz in (("tpose", lambda c: t_pose(c["arm"]), 0.93), ("action", pose_action, 0.93),
                        ("crouch", pose_crouch, 0.72)):
        fn(hero)
        shot("tourist_pose_%s_front" % tag, (hx, 0, tz), 20, 7.6, res=(1000, 1100))
        shot("tourist_pose_%s_back" % tag, (hx, 0, tz), 200, 7.6, res=(1000, 1100))
    pose_action(hero)
    shot("tourist_pose_action_arm", (hx + 0.25, -0.30, 1.25), 70, 2.4, lens=70, res=sq, pitch=5)
    for i, (yaw, pitch) in enumerate(((-75, 8), (-165, 8), (-120, -25), (-20, 35))):
        shot("tourist_pose_fist_%d" % i, at("RightHand", 1.2), yaw, 0.55, lens=70, res=sq, pitch=pitch)
    for i, (yaw, pitch) in enumerate(((60, 8), (150, 10), (-30, 20))):
        shot("tourist_pose_grip_%d" % i, at("LeftHand", 1.2), yaw, 0.55, lens=70, res=sq, pitch=pitch)
    shot("tourist_pose_action_shorts", (hx, -0.05, 0.74), 15, 2.0, lens=70, res=sq, pitch=4)
    shot("tourist_pose_action_seat", (hx, 0.05, 0.80), 190, 1.9, lens=70, res=sq, pitch=4)
    shot("tourist_pose_action_seat2", (hx, 0.05, 0.80), 140, 1.9, lens=70, res=sq, pitch=4)
    rest_pose(arm)
    shot("tourist_pose_rest_seat", (hx, 0.05, 0.80), 190, 1.9, lens=70, res=sq, pitch=4)
    shot("tourist_pose_rest_shorts", (hx, -0.05, 0.74), 15, 2.0, lens=70, res=sq, pitch=4)
    shot("tourist_pose_rest_under", (hx, 0.0, 0.74), 15, 1.6, lens=70, res=sq, pitch=-38)
    t_pose(arm)
    shot("tourist_pose_tpose_shoulder", (hx + 0.25, 0, 1.38), 25, 2.2, lens=70, res=sq, pitch=14)
    rest_pose(arm)
    solo(None)

if DO_SAVE:
    blend = os.path.join(ROOT_DIR, "Tourist.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
    print("saved", blend)
print("BUILD DONE")
