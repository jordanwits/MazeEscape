# ---------------------------------------------------------------------------
# Texture painter for the tour-group characters.  Runs under SYSTEM Python
# (needs numpy + Pillow, which Blender's Python does not ship):
#     python paint_tourist_atlas.py <layout.json>
# build_tourist.py writes the layout (one rectangle per UV island, with its
# real-world size and which material each strip of it is) and calls this.
#
# Output next to the layout:  <name>_BaseColor.png  (sRGB)
#                             <name>_Normal.png     (tangent space, +Y up)
#                             <name>_ORM.png        (R = occlusion, G = roughness, B = metallic)
#
# Everything is painted in real units: each island knows its width/height in
# metres, so a 2 mm weave is 2 mm on the sleeve and on the hat alike.  Arrays
# are indexed [row, col] with row 0 at the BOTTOM (v up); flipped on save.
# ---------------------------------------------------------------------------
import sys, json, math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TAU = math.pi * 2.0
NORMAL_STRENGTH = 1.6          # fabric relief is exaggerated a little so it reads
MIN_PX_PER_PERIOD = 4.5        # weaves coarsen rather than alias when texels run out
AO_IN_COLOUR = 0.60            # how much of the baked contact shadow darkens the colour map
FONT_PATH = None
HAND = None                    # joint positions of the left hand, from the build


# ------------------------------------------------------------------- colour
def to_srgb(lin):
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def to_linear(srgb):
    srgb = np.clip(srgb, 0.0, 1.0)
    return np.where(srgb <= 0.04045, srgb / 12.92, np.power((srgb + 0.055) / 1.055, 2.4))


def srgb8(rgb_lin):
    return tuple(int(round(float(c) * 255)) for c in to_srgb(np.array(rgb_lin, dtype=np.float64)))


# -------------------------------------------------------------------- noise
_tables = {}


def _lattice(seed, nx):
    key = (seed, nx)
    if key not in _tables:
        _tables[key] = np.random.default_rng(seed * 7919 + nx).random((257, nx), dtype=np.float32)
    return _tables[key]


def vnoise(x, y, seed, nx):
    """Value noise in [-1, 1], periodic in x with period nx lattice cells."""
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    fx = fx * fx * (3 - 2 * fx)
    fy = fy * fy * (3 - 2 * fy)
    T = _lattice(seed, nx)
    xa, xb = x0 % nx, (x0 + 1) % nx
    ya, yb = y0 % 257, (y0 + 1) % 257
    a = T[ya, xa] * (1 - fx) + T[ya, xb] * fx
    b = T[yb, xa] * (1 - fx) + T[yb, xb] * fx
    return (a * (1 - fy) + b * fy) * 2 - 1


def frac(t):
    return t - np.floor(t)


def tri(t):
    """Triangle wave, 0..1..0 over one unit."""
    return 1.0 - np.abs(frac(t) * 2.0 - 1.0)


def pulse(t, width):
    """Soft line at every integer t; width is in units of t."""
    d = frac(t + 0.5) - 0.5
    return np.exp(-(d / width) ** 2)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


class Ctx:
    """One island's pixel grid plus its real-world scale."""

    def __init__(self, isl, U, V, palette, seed):
        self.isl, self.U, self.V, self.pal, self.seed = isl, U, V, palette, seed
        self.W, self.H = isl["W"], isl["H"]
        self.ppm_u = isl["rect"][2] / self.W
        self.ppm_v = isl["rect"][3] / self.H
        self.shape = U.shape

    def cyc(self, period, mult=1):
        """(x, y) in weave periods; x wraps cleanly round the island."""
        period = max(period, MIN_PX_PER_PERIOD / min(self.ppm_u, self.ppm_v))
        reps = max(mult, int(round(self.W / period / mult)) * mult)
        return self.U * reps, self.V * (self.H / period)

    def fbm(self, scale, octaves=3, seed=0, ay=1.0):
        nx = max(2, int(round(self.W / scale)))
        fy = self.H / (scale * ay)
        tot = np.zeros(self.shape, np.float32)
        amp, norm = 1.0, 0.0
        for o in range(octaves):
            tot += amp * vnoise(self.U * nx, self.V * fy * (2 ** o),
                                self.seed + seed * 31 + o * 13, nx)
            norm += amp
            amp *= 0.5
            nx *= 2
        return tot / norm

    def face0(self):
        """Position across the first face of a strap (0..1), and a mask for it."""
        u0, u1 = self.isl["U"][0], self.isl["U"][1]
        a = (self.U - u0) / max(u1 - u0, 1e-6)
        return a, (a >= 0.0) & (a <= 1.0)


# ------------------------------------------------------------------ fabrics
# Each returns dict(mult=albedo multiplier, h=height in metres, rough, metal)
# and optionally rgb= to override the slot colour outright.
def f_flat(c, rough=0.85, metal=0.0):
    z = np.zeros(c.shape, np.float32)
    return dict(mult=z + 1.0, h=z, rough=z + rough, metal=z + metal)


def f_nylon(c):
    """Ripstop windbreaker shell: fine plain weave, a raised grid thread every
    fifth pick, and the crinkle a thin nylon jacket never loses."""
    cx, cy = c.cyc(0.0019, 3)
    w = np.cos(TAU * cx) * np.cos(TAU * cy)
    g = np.maximum(pulse(cx / 3, 0.10), pulse(cy / 3, 0.10))
    wr = c.fbm(0.060, 4, seed=1)
    wr = np.sign(wr) * np.abs(wr) ** 0.8
    fold = 1.0 - np.abs(c.fbm(0.11, 3, seed=5, ay=0.6))        # sharp creases
    mott = c.fbm(0.14, 2, seed=2)
    # the big folds are real geometry now (cloth simulation); this is only the
    # fine crinkle that sits on top of them
    h = 0.000055 * w + 0.000045 * g + 0.0006 * wr + 0.0006 * fold ** 3
    mult = 1.0 + 0.085 * w + 0.030 * g + 0.06 * mott + 0.05 * wr
    return dict(mult=mult, h=h, rough=0.52 - 0.05 * g + 0.06 * mott, metal=mult * 0)


def f_twill(c):
    """Cotton twill for the cargo shorts: diagonal ribs, washed-out mottling."""
    cx, cy = c.cyc(0.0020)
    d = np.sin(TAU * (cx + cy))
    slub = c.fbm(0.004, 2, seed=3, ay=12.0)
    mott = c.fbm(0.10, 3, seed=4)
    wr = c.fbm(0.085, 3, seed=6)
    h = 0.00010 * d + 0.00002 * slub + 0.0005 * wr
    mult = 1.0 + 0.11 * d + 0.025 * slub + 0.09 * mott + 0.04 * wr
    z = np.zeros(c.shape, np.float32)
    return dict(mult=mult, h=h, rough=z + 0.92, metal=z)


def f_rib(c, period=0.0042, depth=0.00045):
    """Rib knit: cords running along the island, tiny knit stitches on each."""
    cx, cy = c.cyc(period)
    rib = np.abs(np.sin(math.pi * cx)) ** 0.7
    st = np.sin(TAU * (cy * 1.6 + 0.6 * tri(cx)))
    fuzz = c.fbm(0.0025, 2, seed=7)
    h = depth * rib + 0.00007 * st * rib + 0.00003 * fuzz
    mult = 0.80 + 0.22 * rib + 0.05 * st * rib + 0.05 * fuzz
    z = np.zeros(c.shape, np.float32)
    return dict(mult=mult, h=h, rough=z + 0.95, metal=z)


def f_sock(c):
    return f_rib(c, 0.0036, 0.00035)


def f_canvas(c, period=0.0026, amp=1.0):
    """Cotton canvas (hats): coarse plain weave with slubby threads."""
    cx, cy = c.cyc(period)
    w = np.cos(TAU * cx) * np.cos(TAU * cy)
    slub = c.fbm(0.003, 2, seed=8, ay=14.0) + c.fbm(0.045, 2, seed=9, ay=0.07)
    mott = c.fbm(0.08, 3, seed=10)
    h = amp * (0.00009 * w + 0.00004 * slub) + 0.0005 * mott
    mult = 1.0 + amp * (0.09 * w + 0.05 * slub) + 0.08 * mott
    z = np.zeros(c.shape, np.float32)
    return dict(mult=mult, h=h, rough=z + 0.93, metal=z)


def f_cordura(c):
    return f_canvas(c, 0.0022, 1.3)


def f_grosgrain(c):
    """Ribbed hat band."""
    cx, cy = c.cyc(0.0016)
    r = np.sin(TAU * cx)
    z = np.zeros(c.shape, np.float32)
    return dict(mult=1.0 + 0.10 * r, h=0.00007 * r, rough=z + 0.7, metal=z)


def f_webbing(c):
    """Woven strap: herringbone ribs."""
    cx, cy = c.cyc(0.0019)
    r = np.sin(TAU * (cx + 0.9 * tri(cy * 0.25)))
    z = np.zeros(c.shape, np.float32)
    return dict(mult=1.0 + 0.16 * r, h=0.00009 * r, rough=z + 0.8, metal=z)


def f_mesh(c):
    """Sneaker mesh panel: staggered holes."""
    cx, cy = c.cyc(0.0044, 2)
    m = np.cos(TAU * (cx + cy) * 0.5) * np.cos(TAU * (cx - cy) * 0.5)
    hole = smoothstep(0.05, 0.60, m)
    z = np.zeros(c.shape, np.float32)
    return dict(mult=1.0 - 0.55 * hole + 0.04 * c.fbm(0.03, 2, seed=11),
                h=-0.00050 * hole, rough=z + 0.9, metal=z)


def f_leather(c, rough=0.48):
    n = c.fbm(0.0035, 3, seed=12)
    cr = 1.0 - np.abs(c.fbm(0.012, 2, seed=13))
    z = np.zeros(c.shape, np.float32)
    return dict(mult=1.0 + 0.05 * n - 0.10 * cr ** 6, h=0.00006 * n - 0.00012 * cr ** 6,
                rough=z + rough + 0.08 * n, metal=z)


def f_rubber(c):
    n = c.fbm(0.0028, 3, seed=14)
    scuff = c.fbm(0.03, 3, seed=15)
    z = np.zeros(c.shape, np.float32)
    return dict(mult=1.0 + 0.04 * n - 0.10 * np.clip(scuff, 0, 1), h=0.00005 * n,
                rough=z + 0.78, metal=z)


def f_skin(c):
    pore = c.fbm(0.0020, 3, seed=16)
    tone = c.fbm(0.045, 3, seed=17)
    blotch = c.fbm(0.012, 2, seed=20)
    z = np.zeros(c.shape, np.float32)
    # skin is never one colour: redder and yellower patches, darker pores
    mult = np.stack([1.0 + 0.06 * tone + 0.03 * blotch,
                     1.0 + 0.00 * tone - 0.03 * pore - 0.02 * blotch,
                     1.0 - 0.05 * tone - 0.04 * pore - 0.03 * blotch], axis=-1)
    return dict(mult=mult, h=0.000030 * pore + 0.00003 * blotch,
                rough=z + 0.56 + 0.07 * pore, metal=z)


def f_hair(c):
    s = c.fbm(0.0022, 3, seed=18, ay=30.0)
    z = np.zeros(c.shape, np.float32)
    return dict(mult=1.0 + 0.32 * s, h=0.00028 * s, rough=z + 0.42, metal=z)


def f_reflective(c):
    cx, cy = c.cyc(0.0015, 2)
    m = np.cos(TAU * (cx + cy) * 0.5) * np.cos(TAU * (cx - cy) * 0.5)
    z = np.zeros(c.shape, np.float32)
    return dict(mult=1.0 + 0.14 * m, h=0.00003 * m, rough=z + 0.26 + 0.05 * m, metal=z + 0.6)


def f_metal(c):
    s = c.fbm(0.0012, 2, seed=19, ay=40.0)
    z = np.zeros(c.shape, np.float32)
    return dict(mult=1.0 + 0.08 * s, h=z, rough=z + 0.34 + 0.06 * s, metal=z + 0.9)


def f_plastic(c):
    return f_flat(c, 0.32)


def f_lens(c):
    return f_flat(c, 0.06, 0.7)


def f_zip(c):
    """Zip on a strap island: metal teeth interlocking down the middle of a
    woven tape.  The first face of the strap is the outside."""
    a, on = c.face0()
    m = c.V * c.H / 0.0036
    t = frac(m)
    left = (a > 0.27) & (a < 0.57) & (t < 0.56)
    right = (a > 0.43) & (a < 0.73) & (t >= 0.5) | ((a > 0.43) & (a < 0.73) & (t < 0.06))
    teeth = (left | right) & on
    tape = f_webbing(c)
    rgb = np.empty(c.shape + (3,), np.float32)
    tape_col = np.array(c.pal["JacketTrim"], np.float32) * 0.8 + 0.01
    rgb[...] = tape_col * tape["mult"][..., None]
    rgb[teeth] = np.array(c.pal["Zipper"], np.float32) * 1.25
    edge = np.minimum(np.abs(t - 0.28), 0.28) / 0.28
    h = tape["h"] + np.where(teeth, 0.0007 * (0.6 + 0.4 * edge), 0.0)
    return dict(rgb=rgb, mult=tape["mult"], h=h,
                rough=np.where(teeth, 0.30, 0.8).astype(np.float32),
                metal=np.where(teeth, 0.9, 0.0).astype(np.float32))


def f_lanyard(c):
    """Printed lanyard: ribbed ribbon with the brand repeating along it."""
    out = f_webbing(c)
    out["mult"] = 1.0 + (out["mult"] - 1.0) * 0.5
    a, on = c.face0()
    u0, u1 = c.isl["U"][0], c.isl["U"][1]
    face_px = max(4, int(round((u1 - u0) * c.isl["rect"][2])))
    strap_w = (u1 - u0) * c.W                                 # metres
    iso_w = max(6, int(round(strap_w * c.ppm_v)))             # strap width in v-pixels
    cap = iso_w * 0.50
    txt = wordmark(c.isl["_brand"], cap * 1.05)
    arrow = emblem_mask(int(cap * 1.5))
    gap = int(cap * 1.6)
    tile = np.zeros((iso_w, txt.shape[1] + arrow.shape[1] + gap * 2), np.float32)
    paste(tile, arrow, gap // 2 + arrow.shape[1] // 2, iso_w // 2)
    paste(tile, txt, gap + arrow.shape[1] + txt.shape[1] // 2 + gap // 2, iso_w // 2)
    tile = rot_ccw(tile)                                      # baseline runs along v
    tile = resize(tile, face_px, tile.shape[0])
    rows = c.shape[0]
    col = np.tile(tile, (rows // tile.shape[0] + 2, 1))[:rows]
    m = np.zeros(c.shape, np.float32)
    pad = c.isl["_pad"]
    x0 = pad + int(round(u0 * c.isl["rect"][2]))
    m[:, x0:x0 + face_px] = col[:, :max(0, min(face_px, c.shape[1] - x0))]
    out["print"] = m
    return out


FABRIC = dict(
    Jacket=f_nylon, JacketYoke=f_nylon, JacketTrim=f_rib, Reflective=f_reflective,
    Zipper=f_metal, Shorts=f_twill, ShortsDark=f_twill, Skin=f_skin, Hair=f_hair,
    Hat=f_canvas, HatBand=f_grosgrain, Lens=f_lens, Frame=f_plastic, Sock=f_sock,
    SockStripe=f_sock, Shoe=f_mesh, ShoeAccent=f_leather, Sole=f_rubber,
    Pack=f_cordura, PackTrim=f_webbing, Lanyard=f_webbing, Badge=f_plastic,
    Nail=f_plastic, Outsole=f_rubber,
    BadgeHeader=f_plastic, BadgeDark=f_plastic, Camera=f_leather, Inside=f_flat,
    zip=f_zip, lanyard=f_lanyard, nylon=f_nylon,
)
# f_nail is defined further down, with the rest of the hand painting


# --------------------------------------------------------------------- text
def font(size, weight=800):
    f = ImageFont.truetype(FONT_PATH, max(4, int(round(size))))
    try:
        axes = f.get_variation_axes()
        vals = []
        for ax in axes:
            name = ax.get("name", b"")
            name = name.decode() if isinstance(name, bytes) else str(name)
            if "eight" in name:
                vals.append(min(max(weight, ax["minimum"]), ax["maximum"]))
            else:
                vals.append(ax["default"])
        f.set_variation_by_axes(vals)
    except Exception:
        pass
    return f


CAP_HEIGHT = 0.727        # Inter: cap height as a fraction of the em


def text_mask(text, cap_px, weight=800, tracking=0.0):
    """Float mask [rows up, cols] of the text, cropped to its ink."""
    f = font(cap_px / CAP_HEIGHT, weight)
    adv = [f.getlength(ch) + tracking for ch in text]
    w = int(sum(adv) + cap_px * 2)
    h = int(cap_px * 3)
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    x = cap_px
    for ch, a in zip(text, adv):
        d.text((x, cap_px), ch, font=f, fill=255)
        x += a
    box = img.getbbox()
    if box:
        img = img.crop(box)
    return np.asarray(img, np.float32)[::-1] / 255.0


def icon_mask(size):
    """The Detour Tours mark: a road arrow that jogs sideways on its way up."""
    s = max(8, int(size))
    k = 4
    S = s * k
    img = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(img)
    lw = int(S * 0.15)
    pts = [(0.24, 0.97), (0.24, 0.64), (0.70, 0.64), (0.70, 0.34)]
    d.line([(x * S, y * S) for x, y in pts], fill=255, width=lw, joint="curve")
    for x, y in pts[1:3]:
        d.ellipse([x * S - lw / 2, y * S - lw / 2, x * S + lw / 2, y * S + lw / 2], fill=255)
    d.polygon([(0.70 * S, 0.03 * S), (0.47 * S, 0.36 * S), (0.93 * S, 0.36 * S)], fill=255)
    img = img.resize((s, s), Image.LANCZOS)
    return np.asarray(img, np.float32)[::-1] / 255.0


def emblem_mask(size):
    """The sportswear brand's mark: a sun going down behind a horizon line.
    Deliberately no stripes, bars-in-a-row, leaves or triangles."""
    s = max(8, int(size))
    k = 4
    S = s * k
    img = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(img)
    r = 0.36 * S
    cx, base = 0.5 * S, 0.66 * S
    d.pieslice([cx - r, base - r, cx + r, base + r], 180, 360, fill=255)
    d.rounded_rectangle([0.04 * S, 0.74 * S, 0.96 * S, 0.86 * S], radius=0.06 * S, fill=255)
    img = img.resize((s, s), Image.LANCZOS)
    return np.asarray(img, np.float32)[::-1] / 255.0


def wordmark(text, cap_px):
    """The brand name: heavy lower case, set tight."""
    return text_mask(text, cap_px, weight=900, tracking=-cap_px * 0.03)


def paste(dst, src, cx, cy, mode="max"):
    """Drop src centred at (cx, cy) in dst (both [rows up, cols])."""
    h, w = src.shape[:2]
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    sx0, sy0 = max(0, -x0), max(0, -y0)
    sx1, sy1 = min(w, dst.shape[1] - x0), min(h, dst.shape[0] - y0)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    region = dst[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1]
    np.maximum(region, src[sy0:sy1, sx0:sx1], out=region)


def rot_ccw(m, k=1):
    """Rotate a [rows up, cols] array 90 degrees counter-clockwise, k times."""
    for _ in range(k % 4):
        m = m.T[:, ::-1]
    return np.ascontiguousarray(m)


def resize(m, w, h):
    img = Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8))
    return np.asarray(img.resize((max(1, int(w)), max(1, int(h))), Image.LANCZOS),
                      np.float32) / 255.0


def logo_mask(kind, px_h, text):
    """Composite marks, isotropic, px_h tall."""
    px_h = max(8, int(px_h))
    if kind == "icon":
        return icon_mask(px_h)
    if kind == "emblem":
        return emblem_mask(px_h)
    if kind == "pocket":                                  # stitched outline of a patch pocket
        k = 3
        W, H = int(px_h * 0.95) * k, px_h * k
        img = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(img)
        lw = max(2, int(H * 0.011))
        m = int(H * 0.04)
        d.rounded_rectangle([m, m, W - m, H - m], radius=int(H * 0.10), outline=255, width=lw)
        d.rectangle([m, m, W - m, m + int(H * 0.12)], outline=255, width=lw)   # hemmed opening
        a = np.asarray(img, np.float32) / 255.0
        yy, xx = np.mgrid[0:H, 0:W]
        dash = max(4, int(H * 0.030))
        a *= (((xx + yy) // dash) % 3 != 0)               # break the line into stitches
        img = Image.fromarray((a * 255).astype(np.uint8)).resize((W // k, H // k), Image.LANCZOS)
        return np.asarray(img, np.float32)[::-1] / 255.0
    if kind == "brand":                                   # mark + name on one line
        em = emblem_mask(px_h)
        t = wordmark(text, px_h * 0.66)
        gap = int(px_h * 0.22)
        out = np.zeros((max(px_h, t.shape[0]), em.shape[1] + gap + t.shape[1]), np.float32)
        paste(out, em, em.shape[1] / 2, out.shape[0] / 2)
        paste(out, t, em.shape[1] + gap + t.shape[1] / 2, out.shape[0] / 2)
        return out
    if kind == "brand_stack":                             # mark above the name
        t = wordmark(text, px_h * 0.44)
        em = emblem_mask(int(px_h * 0.46))
        w = max(t.shape[1], em.shape[1])
        out = np.zeros((px_h, w), np.float32)
        paste(out, em, w / 2, px_h - em.shape[0] / 2)
        paste(out, t, w / 2, t.shape[0] / 2)
        return out
    icon = icon_mask(px_h)
    gap = int(px_h * 0.16)
    if kind == "logo1":                                   # arrow + one line
        t = text_mask(text, px_h * 0.62, tracking=px_h * 0.03)
        out = np.zeros((px_h, icon.shape[1] + gap + t.shape[1]), np.float32)
        paste(out, icon, icon.shape[1] / 2, px_h / 2)
        paste(out, t, icon.shape[1] + gap + t.shape[1] / 2, px_h / 2)
        return out
    if kind == "logo2":                                   # arrow + two stacked lines
        a, b = text.split("|")
        top = text_mask(a, px_h * 0.50, tracking=px_h * 0.015)
        bw = top.shape[1]
        cap_b = px_h * 0.26
        base = text_mask(b, cap_b)
        track = max(0.0, (bw - base.shape[1]) / max(len(b) - 1, 1))
        bot = text_mask(b, cap_b, tracking=track)
        bot = bot[:, :bw] if bot.shape[1] > bw else bot
        out = np.zeros((px_h, icon.shape[1] + gap + bw), np.float32)
        paste(out, icon, icon.shape[1] / 2, px_h / 2)
        x = icon.shape[1] + gap
        paste(out, top, x + bw / 2, px_h - top.shape[0] / 2 - px_h * 0.04)
        paste(out, bot, x + bot.shape[1] / 2, bot.shape[0] / 2 + px_h * 0.06)
        return out
    return text_mask(text, px_h)


def badge_image(w, h, pal, index):
    """The laminated visitor badge, drawn straight in sRGB.  Returns linear
    RGB [rows up, cols, 3]."""
    k = 2
    W, H = w * k, h * k
    card = srgb8(pal["Badge"])
    head = srgb8(pal["BadgeHeader"])
    ink = srgb8(pal["BadgeDark"])
    img = Image.new("RGB", (W, H), card)
    d = ImageDraw.Draw(img)
    hh = int(H * 0.24)
    d.rectangle([0, 0, W, hh], fill=head)
    f = font(hh * 0.50 / CAP_HEIGHT)
    tw = d.textlength("VISITOR", font=f)
    d.text(((W - tw) / 2, hh * 0.5), "VISITOR", font=f, fill=(245, 245, 240), anchor="lm")
    # photo box with a head-and-shoulders silhouette
    px0, py0 = int(W * 0.09), int(hh + H * 0.06)
    pw, ph = int(W * 0.38), int(H * 0.36)
    d.rectangle([px0, py0, px0 + pw, py0 + ph], fill=(70, 74, 82))
    cx = px0 + pw / 2
    d.ellipse([cx - pw * 0.20, py0 + ph * 0.16, cx + pw * 0.20, py0 + ph * 0.56],
              fill=(150, 154, 160))
    d.pieslice([cx - pw * 0.42, py0 + ph * 0.60, cx + pw * 0.42, py0 + ph * 1.40], 180, 360,
               fill=(150, 154, 160))
    # group / guest number
    rx = px0 + pw + int(W * 0.07)
    fs = font(H * 0.040 / CAP_HEIGHT, 700)
    d.text((rx, py0), "GROUP", font=fs, fill=ink, anchor="lt")
    fb = font(H * 0.150 / CAP_HEIGHT, 900)
    d.text((rx, py0 + H * 0.07), "7", font=fb, fill=head, anchor="lt")
    d.text((rx, py0 + ph - H * 0.045), "GUEST 0%d" % index, font=fs, fill=ink, anchor="lt")
    # brand line
    by = py0 + ph + int(H * 0.07)
    fbrand = font(H * 0.052 / CAP_HEIGHT, 800)
    arrow = (icon_mask(int(H * 0.085))[::-1] * 255).astype(np.uint8)
    img.paste(Image.new("RGB", arrow.shape[::-1], ink), (px0, by), Image.fromarray(arrow))
    d.text((px0 + arrow.shape[1] + W * 0.03, by + arrow.shape[0] / 2), "DETOUR TOURS",
           font=fbrand, fill=ink, anchor="lm")
    # barcode
    rng = np.random.default_rng(index * 101 + 7)
    x, y0, y1 = px0, int(H * 0.86), int(H * 0.95)
    while x < W - px0:
        bw = int(rng.integers(1, 4) * W * 0.008)
        if rng.random() < 0.6:
            d.rectangle([x, y0, min(x + bw, W - px0), y1], fill=ink)
        x += bw
    img = img.resize((w, h), Image.LANCZOS)
    return to_linear(np.asarray(img, np.float32)[::-1] / 255.0).astype(np.float32)


# --------------------------------------------------------------- hand skin
def _resize_f(a, w, h):
    """Bilinear resize of a float array [rows, cols]."""
    return np.asarray(Image.fromarray(a.astype(np.float32), "F").resize((w, h), Image.BILINEAR),
                      np.float32)


def _seg_dist(q, pts):
    """Distance from points q[..., 2] to a 2D polyline."""
    best = np.full(q.shape[:-1], 1e9, np.float32)
    for a, b in zip(pts, pts[1:]):
        a, b = np.array(a, np.float32), np.array(b, np.float32)
        ab = b - a
        t = np.clip(((q - a) @ ab) / float(ab @ ab), 0.0, 1.0)
        d = np.linalg.norm(q - (a + t[..., None] * ab), axis=-1)
        best = np.minimum(best, d)
    return best


def _hash3(i, j, k, seed):
    """Cheap repeatable 0..1 hash of integer lattice points."""
    x = np.sin(i * 127.1 + j * 311.7 + k * 74.7 + seed * 19.19) * 43758.5453
    return x - np.floor(x)


def noise3(q, scale, seed=0):
    """Smooth 3D value noise in [-1, 1].  Being 3D, it runs unbroken across
    the seams of an automatic UV layout."""
    p = q * scale
    i0 = np.floor(p)
    f = p - i0
    f = f * f * (3 - 2 * f)
    out = 0.0
    for dx in (0, 1):
        wx = f[:, 0] if dx else 1 - f[:, 0]
        for dy in (0, 1):
            wy = f[:, 1] if dy else 1 - f[:, 1]
            for dz in (0, 1):
                wz = f[:, 2] if dz else 1 - f[:, 2]
                out = out + wx * wy * wz * _hash3(i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz, seed)
    return (out * 2 - 1).astype(np.float32)


def fbm3(q, scale, octaves=3, seed=0):
    tot, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        tot = tot + amp * noise3(q, scale * 2 ** o, seed + o * 7)
        norm += amp
        amp *= 0.5
    return tot / norm


def cells3(q, size, seed=0):
    """3D cell noise: 0 on the borders between cells, rising to ~1 inside.
    The borders are the fine criss-cross lines of skin."""
    p = q / size
    i0 = np.floor(p)
    f1 = np.full(len(q), 9.0, np.float32)
    f2 = np.full(len(q), 9.0, np.float32)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                ci, cj, ck = i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz
                px = ci + _hash3(ci, cj, ck, seed)
                py = cj + _hash3(ci, cj, ck, seed + 3.1)
                pz = ck + _hash3(ci, cj, ck, seed + 7.7)
                d = np.sqrt((p[:, 0] - px) ** 2 + (p[:, 1] - py) ** 2 + (p[:, 2] - pz) ** 2)
                d = d.astype(np.float32)
                f2 = np.where(d < f1, f1, np.minimum(f2, d))
                f1 = np.minimum(f1, d)
    return np.clip((f2 - f1) * 2.2, 0.0, 1.0)


def _polyline(xy, pts):
    """Distance to a 2D polyline and how far along it (0..1) the nearest point is."""
    pts = [np.array(p, np.float32) for p in pts]
    lens = [float(np.linalg.norm(b - a)) for a, b in zip(pts, pts[1:])]
    total = sum(lens)
    best = np.full(len(xy), 1e9, np.float32)
    along = np.zeros(len(xy), np.float32)
    acc = 0.0
    for a, b, ln in zip(pts, pts[1:], lens):
        ab = b - a
        t = np.clip(((xy - a) @ ab) / float(ab @ ab), 0.0, 1.0)
        d = np.linalg.norm(xy - (a + t[:, None] * ab), axis=-1)
        closer = d < best
        along = np.where(closer, (acc + t * ln) / total, along)
        best = np.minimum(best, d)
        acc += ln
    return best, along


def hand_detail(isl, hand, A, Hh, R):
    """Paint a hand by anatomy.  The hand's UV layout is automatic, so the
    build bakes the 3D position of every texel; here that is turned into
    hand space (+X to the fingertips, -Y thumb side, +Z back of the hand).

    What goes on, all of it low contrast and none of it evenly repeated
    (evenly spaced lines read as stripes):
      - the fine criss-cross of skin, everywhere
      - curved, broken wrinkles ringing each finger joint on the back
      - hair-thin flexion creases under each joint, tapering out at the sides
      - the three long creases of the palm, fading at both ends
      - colour: paler, pinker palm; flush on knuckles and fingertips;
        blotchy red/yellow variation; faint veins on the back"""
    path = isl.get("pos")
    if not hand or not path or not os.path.exists(path):
        return A, Hh, R
    raw = np.load(path)
    ok = raw.sum(axis=-1) > 0.5
    for _ in range(6):                      # grow valid texels into the gaps between UV charts
        if ok.all():
            break
        grown, cnt = np.zeros_like(raw), np.zeros(ok.shape, np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            grown += np.roll(np.roll(raw * ok[..., None], dy, 0), dx, 1)
            cnt += np.roll(np.roll(ok, dy, 0), dx, 1)
        fill = (~ok) & (cnt > 0)
        raw[fill] = grown[fill] / cnt[fill][..., None]
        ok = ok | fill
    H, W = A.shape[:2]
    P = np.stack([_resize_f(raw[..., i], W, H) for i in range(3)], axis=-1) - 2.0
    valid = _resize_f(ok.astype(np.float32), W, H) > 0.6
    P[..., 0] = np.abs(P[..., 0])           # the right hand shares this texture, mirrored
    inv = np.array(hand["inv"], np.float32).reshape(4, 4)
    sel = np.where(valid.ravel())[0]
    q = (P.reshape(-1, 3)[sel] @ inv[:3, :3].T + inv[:3, 3]).astype(np.float32)
    N = len(q)
    Z = np.array([0.0, 0.0, 1.0], np.float32)

    red = np.zeros(N, np.float32)           # flush
    pale = np.zeros(N, np.float32)          # palm-side skin
    crease = np.zeros(N, np.float32)        # flexion creases (reddish-brown)
    wrink = np.zeros(N, np.float32)         # dorsal wrinkles (plain darker)
    dh = np.zeros(N, np.float32)            # relief, metres
    on_digit = np.zeros(N, np.float32)
    back_f = np.zeros(N, np.float32)        # back of a finger
    wob = noise3(q, 420.0, 3)               # shared small-scale wobble
    brk = noise3(q, 170.0, 9)               # breaks lines up

    def axes(d, roll):
        up = Z - d * float(Z @ d)
        up = up / np.linalg.norm(up)
        if roll:
            up = up * math.cos(roll) + np.cross(d, up) * math.sin(roll)
        return up, np.cross(d, up)

    for dg in hand["digits"]:
        pts = np.array(dg["pts"], np.float32)
        rad = dg["r"]
        thumb = dg.get("thumb", False)
        roll = dg.get("roll", 0.0)
        nseg = len(pts) - 1
        dirs = [(pts[i + 1] - pts[i]) / np.linalg.norm(pts[i + 1] - pts[i]) for i in range(nseg)]
        # which texels are on this digit, and on which side of it
        for i in range(nseg):
            a, b, d = pts[i], pts[i + 1], dirs[i]
            L = float(np.linalg.norm(b - a))
            tc = np.clip((q - a) @ d, 0.0, L)
            dv = q - (a + tc[:, None] * d)
            r = rad[i] + (rad[i + 1] - rad[i]) * (tc / L)
            near = smoothstep(1.9, 1.25, np.linalg.norm(dv, axis=-1) / r)
            up, lat = axes(d, roll)
            side = (dv @ up) / r
            on_digit = np.maximum(on_digit, near)
            if not (thumb and i < 2):
                back_f = np.maximum(back_f, smoothstep(-0.1, 0.5, side) * near)
            pale = np.maximum(pale, smoothstep(-0.1, 0.5, -side) * near * 0.9)
            if i == nseg - 1:               # fingertip: pink pad
                tip = np.exp(-(np.linalg.norm(q - b, axis=-1) / (1.9 * rad[-1])) ** 2) * near
                red += 0.30 * tip
        # the joints.  (index into pts, how wrinkled, flexion creases as offsets along the finger)
        if thumb:
            joints = ((2, 0.45, (0.0,)), (3, 0.80, (-0.0007, 0.0007)))
        else:
            joints = ((0, 0.30, (0.0085,)), (1, 1.00, (-0.0010, 0.0009)), (2, 0.60, (0.0,)))
        for ji, strength, lines in joints:
            d = dirs[min(ji, nseg - 1)]
            if 0 < ji < nseg:
                d = dirs[ji - 1] + dirs[ji]
                d = d / np.linalg.norm(d)
            J = pts[ji] + (dirs[0] * 0.008 if (ji == 0 and not thumb) else 0.0)
            r = rad[ji]
            up, lat = axes(d, roll)
            w = q - J
            s = w @ d
            c = (w - s[:, None] * d) @ lat
            hgt = (w - s[:, None] * d) @ up
            near = smoothstep(1.9, 1.2, np.sqrt(c * c + hgt * hgt) / r) * smoothstep(0.016, 0.010, np.abs(s))
            back = smoothstep(0.0, 0.5, hgt / r) * near
            under = smoothstep(0.0, 0.5, -hgt / r) * near
            # back: wrinkles in broken rings round the knuckle, closer together at its centre
            rho = np.sqrt(s * s + (0.42 * c) ** 2)
            phase = rho / 0.0016 + 0.9 * wob + 0.5 * brk + ji * 0.37
            line = (0.5 + 0.5 * np.cos(TAU * phase)) ** 4
            gaps = smoothstep(-0.35, 0.25, noise3(q, 300.0, 11 + ji))
            env = np.exp(-(rho / 0.0052) ** 2) * back * strength
            wrink += env * line * gaps
            dh -= 0.00010 * env * line * gaps
            dh += 0.00006 * env                                    # the knuckle itself stands a little proud
            red += 0.42 * np.exp(-(rho / 0.0075) ** 2) * back * (0.6 + 0.4 * strength)
            # underside: hair-thin creases, bowed, fading out toward the sides of the finger
            taper = smoothstep(1.05, 0.45, np.abs(c) / r)
            for off in lines:
                sl = off + 0.0008 * (c / r) ** 2 + 0.00025 * wob
                g = np.exp(-((s - sl) / 0.00030) ** 2) * under * taper * (0.7 + 0.3 * brk)
                crease += g
                dh -= 0.00013 * g
                dh += 0.00004 * np.exp(-((s - sl) / 0.0016) ** 2) * under    # pads swell either side

    # palm and back of the hand, away from the fingers
    qx, qy, qz = q[:, 0], q[:, 1], q[:, 2]
    body = (1.0 - on_digit) * smoothstep(-0.030, 0.000, qx) * smoothstep(0.110, 0.092, qx)
    palmar = smoothstep(0.001, -0.006, qz + 0.002) * body
    dorsal = smoothstep(0.002, 0.008, qz) * body
    pale = np.maximum(pale, palmar)
    xy = q[:, :2]
    for line, wdt, strg in (
            (((0.078, -0.036), (0.076, -0.022), (0.073, -0.006), (0.069, 0.010), (0.065, 0.026), (0.062, 0.040)), 0.00034, 1.0),   # heart
            (((0.064, -0.040), (0.060, -0.026), (0.055, -0.010), (0.050, 0.006), (0.046, 0.020)), 0.00032, 0.9),                  # head
            (((0.062, -0.039), (0.052, -0.027), (0.040, -0.016), (0.026, -0.010), (0.012, -0.008), (0.002, -0.010)), 0.00034, 1.0),  # life
            (((0.004, -0.024), (0.002, -0.008), (0.002, 0.008), (0.004, 0.022)), 0.00030, 0.8),                                   # wrist
            (((-0.003, -0.022), (-0.005, -0.006), (-0.005, 0.010), (-0.003, 0.020)), 0.00028, 0.5)):
        dist, t = _polyline(xy + 0.0005 * np.stack([wob, brk], axis=-1), line)
        g = np.exp(-(dist / wdt) ** 2) * np.clip(np.sin(math.pi * t), 0.0, 1.0) ** 0.6 * palmar * strg * (0.75 + 0.25 * brk)
        crease += g
        dh -= 0.00013 * g
    # a net of much fainter secondary creases across the palm
    net = 1.0 - cells3(q, 0.0052, 5)
    net = smoothstep(0.72, 0.97, net) * palmar
    crease += 0.22 * net
    dh -= 0.00004 * net
    # back of the hand: the long bones show as soft ridges, veins wander between them
    for dg in hand["digits"]:
        if dg.get("thumb"):
            continue
        k = dg["pts"][0]
        dist, t = _polyline(xy, ((0.012, k[1] * 0.45), (k[0], k[1])))
        dh += 0.00009 * np.exp(-(dist / 0.0030) ** 2) * dorsal * smoothstep(0.0, 0.5, t)
    blue = np.zeros(N, np.float32)
    for y0, amp, fq, ph in ((-0.012, 0.0055, 62.0, 0.3), (0.010, 0.0050, 48.0, 1.4),
                            (0.024, 0.0040, 70.0, 2.6)):
        v = np.exp(-((qy - (y0 + amp * np.sin(fq * qx + ph))) / 0.0020) ** 2)
        v *= dorsal * smoothstep(0.004, 0.016, qx) * smoothstep(0.078, 0.058, qx)
        dh += 0.00007 * v
        blue += 0.35 * v
    red += 0.20 * np.exp(-((qx - 0.086) / 0.010) ** 2) * dorsal        # along the row of knuckles

    # the fine grain of skin: a criss-cross net, finer on the palm side
    skin = 1.0 - cells3(q, 0.0015, 1)
    skin = smoothstep(0.55, 0.95, skin)
    fine = 1.0 - cells3(q, 0.0010, 2)
    fine = smoothstep(0.60, 0.95, fine)
    topside = np.clip(back_f + dorsal, 0.0, 1.0)
    grain = skin * (0.45 + 0.55 * topside) * (1.0 - 0.6 * pale) + fine * 0.5 * pale
    dh -= 0.000035 * grain
    # colour that is never even
    blot = fbm3(q, 130.0, 3, 21)
    warm = fbm3(q, 55.0, 2, 31)

    red, pale, crease, wrink, blue = (np.clip(np.nan_to_num(x), 0.0, 1.0)
                                      for x in (red, pale, crease, wrink, blue))
    dh = np.nan_to_num(dh)
    tint = np.ones((N, 3), np.float32)
    tint *= 1.0 + (0.05 * blot)[:, None] * np.array([1.0, -0.7, -0.7], np.float32)
    tint *= 1.0 + (0.05 * warm)[:, None] * np.array([0.6, 0.5, -0.6], np.float32)
    tint *= 1.0 + red[:, None] * np.array([0.11, -0.14, -0.12], np.float32)
    tint *= 1.0 + pale[:, None] * np.array([0.20, 0.13, 0.11], np.float32)
    tint *= 1.0 + (pale * np.clip(blot + 0.2, 0.0, 1.0))[:, None] * np.array([0.10, -0.08, -0.06], np.float32)
    tint *= 1.0 + blue[:, None] * np.array([-0.09, -0.03, 0.03], np.float32)
    tint *= 1.0 - crease[:, None] * np.array([0.26, 0.36, 0.38], np.float32)
    tint *= 1.0 - (0.13 * wrink + 0.05 * grain)[:, None]

    def put(target, values):
        flat = target.reshape(-1, *target.shape[2:])
        flat[sel] = values
        return flat.reshape(target.shape)

    Af = A.reshape(-1, 3)
    A = put(A, Af[sel] * tint)
    Hh = put(Hh, Hh.reshape(-1)[sel] + dh)
    R = put(R, R.reshape(-1)[sel] - 0.07 * pale + 0.06 * crease + 0.05 * grain)
    return A, Hh, R


def f_nail(c):
    """Fingernail, base to tip along the island: pale half-moon by the cuticle,
    pink over the nail bed, an off-white free edge, faint ridges along it."""
    v = c.V
    cx, _ = c.cyc(0.0007)
    ridges = np.cos(TAU * cx) * 0.5 + 0.5
    moon = smoothstep(0.30, 0.12, v)
    edge = smoothstep(0.78, 0.88, v)
    base = np.array(c.pal["Nail"], np.float32)
    rgb = np.empty(c.shape + (3,), np.float32)
    rgb[...] = base * np.array([1.02, 0.86, 0.84], np.float32)             # nail bed shows through pink
    rgb = rgb * (1 - moon[..., None]) + (base * 1.10 + 0.04) * moon[..., None]
    rgb = rgb * (1 - edge[..., None]) + np.array([0.78, 0.74, 0.66], np.float32) * edge[..., None]
    rgb *= (1.0 - 0.03 * ridges)[..., None]
    z = np.zeros(c.shape, np.float32)
    return dict(rgb=rgb, mult=z + 1.0, h=0.00001 * ridges, rough=z + 0.24, metal=z)


# ------------------------------------------------------------------ painting
def paint_island(isl, palette, pad, seed, index, brand):
    x0, y0, w, h = isl["rect"]
    isl["_pad"] = pad
    isl["_brand"] = brand
    u = (np.arange(-pad, w + pad) + 0.5) / w
    v = np.clip((np.arange(-pad, h + pad) + 0.5) / h, 0.0, 1.0)
    u = u % 1.0 if isl["wrap"] else np.clip(u, 0.0, 1.0)
    U, V = np.meshgrid(u.astype(np.float32), v.astype(np.float32))
    c = Ctx(isl, U, V, palette, seed)
    shape = U.shape
    A = np.zeros(shape + (3,), np.float32)
    Hh = np.zeros(shape, np.float32)
    R = np.full(shape, 0.8, np.float32)
    M = np.zeros(shape, np.float32)
    P = np.zeros(shape, np.float32)                 # printed ink (lanyard text)

    FABRIC.setdefault("nail", f_nail)
    cache = {}
    bands = isl["bands"]
    for bi, (v0, v1, slot, style) in enumerate(bands):
        key = style or slot
        if key not in cache:
            cache[key] = FABRIC.get(key, f_flat)(c)
        fab = cache[key]
        lo = -1.0 if bi == 0 else v0
        hi = 2.0 if bi == len(bands) - 1 else v1
        rows = (v >= lo) & (v < hi)
        if not rows.any():
            continue
        col = np.array(palette[slot], np.float32)
        if "rgb" in fab:
            A[rows] = fab["rgb"][rows]
        else:
            mult = fab["mult"][rows]
            A[rows] = col * (mult[..., None] if mult.ndim == 2 else mult)
        Hh[rows] = fab["h"][rows]
        R[rows] = fab["rough"][rows]
        M[rows] = fab["metal"][rows]
        if "print" in fab:
            P[rows] = fab["print"][rows]

    def thread(mask):
        nonlocal A, Hh, R
        m = mask[..., None]
        A = A * (1 - m) + (A * 0.35 + 0.42) * m
        Hh += 0.00028 * mask
        R = R * (1 - mask) + 0.85 * mask

    # seams: a groove with a row of topstitching either side
    if isl.get("stitch"):
        reps_u = max(1, int(round(isl["W"] / 0.0042)))
        dash_u = (frac(U * reps_u) < 0.62).astype(np.float32)
        dash_v = (frac(V * isl["H"] / 0.0042) < 0.62).astype(np.float32)
        seam_v = list(isl.get("seam_v", []))
        for (a0, a1, s0, _), (b0, b1, s1, _) in zip(bands, bands[1:]):
            if s0 != s1 and "Inside" not in (s0, s1):
                seam_v.append(a1)
        for sv in seam_v:
            d = (V - sv) * isl["H"]
            g = np.exp(-(d / 0.0007) ** 2)
            A *= (1 - 0.35 * g)[..., None]
            Hh -= 0.00045 * g
            for off in (-0.0038, 0.0038):
                thread(np.exp(-((d - off) / 0.00055) ** 2) * dash_u)
        for su in isl.get("seam_u", []):
            du = U - su
            du = (du + 0.5) % 1.0 - 0.5 if isl["wrap"] else du
            d = du * isl["W"]
            g = np.exp(-(d / 0.0007) ** 2)
            A *= (1 - 0.35 * g)[..., None]
            Hh -= 0.00045 * g
            for off in (-0.0038, 0.0038):
                thread(np.exp(-((d - off) / 0.00055) ** 2) * dash_v)
        for sv in isl.get("stitch_v", []):
            d = (V - sv) * isl["H"]
            thread(np.exp(-(d / 0.00055) ** 2) * dash_u)

    if P.any():                                     # lanyard print
        m = P[..., None]
        A = A * (1 - m) + np.array([0.82, 0.80, 0.74], np.float32) * m

    # decals
    for dc in isl.get("decals", []):
        kind = dc["kind"]
        if kind == "badge":
            img = badge_image(w, h, palette, index)
            A[pad:pad + h, pad:pad + w] = img
            A[:pad], A[-pad:] = A[pad:pad + 1], A[-pad - 1:-pad]
            A[:, :pad], A[:, -pad:] = A[:, pad:pad + 1], A[:, -pad - 1:-pad]
            R[...] = 0.22
            Hh[...] = 0.0
            continue
        ppm_v = h / isl["H"]
        ppm_u = w / dc["perim"]
        rot = int(dc.get("rot", 0)) // 90
        m = logo_mask(kind, dc["h"] * ppm_v, dc.get("text", ""))
        if kind == "label":
            m = wordmark(dc["text"], dc["h"] * ppm_v * 0.55)
            plate = np.ones((int(dc["h"] * ppm_v), int(m.shape[1] + dc["h"] * ppm_v * 0.9)),
                            np.float32)
            layers = [(plate, dc.get("bg", "PackTrim")), (m, dc["color"])]
        else:
            layers = [(m, dc["color"])]
        for mask, colname in layers:
            mask = rot_ccw(mask, rot)
            mask = resize(mask, mask.shape[1] * ppm_u / ppm_v, mask.shape[0])
            full = np.zeros(shape, np.float32)
            paste(full, mask, pad + dc["u"] * w, pad + dc["v"] * h)
            col = np.array(palette[colname] if isinstance(colname, str) else colname,
                           np.float32)
            op = dc.get("opacity", 0.93)
            grain = 1.0 + (A.mean(axis=-1) / max(A.mean(), 1e-4) - 1.0) * 0.6   # weave shows through
            fm = (full * op)[..., None]
            A = A * (1 - fm) + (col * grain[..., None]) * fm
            Hh += 0.00005 * full
            R = R * (1 - full * 0.6) + 0.55 * full * 0.6
    if isl.get("role") == "hand":
        A, Hh, R = hand_detail(isl, HAND, A, Hh, R)
    return A, Hh, R, M


def main(path):
    global FONT_PATH, HAND
    with open(path, "r", encoding="utf-8") as fh:
        lay = json.load(fh)
    FONT_PATH = lay["font"]
    HAND = lay.get("hand")
    S, pad = lay["size"], lay["pad"]
    palette = lay["palette"]
    alb = np.full((S, S, 3), 0.18, np.float32)
    nrm = np.zeros((S, S, 3), np.float32)
    nrm[..., 2] = 1.0
    rough = np.full((S, S), 0.8, np.float32)
    metal = np.zeros((S, S), np.float32)

    for i, isl in enumerate(lay["islands"]):
        x0, y0, w, h = isl["rect"]
        A, Hh, R, M = paint_island(isl, palette, pad, 1000 + i * 17, lay["index"],
                                   lay.get("brand", ""))
        gx = np.gradient(Hh, axis=1) * (w / isl["W"])
        gy = np.gradient(Hh, axis=0) * (h / isl["H"])
        n = np.stack([-gx * NORMAL_STRENGTH, -gy * NORMAL_STRENGTH, np.ones_like(gx)], axis=-1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        ys, xs = slice(y0 - pad, y0 + h + pad), slice(x0 - pad, x0 + w + pad)
        alb[ys, xs], nrm[ys, xs], rough[ys, xs], metal[ys, xs] = A, n, R, M

    # contact shadows baked from the model: stored for the engine, and partly
    # folded into the colour so creases still read under a single flashlight
    ao = np.ones((S, S), np.float32)
    if lay.get("ao") and os.path.exists(lay["ao"]):
        img = Image.open(lay["ao"]).convert("L").resize((S, S), Image.BILINEAR)
        ao = np.asarray(img, np.float32)[::-1] / 255.0
        ao = np.clip((ao - 0.08) / 0.92, 0.0, 1.0)
        ao = np.maximum(ao, 0.22)       # nothing goes fully black: a surface buried inside a
        #                                 garment bakes to 0 and shows as a black patch if a
        #                                 gap ever opens over it
        alb *= (1.0 - AO_IN_COLOUR * (1.0 - ao))[..., None]

    base = os.path.join(os.path.dirname(path), lay["name"])

    def save(arr, suffix):
        img = Image.fromarray((np.clip(arr[::-1], 0, 1) * 255 + 0.5).astype(np.uint8))
        img.save(base + suffix, optimize=False, compress_level=6)

    save(to_srgb(alb), "_BaseColor.png")
    save(nrm * 0.5 + 0.5, "_Normal.png")
    save(np.stack([ao, rough, metal], axis=-1), "_ORM.png")
    print("painted", lay["name"], "%dx%d" % (S, S), "islands:", len(lay["islands"]),
          "density: %.0f px/m" % lay["density"])


if __name__ == "__main__":
    main(sys.argv[1])
