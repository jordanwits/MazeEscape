"""Quick pictures without Blender for holds.py: surfaces as dense points with a depth buffer. good enough to judge a grip, a second a picture"""
import numpy as np
from PIL import Image, ImageDraw
def strewn(x, t, step):
    a, b, c = x[t[:, 0]], x[t[:, 1]], x[t[:, 2]]; n = np.cross(b - a, c - a); L = np.linalg.norm(n, axis=1); k = L > 1e-14; a, b, c, n = a[k], b[k], c[k], n[k] / L[k, None]; w = np.nonzero(k)[0]; e = np.max([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], 0); m = np.ceil(e / step).astype(int).clip(1, 300); P, N, T = [], [], []
    for q in np.unique(m): i = np.nonzero(m == q)[0]; u, v = np.meshgrid((np.arange(q) + .33) / q, (np.arange(q) + .33) / q); s = u + v < 1; u, v = u[s], v[s]; P.append((a[i, None] + (b - a)[i, None] * u[None, :, None] + (c - a)[i, None] * v[None, :, None]).reshape(-1, 3)); N.append(np.repeat(n[i], len(u), 0)); T.append(np.repeat(w[i], len(u)))
    return np.concatenate(P), np.concatenate(N), np.concatenate(T)
def picture(parts, view, up, at, width, res=(420, 420), bg=(38, 40, 44)):
    """parts = [(x, t, colour or colour per triangle)]; view = direction the camera looks; at = middle; width = metres across. The scene may be left-handed: 'mirror' is taken care of by the caller"""
    f = np.asarray(view, float) / np.linalg.norm(view); r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(r, f); s = res[0] / width; img = np.tile(np.array(bg, float), (res[1], res[0], 1)); zb = np.full(res[0] * res[1], 1e9); L1 = -f + .9 * u - .7 * r; L1 /= np.linalg.norm(L1); L2 = -f - .4 * u + 1.2 * r; L2 /= np.linalg.norm(L2); X, Z, C = [], [], []
    for x, t, c in parts:
        p, n, k = strewn(x, t, .75 / s); q = p - at; n = np.where(((n @ f) > 0)[:, None], -n, n); col = np.asarray(c, float); col = col[k] if col.ndim == 2 else np.tile(col, (len(p), 1)); sh = .22 + .62 * np.maximum(n @ L1, 0) + .25 * np.maximum(n @ L2, 0); X.append(np.stack([(q @ r) * s + res[0] / 2, res[1] / 2 - (q @ u) * s], 1)); Z.append(q @ f); C.append(col * sh[:, None])
    X, Z, C = np.concatenate(X), np.concatenate(Z), np.concatenate(C); i = np.floor(X).astype(int); k = (i[:, 0] >= 0) & (i[:, 1] >= 0) & (i[:, 0] < res[0]) & (i[:, 1] < res[1]); j = i[k, 1] * res[0] + i[k, 0]; o = np.argsort(-Z[k], kind="stable"); im = img.reshape(-1, 3); im[j[o]] = C[k][o]; return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
def sheet(rows, path, pad=4):
    """rows = [[(picture, text), ...], ...]"""
    h = [max(p.height for p, _ in r) for r in rows]; w = max(sum(p.width + pad for p, _ in r) for r in rows); S = Image.new("RGB", (w, sum(h) + pad * len(h)), (12, 12, 12)); d = ImageDraw.Draw(S); y = 0
    for r, hh in zip(rows, h):
        x = 0
        for p, s in r: S.paste(p, (x, y)); d.multiline_text((x + 5, y + 4), s, fill=(255, 235, 170)); x += p.width + pad
        y += hh + pad
    S.save(path)
COL = np.array([(205, 165, 140), (240, 120, 90), (240, 190, 90), (150, 205, 110), (100, 180, 225), (190, 140, 230), (120, 105, 100)], float)
def grip(H, y, item, width=.24, res=360, views=None, at=None, sleeve=True):
    """four looks at a hand (B axes, from the wrist) with its item: from the thumb's side along the knuckles, into the palm from below, from the little finger, and from the fingertips"""
    lab = np.where(H.lab == 16, 6, np.where(H.lab == 0, 0, (H.lab - 1) // 3 + 1)); c = COL[lab[H.t].min(1)]; k = -H.k; parts = [(y, H.t, c), (item[0], item[1], (175, 180, 190))]; at = np.array([-.085 * k, 0, -.03]) if at is None else at; views = views or ((0, 1, .0), (.25 * k, .35, 1), (k, .15, .25), (.45 * k, .8, -.5)); return [picture(parts, np.array(v, float), (0, 0, 1) if abs(v[2]) < .9 else (0, -1, 0), at, width, (res, res)) for v in views]
