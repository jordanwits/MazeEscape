"""Python side of kit.dll (cloth physics, distance fields, BVH queries, UV rasterising)."""
import ctypes as C
import os
import numpy as np

_dll = C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit.dll"))
D, I, F = C.POINTER(C.c_double), C.POINTER(C.c_int), C.POINTER(C.c_float)


def _d(a): return None if a is None else a.ctypes.data_as(D)
def _i(a): return None if a is None else a.ctypes.data_as(I)
def _f(a): return None if a is None else a.ctypes.data_as(F)
def f64(a): return np.ascontiguousarray(a, np.float64)
def i32(a): return np.ascontiguousarray(a, np.int32)


class ClothParams(C.Structure):
    _fields_ = [(n, C.c_double) for n in ("dt", "gravity", "damping", "thickness", "friction", "self_dist", "self_friction",
                                         "max_push", "max_speed", "plastic", "yield_angle")] + \
               [(n, C.c_int) for n in ("frames", "substeps", "stretch_iters", "self_every", "threads", "_pad")]


_dll.bvh_new.restype = C.c_void_p
_dll.bvh_free.argtypes = [C.c_void_p]


def vertex_normals(co, tris):
    a, b, c = co[tris[:, 0]], co[tris[:, 1]], co[tris[:, 2]]
    fn = np.cross(b - a, c - a)
    n = np.zeros_like(co)
    for k in range(3):
        for ax in range(3):
            n[:, ax] += np.bincount(tris[:, k], fn[:, ax], len(co))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


class SDF:
    """Signed distance on a grid. pos outside. `rc`: gaps narrower than twice this read as solid."""

    def __init__(self, co, tris, h=0.005, pad=0.06, band=0.035, rc=0.006, lo=None, hi=None, normals=None):
        co = f64(co); tris = i32(tris)
        lo = co.min(0) - pad if lo is None else np.asarray(lo, float)
        hi = co.max(0) + pad if hi is None else np.asarray(hi, float)
        self.h = float(h); self.org = f64(lo)
        self.dim = i32(np.ceil((hi - lo) / h).astype(int) + 1)
        self.d = np.empty(int(np.prod(self.dim.astype(np.int64))), np.float32)
        n = f64(vertex_normals(co, tris) if normals is None else normals)
        _dll.sdf_build(len(co), _d(co), len(tris), _i(tris), _d(n), _d(self.org), C.c_double(h), _i(self.dim),
                       C.c_double(band), C.c_double(rc), _f(self.d))

    def __call__(self, q, grad=False):
        q = f64(q); out = np.empty(len(q)); g = np.empty((len(q), 3)) if grad else None
        _dll.sdf_sample(_f(self.d), _d(self.org), C.c_double(self.h), _i(self.dim), len(q), _d(q), _d(out), _d(g))
        return (out, g) if grad else out


class BVH:
    def __init__(self, co, tris):
        co = f64(co); tris = i32(tris); self.tris = tris
        self.h = C.c_void_p(_dll.bvh_new(len(co), _d(co), len(tris), _i(tris)))

    def __del__(self):
        try: _dll.bvh_free(self.h)
        except Exception: pass

    def closest(self, q):
        q = f64(q); t = np.empty(len(q), np.int32); b = np.empty((len(q), 3)); d = np.empty(len(q))
        _dll.bvh_closest(self.h, len(q), _d(q), _i(t), _d(b), _d(d)); return t, b, d

    def rays(self, o, d, tmin=0.0, tmax=1e9):
        o = f64(o); d = f64(d); t = np.empty(len(o), np.int32); b = np.empty((len(o), 3)); s = np.empty(len(o))
        _dll.bvh_rays(self.h, len(o), _d(o), _d(d), C.c_double(tmin), C.c_double(tmax), _i(t), _d(b), _d(s)); return t, b, s

    def ao(self, p, n, rays=64, bias=0.0004, tmax=0.25):
        p = f64(p); n = f64(n); o = np.empty(len(p), np.float32)
        _dll.bvh_ao(self.h, len(p), _d(p), _d(n), rays, C.c_double(bias), C.c_double(tmax), _f(o)); return o


def raster(uv, attr, W, H):
    """uv (t,3,2), attr (t,3,k) -> image (H,W,k), triangle id (H,W)"""
    uv = f64(uv).reshape(-1, 6); attr = np.ascontiguousarray(attr, np.float32); k = attr.shape[2]
    out = np.zeros((H, W, k), np.float32); tid = np.empty((H, W), np.int32)
    _dll.raster_uv(len(uv), _d(uv), _f(attr), k, W, H, _f(out), _i(tid)); return out, tid


def bend_quads(tris):
    """interior edges as (edge a, edge b, opposite 1, opposite 2)"""
    t = np.asarray(tris); m = len(t)
    e = np.concatenate([t[:, [0, 1, 2]], t[:, [1, 2, 0]], t[:, [2, 0, 1]]])     # a, b, opposite
    key = np.sort(e[:, :2], axis=1); k = key[:, 0].astype(np.int64) * (t.max() + 1) + key[:, 1]
    o = np.argsort(k, kind="stable"); k = k[o]; e = e[o]
    s = np.nonzero(k[1:] == k[:-1])[0]
    a, b = e[s], e[s + 1]
    return i32(np.stack([a[:, 0], a[:, 1], a[:, 2], b[:, 2]], 1))


def bend_angles(quads, co):
    q = i32(quads); co = f64(co); o = np.empty(len(q)); _dll.bend_angles(len(q), _i(q), _d(co), _d(o)); return o


def cloth_run(x, v, w, tris, dminv, triK, triSv, bend, bend_rest, bend_k, pairs, pair_rest, pair_k,
              pins=None, pin_a=None, pin_b=None, pin_k=None, sdf=None, extra_gap=None, **kw):
    p = dict(dt=1 / 60, gravity=9.81, damping=2.0, thickness=0.003, friction=0.35, self_dist=0.0, self_friction=0.1, max_push=0.0005,
             max_speed=2.5, plastic=0.0, yield_angle=0.3, frames=30, substeps=25, stretch_iters=1, self_every=6, threads=5)
    p.update(kw); P = ClothParams(**p)
    pins = i32([] if pins is None else pins); pin_a = f64(np.zeros((len(pins), 3)) if pin_a is None else pin_a); pin_b = f64(pin_a if pin_b is None else pin_b)
    pin_k = f64(np.zeros(len(pins)) if pin_k is None else pin_k); st = np.zeros(8)
    r = _dll.cloth_run(C.byref(P), len(x), _d(x), _d(v), _d(w), len(tris), _i(tris), _d(dminv), _d(triK), _d(triSv),
                       len(bend), _i(bend), _d(bend_rest), _d(bend_k), len(pairs), _i(pairs), _d(pair_rest), _d(pair_k),
                       len(pins), _i(pins), _d(pin_a), _d(pin_b), _d(pin_k),
                       _f(sdf.d) if sdf else None, _d(sdf.org) if sdf else None, C.c_double(sdf.h if sdf else 1.0), _i(sdf.dim) if sdf else None,
                       _d(extra_gap), None, _d(st))
    if r != 0: raise RuntimeError("cloth blew up")
    return st


def noise3(p, seed=0):
    p = f64(p); out = np.empty(len(p)); _dll.noise3_batch(C.c_longlong(len(p)), _d(p), C.c_int(int(seed)), _d(out)); return out


def drops(p, cell, prob=.5, rmin=.0004, rmax=.003, power=4.0, soft=.5, seed=0):
    """spots of all sizes scattered in space; many small, few big"""
    p = f64(p); c = np.empty(len(p), np.float32); r = np.empty(len(p), np.float32); D_ = C.c_double; _dll.drops_batch(C.c_longlong(len(p)), _d(p), D_(cell), D_(prob), D_(rmin), D_(rmax), D_(power), D_(soft), C.c_int(int(seed)), _f(c), _f(r)); return c, r
