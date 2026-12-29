"""Python side of kit/slim.dll: a light mesh out of a heavy one, keeping only points of the heavy one."""
import ctypes as C, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); _d = C.CDLL(HERE + "/kit/slim.dll"); D, I = C.POINTER(C.c_double), C.POINTER(C.c_int); f64 = lambda a: np.ascontiguousarray(a, np.float64); i32 = lambda a: np.ascontiguousarray(a, np.int32); P = lambda a, t: a.ctypes.data_as(t)

def slim(pos, wed, uv, tri, target, imp=None, cap=None, keep=None, maxerr=1e9, seam=.02, flat=1e-5):
    """pos (np,3); wed (nw,) point of every texture point; uv (nw,2); tri (nt,3) texture points -> (nt2,3) texture points
    imp: how much an error counts at a point (1 = normal). cap: longest side allowed there, 0 = any. keep: points that must stay"""
    n = len(pos); pos, uv = f64(pos), f64(uv); wed, tri = i32(wed), i32(tri); imp = f64(np.ones(n) if imp is None else np.broadcast_to(imp, n)); cap = f64(np.zeros(n) if cap is None else np.broadcast_to(cap, n)); keep = np.ascontiguousarray(np.zeros(n) if keep is None else keep, np.uint8); out = np.empty_like(tri); e = C.c_double()
    _d.slim.restype = C.c_int; m = _d.slim(n, P(pos, D), P(imp, D), P(cap, D), P(keep, C.POINTER(C.c_ubyte)), len(wed), P(wed, I), P(uv, D), len(tri), P(tri, I), int(target), C.c_double(maxerr), C.c_double(seam), C.c_double(flat), P(out, I), C.byref(e)); return out[:m].copy()

def wedges(tri, uv):
    """points of a mesh whose texture coordinates are given per corner -> wed, uv per texture point, tri in texture points"""
    k = np.c_[tri.ravel(), np.round(uv.reshape(-1, 2) * 1e6).astype(np.int64)]; u, i, inv = np.unique(k, axis=0, return_index=True, return_inverse=True); return u[:, 0].astype(np.int32), uv.reshape(-1, 2)[i], inv.reshape(-1, 3).astype(np.int32)
