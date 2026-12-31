"""looks for the order of islands that fills the atlas best (seconds as argument); parts() then uses it.   REPACK=60 python garments_pack.py"""
import garments_parts as GP, pickle, os
from garments_parts import *
P = pickle.load(open(CACHE + "/garments.pkl", "rb"))
class B: p = P
atlas(B)
