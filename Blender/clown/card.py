"""Cycles on the graphics card when nobody else needs it, otherwise on the processor."""
import bpy, subprocess

def free(limit_util=40, limit_mb=5200):
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        u, m = [int(v) for v in o.strip().split(",")]; return u < limit_util and m < limit_mb
    except Exception: return False

def use(sc):
    sc.cycles.device = "CPU"
    if not free(): return "CPU"
    try:
        p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "OPTIX"; p.refresh_devices()
        for d in p.devices: d.use = d.type == "OPTIX"
        if not any(d.use for d in p.devices): return "CPU"
        sc.cycles.device = "GPU"; sc.cycles.denoising_use_gpu = True; return "GPU"
    except Exception as e: print("GPU not used:", e); return "CPU"
