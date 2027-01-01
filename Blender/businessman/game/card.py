"""Inside Blender: render on the graphics card. Whoever starts the render has made sure that nobody needs the card (view.card_free)"""
import bpy
def use(sc):
    p = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try: p.compute_device_type = kind; p.refresh_devices(); d = [q for q in p.devices if q.type == kind]
        except Exception as e: print("no", kind, e); continue
        if d:
            for q in p.devices: q.use = q.type == kind
            sc.cycles.device = "GPU"; print("rendering on", d[0].name, kind); return
