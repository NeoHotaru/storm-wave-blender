"""Test pictures of the ship.  blender -b ship.blend -P view.py -- out=name [cam=key0|<frame>|port|top|along|windlass|...] [w=1920] [spp=64] [wet=0] [pose=0|1] [after=0|1] [crop=u0,v0,u1,v1 in key-0 px] [clay=1]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import bpy, sys, time, math, numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, (PROJ + "ship"))
t0 = time.time()
opt = dict(a.split("=", 1) for a in sys.argv[sys.argv.index("--") + 1 :])
sc = bpy.context.scene
import geom as G

r, cy = sc.render, sc.cycles
pr = bpy.context.preferences.addons["cycles"].preferences
pr.compute_device_type = "OPTIX"
pr.get_devices()
[setattr(d, "use", d.type == "OPTIX") for d in pr.devices]
sc.render.engine = "CYCLES"
cy.device = "GPU"
cy.samples = int(opt.get("spp", 64))
cy.use_adaptive_sampling = True
cy.adaptive_threshold = 0.02
cy.use_denoising = True
cy.denoiser = "OPTIX"
cy.denoising_input_passes = "RGB_ALBEDO_NORMAL"
cy.max_bounces = 4
cy.diffuse_bounces = 2
cy.glossy_bounces = 3
cy.caustics_reflective = cy.caustics_refractive = False
cy.sample_clamp_indirect = 4
cy.use_light_tree = False
r.use_persistent_data = False
W = int(opt.get("w", 1920))
r.resolution_x, r.resolution_y = W, round(W * 360 / 626 / 2) * 2
r.resolution_percentage = 100
sc["wet"] = float(opt.get("wet", 0))
root = bpy.data.objects["SHIP_ROOT"]
root["gun_pose"] = float(opt.get("pose", 0))
root["after_wave"] = int(opt.get("after", 0))
root.update_tag()
cam = sc.camera
c = opt.get("cam", "key0")


def look(eye, at, lens=29.134, up=(0, 0, 1)):
    e, a = Vector(eye), Vector(at)
    q = (a - e).to_track_quat("-Z", "Y")
    cam.matrix_world = Matrix.Translation(e) @ q.to_matrix().to_4x4()
    cam.data.lens = lens


V = dict(
    port=((29.0, 15.0, 7.5), (15.5, 0.0, -0.6), 32),
    top=((14.5, 0.01, 24.0), (14.5, 0, 0), 32),
    along=((9.4, 1.9, 1.75), (20.0, -0.2, 0.55), 26),
    windlass=((12.0, 3.0, 2.3), (14.1, 0.0, 0.55), 40),
    gun=((3.2, 5.6, 5.4), (6.4, 0.1, 3.2), 34),
    front=((13.2, 4.2, 3.6), (6.4, 0.0, 2.9), 34),
    shoulder=((17.2, 0.4, 1.9), (19.9, -1.9, 0.35), 34),
    tip=((18.6, 1.2, 1.9), (23.2, 0.0, 0.5), 34),
    stbd=((24.0, -14.0, 3.2), (13.0, 0.0, -0.5), 32),
    bol=((9.6, 5.4, 1.7), (11.0, 3.5, 0.2), 34),
    nose=((29.5, 5.2, 2.6), (22.6, 0.0, -0.4), 36),
    side=((3.4, 7.8, 3.2), (9.5, 4.5, 0.8), 30),
)
if c != "key0":
    if c.isdigit():
        m = np.load(G.ROOT + "ref/motion.npz")
        M0, E0, k = m["M0"], m["E0"], m["cam"][int(c) + 60]
        a = np.linalg.norm(k[:3])
        R = np.array(Matrix.Rotation(a, 3, Vector(k[:3] / a))) if a > 1e-9 else np.eye(3)
        M = R @ M0
        E = E0 + k[3:]
        q = np.eye(4)
        q[:3, 0], q[:3, 1], q[:3, 2], q[:3, 3] = M[0], -M[1], -M[2], E
        cam.matrix_world = Matrix(q.tolist())
    else:
        look(*V[c])
if c == "key0":  # whole stacked picture: wider view than one frame, same pixel scale
    u0, v0, u1, v1 = map(float, opt.get("crop", "0,0,626,360").split(","))
    s = W / (u1 - u0)
    r.resolution_x, r.resolution_y = W, int(round((v1 - v0) * s))
    cu, cv = (u0 + u1) / 2 - 0.5, (v0 + v1) / 2 - 0.5
    cam.data.sensor_width = 36.0
    cam.data.sensor_fit = "HORIZONTAL"
    f = 506.612 / (u1 - u0) * 36.0
    cam.data.lens = f
    cam.data.shift_x = (cu - 312.5) / (u1 - u0)
    cam.data.shift_y = -(cv - 179.5) / (u1 - u0)
if opt.get("aov"):  # aov=normal | pos : flat picture of normals or positions (for the outline check)
    m = bpy.data.materials.new("aov")
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    q = t.nodes.new("ShaderNodeNewGeometry")
    e = t.nodes.new("ShaderNodeEmission")
    o = t.nodes.new("ShaderNodeOutputMaterial")
    t.links.new(q.outputs["True Normal" if opt["aov"] == "normal" else "Position"], e.inputs[0])
    t.links.new(e.outputs[0], o.inputs[0])
    bpy.context.view_layer.material_override = m
    cy.use_denoising = False
    cy.samples = 1
    cy.max_bounces = 0
    cy.pixel_filter_type = "BOX"
    cy.filter_width = 0.01
    sc.world = None
if opt.get("clay") == "1":
    m = bpy.data.materials.new("clay")
    m.use_nodes = True
    bpy.context.view_layer.material_override = m
    [setattr(n.inputs["Base Color"], "default_value", (0.35, 0.35, 0.35, 1)) for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"]
bpy.context.view_layer.update()
s = r.image_settings
exr = opt.get("exr", "1") == "1"
s.media_type = "IMAGE"
s.file_format = "OPEN_EXR" if exr else "PNG"
s.color_depth = "16" if exr else "8"
s.color_mode = "RGB"
r.filepath = f"{PROJ}ship/out/{opt['out']}." + ("exr" if exr else "png")
t1 = time.time()
bpy.ops.render.render(write_still=True)
print(f"RENDER {opt['out']} {r.resolution_x}x{r.resolution_y} load {t1 - t0:.1f}s render {time.time() - t1:.1f}s")
