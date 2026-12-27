"""Blender: renders sea (and ship, spray) of given frames. blender -b --factory-startup -P render.py -- frames(a:b:s or list) width samples outdir [ship=block|full|none] [water=0/1]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import bpy, sys, os, time, json, numpy as np
from mathutils import Matrix

a = sys.argv[sys.argv.index("--") + 1 :]
fr = [int(x) for x in a[0].split(",")] if ":" not in a[0] else list(range(*map(int, a[0].split(":"))))
W, SPP, OUT = int(a[1]), int(a[2]), a[3]
opt = dict(x.split("=") for x in a[4:])
GEO = opt.get("geo", (HEAVY + "geo")) + "/"
os.makedirs(OUT, exist_ok=True)
H = round(W * 360 / 626 / 2) * 2
kind = opt.get("ship", "full")
if kind == "full":
    bpy.ops.wm.open_mainfile(filepath=opt.get("shipfile", (HEAVY + "ship/ship.blend")))


def of_ship(o):
    while o.parent:
        o = o.parent
    return o.name == "SHIP_ROOT"


for o in list(bpy.data.objects):
    if kind != "full" or not of_ship(o):
        bpy.data.objects.remove(o)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
pr = bpy.context.preferences.addons["cycles"].preferences
pr.compute_device_type = "OPTIX"
pr.get_devices()
[setattr(d, "use", d.type == "OPTIX") for d in pr.devices]
cy = sc.cycles
cy.device = "GPU"
cy.samples = SPP
cy.use_adaptive_sampling = True
cy.adaptive_threshold = 0.02
cy.use_denoising = True
cy.denoiser = "OPTIX"
cy.denoising_input_passes = "RGB_ALBEDO_NORMAL"
cy.max_bounces = 4
cy.diffuse_bounces = 2
cy.glossy_bounces = 3
cy.caustics_reflective = False
cy.caustics_refractive = False
cy.sample_clamp_indirect = 4
cy.use_light_tree = False
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.film_transparent = True
sc.render.use_persistent_data = False
sc.view_settings.view_transform = "Raw" if False else "Standard"
vl = sc.view_layers[0]
vl.use_pass_z = True
vl.use_pass_object_index = True
vl.use_pass_diffuse_color = False
vl.use_pass_emit = True
av = vl.aovs.add()
av.name = "fo"
av.type = "VALUE"
av = vl.aovs.add()
av.name = "wa"
av.type = "VALUE"
s = sc.render.image_settings
s.media_type = "MULTI_LAYER_IMAGE" if hasattr(s, "media_type") else None
s.file_format = "OPEN_EXR_MULTILAYER"
s.color_depth = "16"
s.exr_codec = "DWAA"
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.sensor_width = 36
cam.data.sensor_fit = "HORIZONTAL"
cam.data.lens = 506.6 / 626 * 36
cam.data.clip_start = 0.05
cam.data.clip_end = 5000
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
nt = w.node_tree
nt.nodes.clear()
N = nt.nodes.new
out = N("ShaderNodeOutputWorld")
bg = N("ShaderNodeBackground")
tc = N("ShaderNodeTexCoord")
sx = N("ShaderNodeSeparateXYZ")
rp = N("ShaderNodeValToRGB")
nt.links.new(tc.outputs["Generated"], sx.inputs[0])
nt.links.new(sx.outputs["Z"], rp.inputs[0])
nt.links.new(rp.outputs[0], bg.inputs[0])
nt.links.new(bg.outputs[0], out.inputs[0])
e = rp.color_ramp.elements
e[0].position = 0
e[0].color = (0.40, 0.43, 0.47, 1)
e[1].position = 1
e[1].color = (1.02, 1.05, 1.10, 1)
m = e.new(0.12)
m.color = (0.54, 0.57, 0.61, 1)
m = e.new(0.5)
m.color = (0.86, 0.89, 0.94, 1)  # overcast: brighter towards the zenith


def water_mat(skirt=False):
    m = bpy.data.materials.new("water_edge" if skirt else "water")
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    N, L = t.nodes.new, t.links.new
    at = lambda n: (lambda q: (setattr(q, "attribute_name", n), q)[1])(N("ShaderNodeAttribute"))
    nr, bo, fo, ro = at("nrm"), at("body"), at("foam"), at("rough")
    p = N("ShaderNodeBsdfPrincipled")
    p.inputs["Base Color"].default_value = (0, 0, 0, 1)
    p.inputs["IOR"].default_value = 1.333
    p.inputs["Emission Strength"].default_value = 1
    L(bo.outputs["Color"], p.inputs["Emission Color"])
    L(ro.outputs["Fac"], p.inputs["Roughness"])
    L(nr.outputs["Vector"], p.inputs["Normal"])
    d = N("ShaderNodeBsdfDiffuse")
    ti = at("tint")
    mc = N("ShaderNodeMix")
    mc.data_type = "RGBA"
    ca = [i for i in mc.inputs if i.type == "RGBA"]
    ca[0].default_value = (0.84, 0.865, 0.875, 1)
    ca[1].default_value = (0.42, 0.77, 0.79, 1)
    L(ti.outputs["Fac"], mc.inputs[0])
    L([o_ for o_ in mc.outputs if o_.type == "RGBA"][0], d.inputs["Color"])
    L(nr.outputs["Vector"], d.inputs["Normal"])
    mx = N("ShaderNodeMixShader")
    L(fo.outputs["Fac"], mx.inputs[0])
    L(p.outputs[0], mx.inputs[1])
    if skirt:
        tr = N("ShaderNodeBsdfTranslucent")
        ad = N("ShaderNodeAddShader")
        L([o_ for o_ in mc.outputs if o_.type == "RGBA"][0], tr.inputs["Color"])
        L(nr.outputs["Vector"], tr.inputs["Normal"])
        L(d.outputs[0], ad.inputs[0])
        L(tr.outputs[0], ad.inputs[1])
        fo_ = ad  # quads seen from the side: light from both sides, or they turn black
    else:
        fo_ = d
    em = N("ShaderNodeEmission")
    L(at("lit").outputs["Color"], em.inputs["Color"])
    m2 = N("ShaderNodeMixShader")
    L(at("glow").outputs["Fac"], m2.inputs[0])
    L(fo_.outputs[0], m2.inputs[1])
    L(em.outputs[0], m2.inputs[2])
    L(m2.outputs[0], mx.inputs[2])  # closed white water of the great crest: light that has gone through many bubbles, shaded in wmesh.py
    o = N("ShaderNodeOutputMaterial")
    L(mx.outputs[0], o.inputs[0])
    ao = N("ShaderNodeOutputAOV")
    ao.aov_name = "fo"
    L(fo.outputs["Fac"], ao.inputs["Value"])
    a1 = N("ShaderNodeOutputAOV")
    a1.aov_name = "wa"
    a1.inputs["Value"].default_value = 1.0
    return m


WM, WE = water_mat(), water_mat(True)


def deck_mat():  # foam on the ship's deck: white where there is foam, nothing in between (the wet paint stays visible)
    m = bpy.data.materials.new("deck_foam")
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    N, L = t.nodes.new, t.links.new
    at = lambda n: (lambda q: (setattr(q, "attribute_name", n), q)[1])(N("ShaderNodeAttribute"))
    fo, nr = at("foam"), at("nrm")
    d = N("ShaderNodeBsdfDiffuse")
    rp_ = N("ShaderNodeValToRGB")
    rp_.color_ramp.elements[0].position = 0.25
    rp_.color_ramp.elements[0].color = (0.40, 0.44, 0.46, 1)
    rp_.color_ramp.elements[1].position = 1.0
    rp_.color_ramp.elements[1].color = (0.70, 0.73, 0.75, 1)
    ti = at("tint")
    L(ti.outputs["Fac"], rp_.inputs[0])
    L(rp_.outputs[0], d.inputs["Color"])
    L(nr.outputs["Vector"], d.inputs["Normal"])
    mx = N("ShaderNodeMixShader")
    L(fo.outputs["Fac"], mx.inputs[0])
    L(N("ShaderNodeBsdfTransparent").outputs[0], mx.inputs[1])
    L(d.outputs[0], mx.inputs[2])
    o = N("ShaderNodeOutputMaterial")
    L(mx.outputs[0], o.inputs[0])
    for n in ("fo", "wa"):
        ao = N("ShaderNodeOutputAOV")
        ao.aov_name = n
        L(fo.outputs["Fac"], ao.inputs["Value"])
    return m


WD = deck_mat()


def build(name, d, mat, key="quads"):
    me = bpy.data.meshes.new(name)
    P = d["P"]
    q = d[key]
    k = q.shape[1]
    me.vertices.add(len(P))
    me.vertices.foreach_set("co", P.astype(np.float32).ravel())
    me.loops.add(q.size)
    me.loops.foreach_set("vertex_index", q.astype(np.int32).ravel())
    me.polygons.add(len(q))
    me.polygons.foreach_set("loop_start", np.arange(0, q.size, k, dtype=np.int32))
    me.update(calc_edges=False)
    for n, src, ty, prop in (
        ("nrm", "n", "FLOAT_VECTOR", "vector"),
        ("body", "body", "FLOAT_VECTOR", "vector"),
        ("foam", "foam", "FLOAT", "value"),
        ("rough", "rough", "FLOAT", "value"),
        ("tint", "tint", "FLOAT", "value"),
        ("glow", "glow", "FLOAT", "value"),
        ("lit", "lit", "FLOAT_VECTOR", "vector"),
    ):
        if src not in d:
            continue
        me.attributes.new(n, ty, "POINT").data.foreach_set(prop, d[src].astype(np.float32).ravel())
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    ob.pass_index = 1
    sc.collection.objects.link(ob)
    if key == "skirt":
        ob.visible_diffuse = ob.visible_glossy = ob.visible_shadow = ob.visible_transmission = False
    return ob


DM = bpy.data.materials.new("drops")
DM.use_nodes = True
b = [n for n in DM.node_tree.nodes if n.type == "BSDF_PRINCIPLED"][0]
b.inputs["Base Color"].default_value = (0.90, 0.93, 0.95, 1)
b.inputs["Roughness"].default_value = 0.6
b.inputs["Specular IOR Level"].default_value = 0.3


def points(z):
    pc = bpy.data.pointclouds.new("drops")
    n = len(z["P"])
    pc.resize(n)
    pc.attributes["position"].data.foreach_set("vector", z["P"].astype(np.float32).ravel())
    r = pc.attributes.get("radius") or pc.attributes.new("radius", "FLOAT", "POINT")
    r.data.foreach_set("value", z["r"].astype(np.float32))
    pc.materials.append(DM)
    ob = bpy.data.objects.new("drops", pc)
    ob.pass_index = 3
    sc.collection.objects.link(ob)
    return ob


sys.path.insert(0, (PROJ + "src"))
if kind == "full":
    root = bpy.data.objects["SHIP_ROOT"]
    for o in bpy.data.objects:
        if of_ship(o):
            o.pass_index = 2
    for n, g in (("DECK_PAINT", 1.10), ("GUNDECK_PAINT", 1.05), ("PAINT_PLATE", 0.86)):  # paint brightness against the original (shipcol.py)
        t = bpy.data.materials[n].node_tree
        b = [q for q in t.nodes if q.type == "BSDF_PRINCIPLED"][0]
        i = b.inputs["Base Color"]
        if i.is_linked:
            v = t.nodes.new("ShaderNodeVectorMath")
            v.operation = "SCALE"
            v.inputs["Scale"].default_value = g
            q = i.links[0].from_socket
            t.links.new(q, v.inputs[0])
            t.links.new(v.outputs[0], i)
else:
    root = bpy.data.objects.new("ROOT", None)
    sc.collection.objects.link(root)
WET = (
    (-60, 0.12),
    (74, 0.12),
    (90, 0.28),
    (200, 0.2),
    (232, 0.3),
    (400, 0.22),
    (430, 0.38),
    (505, 0.32),
    (522, 0.35),
    (534, 1.0),
    (1400, 1.0),
)  # wetness of the ship over time
if kind == "block":
    z = np.load((HEAVY + "ship/block.npz"))
    g = bpy.data.materials.new("grey")
    g.use_nodes = True
    b = [n for n in g.node_tree.nodes if n.type == "BSDF_PRINCIPLED"][0]
    b.inputs["Base Color"].default_value = (0.22, 0.225, 0.235, 1)
    b.inputs["Roughness"].default_value = 0.6
    for i in range(sum(k.startswith("v") for k in z.files)):
        if i == 3:
            continue  # the bridge wall is behind the camera
        me = bpy.data.meshes.new(f"b{i}")
        me.from_pydata(z[f"v{i}"].tolist(), [], z[f"f{i}"].tolist())
        me.materials.append(g)
        ob = bpy.data.objects.new(f"b{i}", me)
        ob.pass_index = 2
        ob.parent = root
        sc.collection.objects.link(ob)
import seacam

for f in fr:
    t0 = time.time()
    eye, A, S, M = seacam.cam(f)
    c = np.eye(4)
    c[:3, 0], c[:3, 1], c[:3, 2] = A[0], -A[1], -A[2]
    cam.matrix_world = Matrix(c.tolist())
    r = np.eye(4)
    r[:3, :3] = M
    r[:3, 3] = S - M @ seacam.G - eye
    root.matrix_world = Matrix(r.tolist())
    new = []
    if kind == "full":
        late = int(f >= 590)
        root["after_wave"], root["gun_pose"], sc["wet"] = late, float(late), float(opt.get("wet", np.interp(f, *np.array(WET).T)))
        root.update_tag()
        sc.update_tag()
        sc.frame_set(f)
    for n in ("sea", "flip"):
        fn = GEO + f"{n}_{f:04d}.npz"
        if os.path.exists(fn):
            z = np.load(fn)
            new.append(build(n, z, WM))
            if "skirt" in z.files and len(z["skirt"]):
                new.append(build(n + "_sk", z, WE, "skirt"))
    fn = GEO + f"deck_{f:04d}.npz"
    if os.path.exists(fn) and kind != "none":
        new.append(build("deck", np.load(fn), WD))
        new[-1].pass_index = 1
        new[-1].visible_shadow = False
    fn = GEO + f"drops_{f:04d}.npz"
    if os.path.exists(fn):
        new.append(points(np.load(fn)))
    t1 = time.time()
    sc.render.filepath = OUT + f"/{f:04d}.exr"
    bpy.ops.render.render(write_still=True)
    print("FRAME", f, "load", round(t1 - t0, 1), "render", round(time.time() - t1, 1), flush=True)
    for o in new:
        me = o.data
        bpy.data.objects.remove(o)
        (bpy.data.meshes if isinstance(me, bpy.types.Mesh) else bpy.data.pointclouds).remove(me)
