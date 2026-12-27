"""View from outside (breakdown film): blender -b --factory-startup -P out_render.py -- frames meshdir outdir width height samples [cam=side|front] [ship=clay|real] [cut=0/1]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import bpy, sys, os, time, json, numpy as np
from mathutils import Matrix, Vector

a = sys.argv[sys.argv.index("--") + 1 :]
fr = [int(x) for x in a[0].split(",")] if ":" not in a[0] else list(range(*map(int, a[0].split(":"))))
MD, OUT, W, H, SPP = a[1], a[2], int(a[3]), int(a[4]), int(a[5])
opt = dict(x.split("=") for x in a[6:])
os.makedirs(OUT, exist_ok=True)
sys.path[:0] = [(PROJ + "src"), (PROJ + "breakdown")]
bpy.ops.wm.open_mainfile(filepath=(HEAVY + "ship/ship.blend"))
import seacam, ship_full


def of_ship(o):
    while o.parent:
        o = o.parent
    return o.name == "SHIP_ROOT"


for o in list(bpy.data.objects):
    if not of_ship(o) or o.name.startswith(("BRIDGE_SHADOW", "BULKHEAD")):
        bpy.data.objects.remove(o)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
pr = bpy.context.preferences.addons["cycles"].preferences
pr.compute_device_type = "OPTIX"
pr.get_devices()
[setattr(d, "use", d.type == "OPTIX") for d in pr.devices]
cy = sc.cycles
cy.device = opt.get("dev", "GPU")
cy.samples = SPP
cy.use_adaptive_sampling = True
cy.adaptive_threshold = 0.02
cy.use_denoising = True
cy.denoiser = "OPTIX" if cy.device == "GPU" else "OPENIMAGEDENOISE"
cy.max_bounces = 5
cy.diffuse_bounces = 2
cy.glossy_bounces = 3
cy.caustics_reflective = cy.caustics_refractive = False
cy.sample_clamp_indirect = 4
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.film_transparent = False
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
vl = sc.view_layers[0]
s = sc.render.image_settings
s.file_format = "PNG"
s.color_depth = "8"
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
lp = N("ShaderNodeLightPath")
b2_ = N("ShaderNodeBackground")
rp2 = N("ShaderNodeValToRGB")
nt.links.new(sx.outputs["Z"], rp2.inputs[0])
nt.links.new(rp2.outputs[0], b2_.inputs[0])
e2 = rp2.color_ramp.elements
e2[0].position = 0.0
e2[0].color = (0.0165, 0.0215, 0.029, 1)
e2[1].position = 0.30
e2[1].color = (0.010, 0.0135, 0.0185, 1)
ms_ = N("ShaderNodeMixShader")
nt.links.new(lp.outputs["Is Camera Ray"], ms_.inputs[0])
nt.links.new(bg.outputs[0], ms_.inputs[1])
nt.links.new(b2_.outputs[0], ms_.inputs[2])
nt.links.new(ms_.outputs[0], out.inputs[0])
# the room is dark for the eye, the light on ship and water is an overcast sky e = rp.color_ramp.elements; e[0].position = 0; e[0].color = (.16, .18, .205, 1); e[1].position = 1; e[1].color = (.62, .66, .72, 1); m = e.new(.05); m.color = (.20, .225, .255, 1); m = e.new(.35); m.color = (.36, .395, .44, 1)
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 1.5
sun.data.angle = 0.35
sun.data.color = (1.0, 0.96, 0.90)
sun.rotation_euler = Vector((0.55, -0.62, 0.56)).to_track_quat("Z", "Y").to_euler()
sc.collection.objects.link(sun)


def nodes(m):
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    return t.nodes.new, t.links.new


def water():
    m = bpy.data.materials.new("water")
    N, L = nodes(m)
    at = lambda n, o="Fac": (lambda q: (setattr(q, "attribute_name", n), q.outputs[o])[1])(N("ShaderNodeAttribute"))
    mt = lambda op, x, y=None, z=None: (
        lambda q: (
            setattr(q, "operation", op),
            [
                L(v, q.inputs[i]) if hasattr(v, "links") else setattr(q.inputs[i], "default_value", v)
                for i, v in enumerate((x, y, z))
                if v is not None
            ],
            q.outputs[0],
        )[2]
    )(N("ShaderNodeMath"))
    lab = at("lab", "Vector")
    foam, air, cut = at("foam"), at("air"), at("cut")

    def noise(sc_, det=4.0, rough=0.55, off=0.0):
        q = N("ShaderNodeTexNoise")
        mp = N("ShaderNodeMapping")
        mp.inputs["Location"].default_value = (off, off * 0.7, 0)
        L(lab, mp.inputs[0])
        L(mp.outputs[0], q.inputs["Vector"])
        q.inputs["Scale"].default_value = sc_
        q.inputs["Detail"].default_value = det
        q.inputs["Roughness"].default_value = rough
        return q.outputs[0]

    lace = mt("ABSOLUTE", mt("SUBTRACT", noise(0.55, 5.0), 0.5))
    lace = mt("SUBTRACT", 1.0, mt("MULTIPLY", lace, 7.0))
    thr = mt("SUBTRACT", 1.02, mt("MULTIPLY", foam, 1.35))
    w1 = N("ShaderNodeMapRange")
    w1.interpolation_type = "SMOOTHSTEP"
    L(mt("SUBTRACT", mt("ADD", mt("MULTIPLY", lace, 0.55), mt("MULTIPLY", noise(1.7, 5.0, 0.6, 9.0), 0.45)), thr), w1.inputs[0])
    w1.inputs[1].default_value = -0.05
    w1.inputs[2].default_value = 0.22
    aw = N("ShaderNodeMapRange")
    aw.interpolation_type = "SMOOTHSTEP"
    L(mt("ADD", air, mt("MULTIPLY", mt("SUBTRACT", noise(0.8, 6.0, 0.6, 3.0), 0.5), 0.35)), aw.inputs[0])
    aw.inputs[1].default_value = 0.10
    aw.inputs[2].default_value = 0.46
    white = mt("MAXIMUM", mt("MULTIPLY", w1.outputs[0], mt("SUBTRACT", 1.0, cut)), aw.outputs[0])
    p = N("ShaderNodeBsdfPrincipled")
    p.inputs["Roughness"].default_value = 0.13
    p.inputs["IOR"].default_value = 1.33
    bc = N("ShaderNodeMix")
    bc.data_type = "RGBA"
    c = [i for i in bc.inputs if i.type == "RGBA"]
    c[0].default_value = (0.006, 0.030, 0.040, 1)
    c[1].default_value = (0.030, 0.150, 0.165, 1)
    L(at("bub"), bc.inputs[0])
    L([o for o in bc.outputs if o.type == "RGBA"][0], p.inputs["Base Color"])
    bp = N("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.55
    bp.inputs["Distance"].default_value = 0.22
    L(mt("ADD", noise(0.9, 7.0, 0.62, 21.0), mt("MULTIPLY", noise(3.6, 4.0, 0.6, 5.0), 0.28)), bp.inputs["Height"])
    L(bp.outputs[0], p.inputs["Normal"])
    d = N("ShaderNodeBsdfDiffuse")
    d.inputs["Color"].default_value = (0.78, 0.82, 0.84, 1)
    b2 = N("ShaderNodeBump")
    b2.inputs["Strength"].default_value = 0.7
    b2.inputs["Distance"].default_value = 0.3
    L(noise(1.9, 7.0, 0.65, 33.0), b2.inputs["Height"])
    L(b2.outputs[0], d.inputs["Normal"])
    mx = N("ShaderNodeMixShader")
    L(white, mx.inputs[0])
    L(p.outputs[0], mx.inputs[1])
    L(d.outputs[0], mx.inputs[2])
    geo = N("ShaderNodeNewGeometry")
    sp = N("ShaderNodeSeparateXYZ")
    L(geo.outputs["Position"], sp.inputs[0])
    mr = N("ShaderNodeMapRange")
    L(sp.outputs["Z"], mr.inputs[0])
    mr.inputs[1].default_value = -30.0
    mr.inputs[2].default_value = 9.0
    cr = N("ShaderNodeValToRGB")
    L(mr.outputs[0], cr.inputs[0])
    q = cr.color_ramp.elements
    q[0].color = (0.0125, 0.0165, 0.0225, 1)
    q[1].color = (0.050, 0.205, 0.235, 1)
    k = q.new(0.18)
    k.color = (0.0108, 0.020, 0.029, 1)
    k = q.new(0.462)
    k.color = (0.0045, 0.030, 0.046, 1)
    k = q.new(0.754)
    k.color = (0.018, 0.085, 0.110, 1)
    cw = N("ShaderNodeMix")
    cw.data_type = "RGBA"
    c = [i for i in cw.inputs if i.type == "RGBA"]
    L(aw.outputs[0], cw.inputs[0])
    L(cr.outputs[0], c[0])
    c[1].default_value = (0.62, 0.76, 0.78, 1)
    em = N("ShaderNodeEmission")
    L([o for o in cw.outputs if o.type == "RGBA"][0], em.inputs[0])
    em.inputs[1].default_value = 0.85
    m2 = N("ShaderNodeMixShader")
    L(cut, m2.inputs[0])
    L(mx.outputs[0], m2.inputs[1])
    L(em.outputs[0], m2.inputs[2])
    o = N("ShaderNodeOutputMaterial")
    L(m2.outputs[0], o.inputs[0])
    return m  # cut face: colour by height, white where air is mixed in


def plain(n, c, r=0.55):
    m = bpy.data.materials.new(n)
    m.use_nodes = True
    b = [q for q in m.node_tree.nodes if q.type == "BSDF_PRINCIPLED"][0]
    b.inputs["Base Color"].default_value = (*c, 1)
    b.inputs["Roughness"].default_value = r
    return m


WM, CL, GL, DR = water(), plain("clay", (0.34, 0.36, 0.39)), plain("glass", (0.02, 0.025, 0.03), 0.15), plain("drops", (0.86, 0.90, 0.92), 0.6)
root = bpy.data.objects["SHIP_ROOT"]
if opt.get("ship", "clay") == "clay":
    for o in bpy.data.objects:
        if o.type == "MESH":
            [setattr(sl, "material", CL) for sl in o.material_slots]
            (o.data.materials.append(CL) if not o.material_slots else None)
HM = bpy.data.materials.new("hullclay")
N, L = nodes(HM)
tc_ = N("ShaderNodeTexCoord")
tc_.object = root
sp_ = N("ShaderNodeSeparateXYZ")
L(tc_.outputs["Object"], sp_.inputs[0])
mr_ = N("ShaderNodeMapRange")
L(sp_.outputs["Z"], mr_.inputs[0])
mr_.inputs[1].default_value = -6.32
mr_.inputs[2].default_value = -6.28
mx_ = N("ShaderNodeMix")
mx_.data_type = "RGBA"
c_ = [i for i in mx_.inputs if i.type == "RGBA"]
L(mr_.outputs[0], mx_.inputs[0])
c_[0].default_value = (0.17, 0.035, 0.028, 1)
c_[1].default_value = (0.34, 0.36, 0.39, 1)
pb = N("ShaderNodeBsdfPrincipled")
pb.inputs["Roughness"].default_value = 0.5
L([o for o in mx_.outputs if o.type == "RGBA"][0], pb.inputs["Base Color"])
L(pb.outputs[0], N("ShaderNodeOutputMaterial").inputs[0])  # grey above, red-brown below the waterline
for o in bpy.data.objects:
    if o.name.startswith("HULL"):
        [setattr(sl, "material", HM) for sl in o.material_slots]
ship_full.add(root, CL, GL, HM)


def weld(
    v, t
):  # marching cubes puts several vertices on one place where the surface goes through a corner: their normals break and leave black specks
    u, i, k = np.unique(np.round(v.astype(np.float64) * 1e4).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    t = i[k.ravel()][t]
    e1, e2 = v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2]) & (np.linalg.norm(np.cross(e1, e2), axis=1) > 1e-7)
    return t[ok].astype(np.int32)


def mesh(z):
    me = bpy.data.meshes.new("sea")
    v, t = z["v"], weld(z["v"], z["t"])
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", v.ravel())
    me.loops.add(t.size)
    me.loops.foreach_set("vertex_index", t.ravel())
    me.polygons.add(len(t))
    me.polygons.foreach_set("loop_start", np.arange(0, t.size, 3, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(t), bool))
    me.update(calc_edges=False)
    for n in ("foam", "bub", "air", "cut"):
        me.attributes.new(n, "FLOAT", "POINT").data.foreach_set("value", z[n].astype(np.float32))
    me.attributes.new("lab", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", np.c_[z["lab"], 0 * z["lab"][:, 0]].astype(np.float32).ravel())
    me.materials.append(WM)
    ob = bpy.data.objects.new("sea", me)
    sc.collection.objects.link(ob)
    return ob


def deep(z, x0, x1):  # the cut face goes on downwards into the dark
    n = 120
    xs = np.linspace(x0, x1, n)
    zs = np.linspace(-12.30, -31.0, 20)
    V = [(x, float(z["yc"]) + 0.004, q) for x in xs for q in zs]
    F = [(i * 20 + j, i * 20 + j + 1, i * 20 + j + 21, i * 20 + j + 20) for i in range(n - 1) for j in range(19)]
    me = bpy.data.meshes.new("deep")
    me.from_pydata(V, [], F)
    me.attributes.new("cut", "FLOAT", "POINT").data.foreach_set("value", np.ones(len(V), np.float32))
    [me.attributes.new(q, "FLOAT", "POINT") for q in ("foam", "bub", "air")]
    me.attributes.new("lab", "FLOAT_VECTOR", "POINT")
    me.materials.append(WM)
    ob = bpy.data.objects.new("deep", me)
    sc.collection.objects.link(ob)
    return ob


def drops(z):
    P = z["dp"]
    k = np.ones(len(P), bool)
    if opt.get("cut") == "1":
        k = P[:, 1] < float(z["yc"]) + 0.5
    n = int(k.sum())
    if not n:
        return None
    pc = bpy.data.pointclouds.new("d")
    pc.resize(n)
    pc.attributes["position"].data.foreach_set("vector", P[k].astype(np.float32).ravel())
    r = pc.attributes.get("radius") or pc.attributes.new("radius", "FLOAT", "POINT")
    r.data.foreach_set("value", np.clip(z["dr"][k], 0.02, 0.09).astype(np.float32))
    pc.materials.append(DR)
    ob = bpy.data.objects.new("d", pc)
    sc.collection.objects.link(ob)
    return ob


sxm = lambda f: float(np.mean([seacam.ship(g)[0][0] for g in range(max(f - 45, 0), f + 46, 5)]))
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.clip_end = 3000
cam.data.sensor_fit = "HORIZONTAL"
cam.data.sensor_width = 36
if "jobs" in opt:  # list of pictures: mesh file, frame of the clip, camera (eye, target, up or the place of the phone), focal length
    last = None
    new = []
    J = json.load(open(opt["jobs"]))
    k0, k1 = [int(q) for q in opt.get("part", "0,99999").split(",")]
    for n, j in enumerate(J):
        if not k0 <= n < k1 or os.path.exists(j["out"]):
            continue
        t0 = time.time()
        f = j["f"]
        if j["mesh"] != last:
            for o in new:
                me = o.data
                bpy.data.objects.remove(o)
                (bpy.data.meshes if isinstance(me, bpy.types.Mesh) else bpy.data.pointclouds).remove(me)
            z = np.load(j["mesh"])
            org = z["org"]
            last = j["mesh"]
            opt["cut"] = "1"
            new = [o for o in (mesh(z), drops(z), deep(z, sxm(f) - org[0] + 18.8 - 47.4, sxm(f) - org[0] + 18.8 + 66.4)) if o]
        eye, A, S, M = seacam.cam(f)
        r = np.eye(4)
        r[:3, :3] = M
        r[:3, 3] = S - M @ seacam.G - org
        root.matrix_world = Matrix(r.tolist())
        root["after_wave"], root["gun_pose"], sc["wet"] = 0, 0.0, 0.15
        root.update_tag()
        sc.frame_set(f)
        R_ = np.array(j["R"])
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2] = R_[0], -R_[1], -R_[2]
        m[:3, 3] = np.array(j["eye"]) - org
        cam.matrix_world = Matrix(m.tolist())
        cam.data.lens = j["lens"]
        cam.data.clip_start = 0.05
        bpy.context.view_layer.update()
        sc.render.filepath = j["out"]
        t1 = time.time()
        bpy.ops.render.render(write_still=True)
        print("JOB", n, "load", round(t1 - t0, 1), "render", round(time.time() - t1, 1), flush=True)
    print("JOBS DONE", flush=True)
    sys.exit()
for f in fr:
    t0 = time.time()
    z = np.load(f"{MD}/{f:04d}.npz")
    org = z["org"]
    eye, A, S, M = seacam.cam(f)
    r = np.eye(4)
    r[:3, :3] = M
    r[:3, 3] = S - M @ seacam.G - org
    root.matrix_world = Matrix(r.tolist())
    root["after_wave"], root["gun_pose"], sc["wet"] = 0, 0.0, 0.15
    root.update_tag()
    sc.frame_set(f)
    new = [
        o for o in (mesh(z), drops(z), deep(z, sxm(f) - org[0] + 18.8 - 47.4, sxm(f) - org[0] + 18.8 + 66.4) if opt.get("cut") == "1" else None) if o
    ]
    xs = np.array([seacam.cam(g)[2] for g in range(max(f - 45, 0), f + 46, 5)]).mean(0) - org
    L_ = {"side": ((52.0, 86.0, 13.5), (40.0, 0.0, -0.5), 34.0), "front": ((92.0, 46.0, 9.0), (34.0, 0.0, 1.0), 40.0)}[opt.get("cam", "side")]
    p = Vector((xs[0] + L_[0][0], L_[0][1], L_[0][2]))
    q = Vector((xs[0] + L_[1][0], L_[1][1] + xs[1], L_[1][2]))
    cam.location = p
    cam.rotation_euler = (q - p).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = float(opt.get("lens", L_[2]))
    if opt.get("move") == "1":  # the slow way of the camera through the great wave: a little closer, following the bow
        u = np.clip((f - 392) / 179.0, 0, 1)
        u = u * u * (3 - 2 * u)
        p = Vector((xs[0] + 47.0 - 5.0 * u, 88.0, 12.5 + 3.0 * u))
        q = Vector((xs[0] + 39.5 - 5.5 * u, xs[1], 0.2 + 0.8 * u))
        cam.location = p
        cam.rotation_euler = (q - p).to_track_quat("-Z", "Y").to_euler()
        cam.data.lens = 35.5 + 9.5 * u
    if "view" in opt:
        v_ = [float(q) for q in opt["view"].split(",")]
        p = Vector((xs[0] + v_[0], xs[1] + v_[1], v_[2]))
        q = Vector((xs[0] + v_[3], xs[1] + v_[4], v_[5]))
        cam.location = p
        cam.rotation_euler = (q - p).to_track_quat("-Z", "Y").to_euler()
        cam.data.lens = v_[6]
    bpy.context.view_layer.update()
    mw = np.array(cam.matrix_world)
    json.dump(
        dict(
            org=org.tolist(),
            cam=mw.tolist(),
            lens=cam.data.lens,
            S=S.tolist(),
            M=np.asarray(M).tolist(),
            yc=float(z["yc"]) if "yc" in z.files else 0.0,
        ),
        open(f"{OUT}/{f:04d}.json", "w"),
    )
    t1 = time.time()
    sc.render.filepath = f"{OUT}/{f:04d}.png"
    if opt.get("keep") == "1" and os.path.exists(sc.render.filepath):
        [bpy.data.objects.remove(o) for o in new]
        continue
    bpy.ops.render.render(write_still=True)
    print("FRAME", f, "load", round(t1 - t0, 1), "render", round(time.time() - t1, 1), flush=True)
    for o in new:
        me = o.data
        bpy.data.objects.remove(o)
        (bpy.data.meshes if isinstance(me, bpy.types.Mesh) else bpy.data.pointclouds).remove(me)
