"""One moment of the film as a Blender file that opens on its own: the great wave stands in front of the bow (frame 498).

    blender -b --factory-startup -P breakdown/frozen.py -- out.blend [geo=folder with sea_0498.npz ... from src/wmesh.py] [mesh=closed sea from breakdown/out_mesh.py] [cut=the same sea cut open]

Scene "1_OUTSIDE": the simulated block of sea as one closed surface, the ship, a camera that flies from the place of the phone out to the side (press play).
Scene "2_PHONE":   exactly what the film renders for this frame: the surface that src/wmesh.py makes for the eye of the phone, the materials of src/render.py. F12 gives the raw picture before mist, glass and phone (src/comp.py, src/glass.py).
"""

import bpy, json, os, sys
import numpy as np
from mathutils import Matrix, Vector

F = 498
a = sys.argv[sys.argv.index("--") + 1 :]
OUT = os.path.abspath(a[0])
opt = dict(x.split("=", 1) for x in a[1:])
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT + "/src", ROOT + "/breakdown"]
from paths import HEAVY

GEO, MESH, CUT = opt.get("geo", HEAVY + "geo_d2"), opt.get("mesh", HEAVY + "bd/m_full/0498.npz"), opt.get("cut", "")
bpy.ops.wm.open_mainfile(filepath=HEAVY + "ship/ship.blend")
import seacam, ship_full  # noqa: E402  (they need the paths above)

# ---------------------------------------------------------------- the ship at frame 498
one = bpy.context.scene
one.name = "1_OUTSIDE"
ship = bpy.data.objects["SHIP_ROOT"]


def of_ship(o):
    while o.parent:
        o = o.parent
    return o == ship


for o in list(bpy.data.objects):
    if not of_ship(o) or o.name.startswith(("BRIDGE_SHADOW", "BULKHEAD")):
        bpy.data.objects.remove(o)
for c in list(bpy.data.collections):
    if not c.all_objects:
        bpy.data.collections.remove(c)

z = np.load(MESH)
org = z["org"]  # the file has its origin near the bow: small numbers, exact display
eye, A, S, M = seacam.cam(F)  # place and axes of the phone; place and rotation of the ship
m = np.eye(4)
m[:3, :3], m[:3, 3] = M, S - M @ seacam.G - org
ship.matrix_world = Matrix(m.tolist())
ship["after_wave"], ship["gun_pose"], one["wet"] = 0, 0.0, 0.15
ship.update_tag()


def collection(name, scene=one):
    c = bpy.data.collections.new(name)
    scene.collection.children.link(c)
    return c


def nodes(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, m.node_tree.nodes.new, m.node_tree.links.new


def principled(name, colour, rough):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*colour, 1)
    b.inputs["Roughness"].default_value = rough
    return m


# ---------------------------------------------------------------- the sea as one closed surface
HAZE = (0.46, 0.495, 0.54)


def water():
    m, N, L = nodes("water")

    def attribute(n, out="Fac"):
        q = N("ShaderNodeAttribute")
        q.attribute_name = n
        return q.outputs[out]

    def math(op, x, y=None):
        q = N("ShaderNodeMath")
        q.operation = op
        for i, v in enumerate((x, y)):
            if hasattr(v, "links"):
                L(v, q.inputs[i])
            elif v is not None:
                q.inputs[i].default_value = v
        return q.outputs[0]

    def step(x, lo, hi):
        q = N("ShaderNodeMapRange")
        q.interpolation_type = "SMOOTHSTEP"
        L(x, q.inputs[0])
        q.inputs[1].default_value, q.inputs[2].default_value = lo, hi
        return q.outputs[0]

    label = attribute("lab", "Vector")  # coordinates that flow with the water: the pattern is carried along and pulled

    def noise(scale, detail=4.0, rough=0.55, shift=0.0):
        q, mp = N("ShaderNodeTexNoise"), N("ShaderNodeMapping")
        mp.inputs["Location"].default_value = (shift, shift * 0.7, 0)
        L(label, mp.inputs[0])
        L(mp.outputs[0], q.inputs["Vector"])
        for k, v in (("Scale", scale), ("Detail", detail), ("Roughness", rough)):
            q.inputs[k].default_value = v
        return q.outputs[0]

    def bump(height, strength, distance, target):
        q = N("ShaderNodeBump")
        q.inputs["Strength"].default_value, q.inputs["Distance"].default_value = strength, distance
        L(height, q.inputs["Height"])
        L(q.outputs[0], target)

    def pattern(sx_, sy_, scale, detail, rough, twist, shift):
        """noise on stretched flow coordinates: foam is drawn out into long threads where the water runs up the wave"""
        q, mp = N("ShaderNodeTexNoise"), N("ShaderNodeMapping")
        mp.inputs["Scale"].default_value, mp.inputs["Location"].default_value = (sx_, sy_, 1), (shift, shift * 0.7, 0)
        L(label, mp.inputs[0])
        L(mp.outputs[0], q.inputs["Vector"])
        for k, v in (("Scale", scale), ("Detail", detail), ("Roughness", rough), ("Distortion", twist)):
            q.inputs[k].default_value = v
        return q.outputs[0]

    def ridge(x, width):
        return math("SUBTRACT", 1.0, math("MULTIPLY", math("ABSOLUTE", math("SUBTRACT", x, 0.5)), 1.0 / width))

    air, cut = attribute("air"), attribute("cut")
    pos, xyz = N("ShaderNodeNewGeometry"), N("ShaderNodeSeparateXYZ")
    L(pos.outputs["Position"], xyz.inputs[0])
    z_ = xyz.outputs["Z"]
    threads = math(
        "MULTIPLY", step(ridge(pattern(0.17, 0.80, 1.0, 8.0, 0.66, 0.7, 9.0), 0.046), 0.0, 0.85), step(noise(0.16, 6.0, 0.66, 14.0), 0.45, 0.60)
    )
    lace = math(
        "MULTIPLY", step(ridge(pattern(0.36, 0.50, 1.0, 9.0, 0.68, 0.9, 27.0), 0.046), 0.0, 0.9), step(noise(0.07, 3.0, 0.55, 40.0), 0.50, 0.66)
    )
    froth = step(math("ADD", air, math("MULTIPLY", math("SUBTRACT", noise(0.8, 6.0, 0.6, 3.0), 0.5), 0.55)), 0.10, 0.50)
    white = math("MAXIMUM", math("MULTIPLY", math("MULTIPLY", math("MAXIMUM", threads, lace), 0.80), math("SUBTRACT", 1.0, cut)), froth)

    # light that comes back out of the water: dark blue below, turquoise where the crest gets thin (the values of the film's own water, by height)
    p = N("ShaderNodeBsdfPrincipled")
    p.inputs["Base Color"].default_value, p.inputs["IOR"].default_value, p.inputs["Emission Strength"].default_value = (0, 0, 0, 1), 1.333, 1
    p.inputs["Roughness"].default_value = 0.12
    level, deep = N("ShaderNodeMapRange"), N("ShaderNodeValToRGB")
    L(z_, level.inputs[0])
    level.inputs[1].default_value, level.inputs[2].default_value = -4.0, 9.0
    L(level.outputs[0], deep.inputs[0])
    e = deep.color_ramp.elements
    e[0].color, e[1].color = (0.0100, 0.0405, 0.0715, 1), (0.0560, 0.2500, 0.3350, 1)
    for x, col in (
        (0.27, (0.0112, 0.0445, 0.0775, 1)),
        (0.42, (0.0187, 0.0699, 0.1149, 1)),
        (0.58, (0.0251, 0.0914, 0.1463, 1)),
        (0.68, (0.0360, 0.1420, 0.2100, 1)),
        (0.80, (0.0530, 0.2300, 0.3120, 1)),
    ):
        e.new(x).color = col
    L(deep.outputs[0], p.inputs["Emission Color"])
    chop = math(
        "ADD",
        math("MULTIPLY", noise(0.16, 5.0, 0.55, 51.0), 1.0),
        math("ADD", math("MULTIPLY", noise(0.9, 7.0, 0.62, 21.0), 0.22), math("MULTIPLY", noise(3.6, 4.0, 0.6, 5.0), 0.05)),
    )
    bump(chop, 0.85, 1.6, p.inputs["Normal"])
    d = N("ShaderNodeBsdfDiffuse")
    d.inputs["Color"].default_value = (0.84, 0.865, 0.875, 1)
    bump(noise(1.9, 7.0, 0.65, 33.0), 0.7, 0.3, d.inputs["Normal"])
    skin = N("ShaderNodeMixShader")
    L(white, skin.inputs[0])
    L(p.outputs[0], skin.inputs[1])
    L(d.outputs[0], skin.inputs[2])

    # the face of the cut: colour by height, pale where air is mixed in
    height, ramp = N("ShaderNodeMapRange"), N("ShaderNodeValToRGB")
    L(z_, height.inputs[0])
    height.inputs[1].default_value, height.inputs[2].default_value = -30.0, 9.0
    L(height.outputs[0], ramp.inputs[0])
    e = ramp.color_ramp.elements
    e[0].color, e[1].color = (0.0125, 0.0165, 0.0225, 1), (0.050, 0.205, 0.235, 1)
    for x, col in ((0.18, (0.0108, 0.020, 0.029, 1)), (0.462, (0.0045, 0.030, 0.046, 1)), (0.754, (0.018, 0.085, 0.110, 1))):
        e.new(x).color = col
    face = N("ShaderNodeMix")
    face.data_type = "RGBA"
    c = [i for i in face.inputs if i.type == "RGBA"]
    L(froth, face.inputs[0])
    L(ramp.outputs[0], c[0])
    c[1].default_value = (0.62, 0.76, 0.78, 1)
    em = N("ShaderNodeEmission")
    L(next(o for o in face.outputs if o.type == "RGBA"), em.inputs[0])
    em.inputs[1].default_value = 0.85
    both = N("ShaderNodeMixShader")
    L(cut, both.inputs[0])
    L(skin.outputs[0], both.inputs[1])
    L(em.outputs[0], both.inputs[2])

    # salt air: far water goes over into the sky
    far, haze, air_ = N("ShaderNodeCameraData"), N("ShaderNodeEmission"), N("ShaderNodeMixShader")
    haze.inputs["Color"].default_value = (*HAZE, 1)
    L(math("SUBTRACT", 1.0, math("EXPONENT", math("DIVIDE", far.outputs["View Distance"], -520.0))), air_.inputs[0])
    L(both.outputs[0], air_.inputs[1])
    L(haze.outputs[0], air_.inputs[2])
    L(air_.outputs[0], N("ShaderNodeOutputMaterial").inputs[0])
    return m


def weld(v, t):
    """marching cubes puts several vertices on one place where the surface goes through a corner: one of them is enough"""
    _, i, k = np.unique(np.round(v.astype(np.float64) * 1e4).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    t = i[k.ravel()][t]
    e1, e2 = v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2]) & (np.linalg.norm(np.cross(e1, e2), axis=1) > 1e-7)]
    used, new = np.unique(t, return_inverse=True)
    return used, new.reshape(-1, 3).astype(np.int32)


def tidy(a, bits):
    """keeps so many binary places: nothing one could see, but the file gets much smaller"""
    return np.round(np.asarray(a, np.float64) * 2.0**bits) / 2.0**bits


PLACES = {"nrm": 10, "body": 14, "lit": 12, "lab": 9}


def surface(name, v, faces, attributes, material, where, smooth):
    k = faces.shape[1]
    v, attributes = tidy(v, 12), {n: tidy(d, PLACES.get(n, 9)) for n, d in attributes.items()}
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", v.astype(np.float32).ravel())
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, faces.size, k, dtype=np.int32))
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    me.update(calc_edges=True)
    for n, d in attributes.items():
        vec = d.ndim == 2
        me.attributes.new(n, "FLOAT_VECTOR" if vec else "FLOAT", "POINT").data.foreach_set("vector" if vec else "value", d.astype(np.float32).ravel())
    me.materials.append(material)
    ob = bpy.data.objects.new(name, me)
    where.objects.link(ob)
    return ob


def closed(name, z, where):
    used, t = weld(z["v"], z["t"])
    at = {n: z[n][used] for n in ("air", "cut")}
    at["lab"] = np.c_[z["lab"][used], np.zeros(len(used))]
    return surface(name, z["v"][used], t, at, WATER, where, True)


WATER, GREY, GLASS = water(), principled("aft_grey", (0.30, 0.32, 0.35), 0.55), principled("aft_glass", (0.02, 0.025, 0.03), 0.15)
sea = closed("SEA", z, collection("SEA"))
if CUT:
    zc = np.load(CUT)
    assert np.allclose(zc["org"], org)
    c = collection("SEA_CUT_OPEN (hide SEA, show this)")
    ob = closed("SEA_CUT", zc, c)
    x = np.linspace(
        zc["v"][:, 0][zc["cut"] > 0.5].min() + 0.6, zc["v"][:, 0][zc["cut"] > 0.5].max(), 90
    )  # the cut face goes on downwards into the dark
    d = np.linspace(-11.6, -31.0, 20)
    v = np.stack([np.repeat(x, 20), np.full(1800, float(zc["yc"]) - 0.01), np.tile(d, 90)], 1)
    i = np.arange(1800).reshape(90, 20)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    surface("SEA_CUT_DEEP", v, q, {"air": np.zeros(1800), "cut": np.ones(1800), "lab": np.zeros((1800, 3))}, WATER, c, False)
    lc = one.view_layers[0].layer_collection.children[c.name]
    lc.exclude = True

# everything behind the bridge is out of sight in the film: a few plain blocks, only for the look from outside
before = set(bpy.data.objects)
bpy.context.window.scene = one if bpy.context.window else one
ship_full.add(ship, GREY, GLASS, bpy.data.materials["HULL_PAINT"])
aft = collection("SHIP_AFT (plain blocks, never seen in the film)")
for o in set(bpy.data.objects) - before:
    for c in list(o.users_collection):
        c.objects.unlink(o)
    aft.objects.link(o)


# ---------------------------------------------------------------- light and sky, scene 1
def sky(name, stops):
    w = bpy.data.worlds.new(name)
    w.use_nodes = True
    t = w.node_tree
    t.nodes.clear()
    tc, xyz, ramp, bg, out = (t.nodes.new("ShaderNode" + n) for n in ("TexCoord", "SeparateXYZ", "ValToRGB", "Background", "OutputWorld"))
    t.links.new(tc.outputs["Generated"], xyz.inputs[0])
    t.links.new(xyz.outputs["Z"], ramp.inputs[0])
    t.links.new(ramp.outputs[0], bg.inputs[0])
    t.links.new(bg.outputs[0], out.inputs[0])
    e = ramp.color_ramp.elements
    e[0].position, e[0].color = stops[0]
    e[1].position, e[1].color = stops[-1]
    for x, c in stops[1:-1]:
        e.new(x).color = c
    return w


one.world = sky("overcast", [(0.0, (*HAZE, 1)), (0.03, (*HAZE, 1)), (0.25, (0.62, 0.66, 0.71, 1)), (1.0, (0.98, 1.01, 1.06, 1))])
light = bpy.data.objects.new("soft_sun", bpy.data.lights.new("soft_sun", "SUN"))
light.data.energy, light.data.angle, light.data.color = 0.8, 0.6, (1.0, 0.96, 0.90)
light.rotation_euler = Vector((0.55, -0.62, 0.56)).to_track_quat("Z", "Y").to_euler()
view = collection("CAMERA_AND_LIGHT")
view.objects.link(light)


def camera(name, where):
    c = bpy.data.objects.new(name, bpy.data.cameras.new(name))
    c.data.sensor_width, c.data.sensor_fit, c.data.clip_start, c.data.clip_end = 36, "HORIZONTAL", 0.05, 5000
    where.objects.link(c)
    return c


# ---------------------------------------------------------------- camera: out of the bridge, round the wave to its back
def pose(R, p):
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = R[0], -R[1], -R[2], p - org
    return Matrix(m.tolist())


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * t * (t * (6 * t - 15) + 10)


LENS = 506.6 / 626 * 36  # focal length of the phone, measured from the clip
fly = camera("CAM_FLY", view)
fly.rotation_mode = "QUATERNION"
start = pose(np.array(A, float), np.array(eye, float))
p0, q0, mid = start.to_translation(), start.to_quaternion(), Vector((12.0, 0.0, 0.0))
r0, w0 = (p0 - mid).xy.length, np.arctan2(p0.y - mid.y, p0.x - mid.x)
HOLD, N, last = 12, 210, q0
for i in range(0, N + 1, 2):
    u, turn = ease(i / N), ease(i / N * 2.1)
    w = w0 + (np.radians(20) - w0) * u
    r = np.interp(u, (0, 0.25, 0.55, 1), (r0, r0 + 9, 56, 50))
    h = p0.z + (13.0 - p0.z) * u - 3.0 * np.sin(np.pi * u) ** 2
    p = mid + Vector((r * np.cos(w), r * np.sin(w), h))
    aim = (Vector((8.0, 0.0, 3.0)) - p).to_track_quat("-Z", "Y")
    q = q0.slerp(aim if q0.dot(aim) > 0 else -aim, turn)
    last = q if last.dot(q) > 0 else -q
    fly.location, fly.rotation_quaternion, fly.data.lens = p, last, LENS + (30.0 - LENS) * turn
    for path in ("location", "rotation_quaternion"):
        fly.keyframe_insert(path, frame=1 + HOLD + i)
    fly.data.keyframe_insert("lens", frame=1 + HOLD + i)
one.camera, one.frame_start, one.frame_end = fly, 1, 1 + HOLD + N + HOLD
one.render.fps = 30


def quality(sc, look_, samples, transform):
    sc.render.engine = "CYCLES"
    sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.use_adaptive_sampling, sc.cycles.adaptive_threshold = samples, True, True, 0.02
    sc.cycles.max_bounces, sc.cycles.caustics_reflective, sc.cycles.caustics_refractive, sc.cycles.sample_clamp_indirect = 4, False, False, 4
    sc.render.resolution_x, sc.render.resolution_y, sc.render.filepath = 1920, 1104, "//"
    sc.view_settings.view_transform = transform
    try:
        sc.view_settings.look = look_
    except TypeError:
        pass


quality(one, "AgX - Medium High Contrast", 64, "AgX")

# ---------------------------------------------------------------- scene 2: what the film renders
two = bpy.data.scenes.new("2_PHONE")
two["wet"] = 0.30
quality(two, "AgX - Medium High Contrast", 64, "AgX")
two.world = sky(
    "overcast_film", [(0.0, (0.40, 0.43, 0.47, 1)), (0.12, (0.54, 0.57, 0.61, 1)), (0.5, (0.86, 0.89, 0.94, 1)), (1.0, (1.02, 1.05, 1.10, 1))]
)
for c in one.collection.children:
    if any(of_ship(o) for o in c.all_objects) and c != aft:
        two.collection.children.link(c)
if ship.name not in two.collection.all_objects:
    two.collection.objects.link(ship)
film = collection("SEA_AS_FILMED (made for the eye of the phone)", two)
at_eye = bpy.data.objects.new("EYE_OF_THE_PHONE", None)
at_eye.location, at_eye.empty_display_size = Vector(np.array(eye) - org), 0.4
film.objects.link(at_eye)


def film_water(name, edge=False, deck=False):
    """shading is computed in src/wmesh.py and lies on the vertices (body = light out of the water, lit = light in the white water)"""
    m, N, L = nodes(name)

    def attribute(n):
        q = N("ShaderNodeAttribute")
        q.attribute_name = n
        return q

    normal, foam, tint = attribute("nrm").outputs["Vector"], attribute("foam").outputs["Fac"], attribute("tint").outputs["Fac"]
    d = N("ShaderNodeBsdfDiffuse")
    L(normal, d.inputs["Normal"])
    mix = N("ShaderNodeMixShader")
    L(foam, mix.inputs[0])
    if deck:
        ramp = N("ShaderNodeValToRGB")
        e = ramp.color_ramp.elements
        e[0].position, e[0].color, e[1].position, e[1].color = 0.25, (0.40, 0.44, 0.46, 1), 1.0, (0.70, 0.73, 0.75, 1)
        L(tint, ramp.inputs[0])
        L(ramp.outputs[0], d.inputs["Color"])
        L(N("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
        L(d.outputs[0], mix.inputs[2])
        L(mix.outputs[0], N("ShaderNodeOutputMaterial").inputs[0])
        return m
    p = N("ShaderNodeBsdfPrincipled")
    p.inputs["Base Color"].default_value, p.inputs["IOR"].default_value, p.inputs["Emission Strength"].default_value = (0, 0, 0, 1), 1.333, 1
    L(attribute("body").outputs["Color"], p.inputs["Emission Color"])
    L(attribute("rough").outputs["Fac"], p.inputs["Roughness"])
    L(normal, p.inputs["Normal"])
    col = N("ShaderNodeMix")
    col.data_type = "RGBA"
    c = [i for i in col.inputs if i.type == "RGBA"]
    c[0].default_value, c[1].default_value = (0.84, 0.865, 0.875, 1), (0.42, 0.77, 0.79, 1)
    L(tint, col.inputs[0])
    colour = next(o for o in col.outputs if o.type == "RGBA")
    L(colour, d.inputs["Color"])
    white = d
    if edge:
        tr, white = N("ShaderNodeBsdfTranslucent"), N("ShaderNodeAddShader")
        L(colour, tr.inputs["Color"])
        L(normal, tr.inputs["Normal"])
        L(d.outputs[0], white.inputs[0])
        L(tr.outputs[0], white.inputs[1])
    em, inner = N("ShaderNodeEmission"), N("ShaderNodeMixShader")
    L(attribute("lit").outputs["Color"], em.inputs["Color"])
    L(attribute("glow").outputs["Fac"], inner.inputs[0])
    L(white.outputs[0], inner.inputs[1])
    L(em.outputs[0], inner.inputs[2])
    L(p.outputs[0], mix.inputs[1])
    L(inner.outputs[0], mix.inputs[2])
    L(mix.outputs[0], N("ShaderNodeOutputMaterial").inputs[0])
    return m


KEYS = (("nrm", "n"), ("body", "body"), ("foam", "foam"), ("rough", "rough"), ("tint", "tint"), ("glow", "glow"), ("lit", "lit"))
MATS = {"sea": film_water("film_water"), "edge": film_water("film_water_edge", edge=True), "deck": film_water("film_deck_foam", deck=True)}


def filmed(name, d, key, material):
    used, q = np.unique(d[key], return_inverse=True)
    ob = surface(name, d["P"][used], q.reshape(d[key].shape), {n: d[s][used] for n, s in KEYS if s in d.files}, material, film, False)
    ob.parent = at_eye
    return ob


for n in ("sea", "flip", "deck"):
    fn = f"{GEO}/{n}_{F:04d}.npz"
    if not os.path.exists(fn):
        continue
    d = np.load(fn)
    ob = filmed({"sea": "SEA_FAR", "flip": "SEA_SIMULATED", "deck": "FOAM_ON_DECK"}[n], d, "quads", MATS["deck" if n == "deck" else "sea"])
    ob.visible_shadow = n != "deck"
    if "skirt" in d.files and len(d["skirt"]):
        ob = filmed(n + "_edge", d, "skirt", MATS["edge"])
        ob.visible_diffuse = ob.visible_glossy = ob.visible_shadow = ob.visible_transmission = False
fn = f"{GEO}/drops_{F:04d}.npz"
if os.path.exists(fn):
    d = np.load(fn)
    pc = bpy.data.pointclouds.new("DROPS")
    pc.resize(len(d["P"]))
    pc.attributes["position"].data.foreach_set("vector", d["P"].astype(np.float32).ravel())
    r = pc.attributes.get("radius") or pc.attributes.new("radius", "FLOAT", "POINT")
    r.data.foreach_set("value", d["r"].astype(np.float32))
    pc.materials.append(principled("drops", (0.90, 0.93, 0.95), 0.6))
    ob = bpy.data.objects.new("DROPS", pc)
    ob.parent = at_eye
    film.objects.link(ob)
phone = camera("CAM_PHONE", film)
phone.data.lens = LENS
phone.matrix_world = pose(np.array(A, float), np.array(eye, float))
two.camera, two.frame_start, two.frame_end = phone, 1, 1

# ---------------------------------------------------------------- how the file looks when it is opened
note = bpy.data.texts.new("READ_ME")
note.write(open(ROOT + "/breakdown/frozen_note.txt", encoding="utf-8").read())
for s in bpy.data.screens:
    for ar in s.areas:
        for sp in ar.spaces:
            if sp.type == "FILE_BROWSER" and sp.params:  # forget the folders of this computer
                sp.params.directory = b"/" * 1000
                sp.params.directory = b"//"
        if ar.type == "VIEW_3D":
            sp = ar.spaces[0]
            sp.shading.type, sp.clip_start, sp.clip_end = "MATERIAL" if s.name == "Layout" else "SOLID", 0.05, 5000
            sp.shading.use_scene_lights = sp.shading.use_scene_world = True
            sp.overlay.show_floor = sp.overlay.show_axis_x = sp.overlay.show_axis_y = sp.overlay.show_extras = False
            sp.region_3d.view_perspective = "CAMERA"
bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
one.frame_set(1)
for sc in bpy.data.scenes:
    print(
        "SCENE",
        sc.name,
        len(sc.collection.all_objects),
        "objects,",
        sum(len(o.data.polygons) for o in sc.collection.all_objects if o.type == "MESH"),
        "faces",
    )
os.makedirs(os.path.dirname(OUT), exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=OUT, compress=True, relative_remap=True)
print("SAVED", OUT, round(os.path.getsize(OUT) / 1e6, 1), "MB")
