"""Rebuilds heavy/ship/ship.blend from nothing.  blender -b --factory-startup -P build.py -- [out=path.blend] [only=NAME,NAME]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import bpy, sys, time, math, importlib, numpy as np

sys.path.insert(0, (PROJ + "ship"))
sys.path.insert(0, (PROJ + "src"))
T0 = time.time()
opt = dict(a.split("=", 1) for a in (sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []))
OUT = opt.get("out", (HEAVY + "ship/ship.blend"))
only = set(opt["only"].split(",")) if "only" in opt else None
import geom as G, lib, mats
from lib import *
from mathutils import Matrix, Vector

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
for c in list(bpy.data.collections):
    bpy.data.collections.remove(c)
sc = bpy.context.scene
K = mats.make()
SHIP = bpy.data.collections.new("SHIP")
sc.collection.children.link(SHIP)
SUB = {}


def coll(n):
    if n not in SUB:
        SUB[n] = bpy.data.collections.new(n)
        SHIP.children.link(SUB[n])
    return SUB[n]


def empty(n, loc=(0, 0, 0), parent=None):
    e = bpy.data.objects.new(n, None)
    e.location = loc
    e.empty_display_size = 0.3
    SHIP.objects.link(e)
    e.parent = parent
    return e


ROOT = empty("SHIP_ROOT")
ROOT["after_wave"] = 0
ROOT["gun_pose"] = 0.0
GDK = empty("GUNDECK_SCALE", G.EYE, ROOT)  # scale 1 = gun deck at 2.40 m; scale 1.4427 = 0.70 m, same picture from the key-0 eye
bpy.context.view_layer.update()
TRI = {}


def put(name, g, ms, c, bevel=0.0, deck=False, matrix=None, edge=False, keep=False, **k):
    """Geo -> finished object in collection c. ms = material keys; deck: belongs to the gun deck group"""
    if only and name not in only:
        return None
    me = g.mesh(name) if isinstance(g, Geo) else g
    [me.materials.append(K[q]) for q in ms]
    ob = bpy.data.objects.new(name, me)
    coll(c).objects.link(ob)
    if edge and bevel > 0:
        m = ob.modifiers.new("b", "BEVEL")
        m.width = bevel
        m.segments = k.get("seg", 2)
        m.limit_method = "ANGLE"
        m.angle_limit = math.radians(k.get("angle", 50))
        m.material = 1
        m.use_clamp_overlap = True
        lib.finish(ob, 0, sharp=k.get("sharp", 50))
    elif not keep:
        lib.finish(ob, bevel, k.get("seg", 2), k.get("angle", 35), sharp=k.get("sharp", 40), weighted=k.get("weighted", True))
    ob.parent = GDK if deck else ROOT
    if deck:
        ob.matrix_parent_inverse = Matrix.Translation(-Vector(G.EYE))
    if matrix is not None:
        ob.matrix_basis = matrix
    ob.pass_index = 2
    me = ob.data
    TRI[name] = sum(len(p.vertices) - 2 for p in me.polygons) if len(me.polygons) < 4000 else int(len(me.loops) - 2 * len(me.polygons))
    return ob


STD = ["PAINT", "EDGE", "DARK", "STEEL"]
PL = ["PLATE", "EDGE", "DARK", "STEEL"]


def section(mod):
    try:
        m = importlib.import_module(mod)
    except ModuleNotFoundError as e:
        print("skip", mod, e)
        return None
    return m


H = section("parts_hull")
t = time.time()
put("HULL", H.hull(), ["HULL"], "HULL_BOW", weighted=False)
put("BULWARK_PLATING", H.bulwark(), PL, "HULL_BOW", weighted=False, sharp=50)
put("BULWARK_STRINGERS", H.stringers(), STD + ["TOE", "TOEL", "TOEU"], "HULL_BOW", 0.003, edge=True)
put("BULWARK_STAYS", H.stays(), STD + ["DECK"], "HULL_BOW", 0.003, edge=True)
put("BULWARK_RAIL", H.rail(), STD + ["RAILP", "TOE"], "HULL_BOW", 0.004, edge=True, sharp=60)
put("FAIRLEAD_CENTRE", H.fairlead_centre(), STD + ["RAILP", "TOE", "GUARD", "COVER"], "HULL_BOW", 0.004, edge=True, sharp=60)
put("FAIRLEAD_PORT", H.fairlead_shoulder(1), STD + ["RAILP", "SHADE", "DECK", "TOE"], "HULL_BOW", 0.004, edge=True, sharp=55)
put("FAIRLEAD_STBD", H.fairlead_shoulder(-1), STD + ["RAILP", "SHADE", "DECK", "TOE"], "HULL_BOW", 0.004, edge=True, sharp=55)
put("DECK", H.deck(), ["DECK"], "FOREDECK", weighted=False)
put("DECK_EDGE", H.deck_edge_bar(), ["DECK"] + STD[1:], "HULL_BOW", weighted=False)
put("DECK_RAILING", H.deck_railing(), STD + ["POST", "COVER"], "FOREDECK", weighted=False, sharp=50)
print("hull parts", round(time.time() - t, 1), "s")
for mod in ("parts_deck", "parts_windlass", "parts_gundeck", "parts_gun"):
    m = section(mod)
    t = time.time()
    if m:
        m.build(put, K, dict(ROOT=ROOT, GDK=GDK, coll=coll, SHIP=SHIP))
        print(mod, round(time.time() - t, 1), "s")
TEST = bpy.data.collections.new("TEST")
sc.collection.children.link(TEST)
cam = bpy.data.objects.new("KEY0_CAMERA", bpy.data.cameras.new("KEY0_CAMERA"))
TEST.objects.link(cam)
sc.camera = cam
cam.data.sensor_width = 36
cam.data.sensor_fit = "HORIZONTAL"
cam.data.lens = 29.134
cam.data.clip_start = 0.05
cam.data.clip_end = 4000


def key0():  # same numbers as shipcam.blender_matrix(None), without scipy
    m = np.load(G.ROOT + "ref/motion.npz")
    M, E = m["M0"], m["E0"]
    a = np.eye(4)
    a[:3, 0], a[:3, 1], a[:3, 2], a[:3, 3] = M[0], -M[1], -M[2], E
    return Matrix(a.tolist())


cam.matrix_world = key0()
from mats import NT

w = bpy.data.worlds.new("TEST_OVERCAST")
w.use_nodes = True
sc.world = w
w.node_tree.nodes.clear()
b = NT(w.node_tree)
x, y, z = b.sep(b.node("ShaderNodeTexCoord").outputs["Generated"])
h2 = b.m("MAXIMUM", b.add(b.mul(x, x), b.mul(y, y)), 1e-5)
up = b.step(z, 0.35, 0.85)
q = lambda c, sg: b.m("DIVIDE", b.m("POWER", b.m("MAXIMUM", b.mul(c, sg), 0.0), 2.0), h2)
col = b.rgb(0.0)  # sky from light_fit.py (measured in the picture): zenith twice as bright as the horizon, port side darkest, sea nearly black
for f, c in ((q(x, 1.0), (0.55, 0.60, 0.64)), (q(y, 1.0), (0.30, 0.34, 0.42)), (q(x, -1.0), (0.52, 0.57, 0.66)), (q(y, -1.0), (0.52, 0.55, 0.59))):
    col = b.mix(1.0, col, b.mix(f, (0, 0, 0, 1), (*c, 1)), "ADD")
col = b.mix(up, col, (1.02, 1.10, 1.17, 1))
sea = b.mix(b.step(z, -0.30, -0.01), (0.030, 0.048, 0.060, 1), (0.105, 0.150, 0.185, 1))
see = b.mix(b.node("ShaderNodeLightPath").outputs["Is Camera Ray"], (0.012, 0.017, 0.020, 1), sea)
col = b.mix(b.m("GREATER_THAN", z, 0.0), see, col)
bg = b.node("ShaderNodeBackground", {0: col})
o = b.node("ShaderNodeOutputWorld")
b.l.new(bg.outputs[0], o.inputs[0])
sc["wet"] = 0.0
sc.id_properties_ui("wet").update(min=0.0, max=1.0, description="wetness of the whole ship, 0 dry .. 1 soaked")
sc.render.engine = "CYCLES"
sc.view_settings.view_transform = "Standard"
sc.render.resolution_x, sc.render.resolution_y = 1920, 1104
bpy.ops.outliner.orphans_purge(do_recursive=True)
bpy.ops.wm.save_as_mainfile(filepath=OUT, compress=False)
print("objects", len(TRI), "triangles", f"{sum(TRI.values()):,}", "| biggest", sorted(((v, k) for k, v in TRI.items()), reverse=True)[:8])
print("saved", OUT, "total", round(time.time() - T0, 1), "s")
