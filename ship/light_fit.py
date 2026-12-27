"""Finds the light of the original: renders the ship once per sky part (zenith, four horizon quarters, sea) and fits their brightness to measured patches of the picture.
blender -b ship.blend -P light_fit.py -- render      (6 small pictures -> out/lf_*.exr)
python light_fit.py                                   (fit; prints sky colours and what is left over per patch, i.e. which paints are too light or too dark)
"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, os

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import numpy as np

PARTS = ("zen", "fwd", "port", "aft", "stbd", "sea")
BOX = (225, 170, 715, 435)
OUT = PROJ + "ship/out/"
if "render" in sys.argv:
    import bpy, time

    sys.path.insert(0, (PROJ + "ship"))
    sc = bpy.context.scene
    t0 = time.time()
    r, cy = sc.render, sc.cycles
    pr = bpy.context.preferences.addons["cycles"].preferences
    pr.compute_device_type = "OPTIX"
    pr.get_devices()
    [setattr(d, "use", d.type == "OPTIX") for d in pr.devices]
    r.engine = "CYCLES"
    cy.device = "GPU"
    cy.samples = 48
    cy.use_denoising = True
    cy.denoiser = "OPTIX"
    cy.max_bounces = 4
    cy.diffuse_bounces = 2
    cy.glossy_bounces = 3
    r.use_persistent_data = True
    u0, v0, u1, v1 = BOX
    W = 735
    s = W / (u1 - u0)
    r.resolution_x, r.resolution_y = W, int(round((v1 - v0) * s))
    r.resolution_percentage = 100
    cam = sc.camera
    cam.data.lens = 506.612 / (u1 - u0) * 36
    cam.data.shift_x = ((u0 + u1) / 2 - 0.5 - 312.5) / (u1 - u0)
    cam.data.shift_y = -((v0 + v1) / 2 - 0.5 - 179.5) / (u1 - u0)
    i = r.image_settings
    i.media_type = "IMAGE"
    i.file_format = "OPEN_EXR"
    i.color_depth = "16"
    i.color_mode = "RGB"
    from mats import NT

    w = bpy.data.worlds.new("LF")
    w.use_nodes = True
    sc.world = w
    w.node_tree.nodes.clear()
    b = NT(w.node_tree)
    x, y, z = b.sep(b.node("ShaderNodeTexCoord").outputs["Generated"])
    h2 = b.m("MAXIMUM", b.add(b.mul(x, x), b.mul(y, y)), 1e-5)
    up = b.step(z, 0.35, 0.85)
    low = b.mul(b.sub(1.0, up), b.m("GREATER_THAN", z, 0.0))
    q = lambda c, sg: b.mul(low, b.m("DIVIDE", b.m("POWER", b.m("MAXIMUM", b.mul(c, sg), 0.0), 2.0), h2))
    F = dict(zen=up, fwd=q(x, 1.0), port=q(y, 1.0), aft=q(x, -1.0), stbd=q(y, -1.0), sea=b.m("LESS_THAN", z, 0.0))
    bg = b.node("ShaderNodeBackground")
    o = b.node("ShaderNodeOutputWorld")
    b.l.new(bg.outputs[0], o.inputs[0])
    for k in PARTS:
        b.l.new(b.rgb(F[k]), bg.inputs[0])
        r.filepath = OUT + f"lf_{k}.exr"
        bpy.ops.render.render(write_still=True)
    print("LF render", round(time.time() - t0, 1), "s")
    sys.exit()
sys.dont_write_bytecode = True
sys.path.insert(0, (PROJ + "ship"))
import cv2, compare as C
from scipy.optimize import nnls

P = {  # patch: u, v, half size px, use in the fit
    "deck mid": (330, 300, 5, 1),
    "deck fwd": (372, 252, 4, 1),
    "deck port aft": (290, 380, 6, 1),
    "gun deck": (440, 385, 6, 1),
    "gun deck fwd": (500, 335, 4, 0),
    "hatch lid": (548, 366, 5, 1),
    "hatch aft face": (560, 397, 5, 1),
    "hatch port face": (508, 385, 3, 1),
    "end plate port": (296, 283, 1.5, 1),
    "stbd plating up": (462, 228, 2.5, 1),
    "stbd plating low": (470, 262, 2, 0),
    "stbd plating aft": (505, 262, 3, 1),
    "tip plating": (366, 189.5, 2, 1),
    "port plating": (303, 232, 2, 1),
    "bollard cap": (332.5, 321, 1.5, 0),
    "bollard post": (313, 338, 1.5, 1),
    "winch cover": (424, 263, 1.5, 0),
    "post front 1": (349.5, 234, 1.2, 0),
    "post front 2": (361.5, 238, 1.2, 0),
    "post centre": (383, 225, 1.2, 0),
    "post stbd": (413, 240.5, 1.2, 0),
    "cap front": (349, 228.7, 1.0, 0),
    "cap centre": (380.5, 220.6, 1.0, 0),
    "rail stbd": (450, 212.7, 0.6, 0),
    "rail port": (308, 210, 0.6, 0),
    "guard": (433, 288, 2, 0),
    "gauge": (431, 284, 0.6, 0),
    "control box": (440, 281, 1.5, 0),
    "foot top stbd": (450, 294.5, 1.0, 0),
    "motor": (449, 268.5, 1.5, 0),
    "hood shade": (650, 294, 3, 0),
    "sausage top": (640, 345, 3, 0),
    "sausage low": (640, 362, 2, 0),
    "pillow 1": (582, 330, 3, 0),
    "small pillow": (588, 361, 2, 0),
    "tip bars": (366, 212.3, 0.5, 0),
    "slab near": (640, 405, 3, 0),
    "port drum": (397, 271, 2, 1),
    "port drum low": (397, 279, 2, 0),
    "gun top": (622, 250, 3, 0),
    "gun side": (608, 275, 3, 1),
    "gun low": (600, 290, 2.5, 0),
    "pillow top": (585, 316, 3, 0),
    "pillow low": (585, 342, 3, 0),
    "roll": (392, 291, 2, 0),
    "drape": (419, 291, 2, 0),
    "drum canvas": (396, 257, 1.5, 0),
    "slab": (650, 385, 4, 0),
    "barrel": (560, 235.5, 0.8, 0),
    "vent top": (265, 357, 2, 0),
    "vent mouth": (262, 372, 3, 0),
    "post P2": (404, 345, 0.8, 0),
    "coaming in": (430, 316.3, 0.7, 0),
}
if __name__ == "__main__":
    s = 3.0
    ref = C.lin(C.ref(*BOX, s).astype(np.float32) / 255) - np.array([1.05, 1.0, 0.96], np.float32) * 0.040
    B = [cv2.GaussianBlur(C.load(OUT + f"lf_{k}.exr"), (0, 0), 0.55 * 1.5) for k in PARTS]
    get = lambda im, k, u, v, h: im[
        max(int((v - h - BOX[1] + 0.5) * k), 0) : int((v + h - BOX[1] + 0.5) * k) + 1,
        max(int((u - h - BOX[0] + 0.5) * k), 0) : int((u + h - BOX[0] + 0.5) * k) + 1,
    ].reshape(-1, 3)
    T = {n: np.median(get(ref, s, *p[:3]), 0) for n, p in P.items()}
    M = {n: np.array([get(b, 1.5, *p[:3]).mean(0) for b in B]) for n, p in P.items()}
    use = [n for n in P if P[n][3]]
    W = np.zeros((len(PARTS), 3))
    g = {n: 1.0 for n in P}
    for it in range(12):  # robust: patches that do not fit the common light count less
        for c in range(3):
            w = np.array([g[n] / max(T[n][c], 0.03) for n in use])
            A = np.array([M[n][:, c] for n in use]) * w[:, None]
            reg = np.eye(len(PARTS)) * 0.25
            W[:, c], _ = nnls(np.vstack([A, reg]), np.r_[np.array([T[n][c] for n in use]) * w, 0.25 * np.array([1.0, 0.75, 0.75, 0.75, 0.75, 0.08])])
        g = {n: 1 / (1 + (np.log(max((M[n] * W).sum(0).mean(), 1e-3) / max(T[n].mean(), 1e-3)) / 0.30) ** 2) for n in P}
    print("sky parts (B G R):")
    [print(f"  {k:5s}", W[i].round(3)) for i, k in enumerate(PARTS)]
    print("patch, original (R G B, haze off), render with the fitted light, ratio render / original")
    for n in P:
        r_ = (M[n] * W).sum(0)
        print(f"  {n:17s} {T[n][::-1].round(3)}  {r_[::-1].round(3)}  {r_.mean() / max(T[n].mean(), 1e-3):5.2f}  {'' if P[n][3] else '(not used)'}")
    im = sum(b * W[i] for i, b in enumerate(B))
    im = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    a = cv2.resize(C.ref(*BOX, 3.0), None, fx=1.0, fy=1.0)
    cv2.imwrite(OUT + "lf_fit.jpg", np.vstack([a, C.film(cv2.resize(im, (a.shape[1], a.shape[0])), 1.0, 0.0)]), [1, 92])
    np.savez((PROJ + "ship/ref/light_fit.npz"), W=W[:, ::-1], parts=PARTS)
