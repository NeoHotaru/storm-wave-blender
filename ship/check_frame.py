"""Shift between a render from a film camera and the film picture itself, feature by feature: python check_frame.py render.exr <film file number>
Positions come from the model (ship axes) through the camera of ref/motion.npz, so a common shift of all of them is an error of the camera, not of the model.
"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import sys, cv2, numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, (PROJ + "ship"))
import compare as C, geom as G
from scipy.spatial.transform import Rotation as Ro

f = int(sys.argv[2])
m = np.load(G.ROOT + "ref/motion.npz")
k = m["cam"][f - 1 + 60]
M = Ro.from_rotvec(k[:3]).as_matrix() @ m["M0"]
E = m["E0"] + k[3:]
H = G.HATCH
P = G.PLATFORM
pts = {
    "bars at the stem": (22.6, 0, 0.3, 9),
    "bulwark end port": (*G.STAY_T[8][:2], 1.1, 9),
    "bulwark end stbd": (*(G.STAY_T[8][:2] * [1, -1]), 1.1, 9),
    "white circle": (14.335, 2.3135, 0, 9),
    "windlass": (14.0, 0, 0.7, 13),
    "bollards aft port": (*G.BOLLARDS[0].mean(0), 0.3, 11),
    "platform corner front": (P[0][0], P[0][1], 2.4, 10),
    "platform corner port": (P[1][0], P[1][1], 2.4, 10),
    "hatch lid": ((H[0] + H[1]) / 2, (H[2] + H[3]) / 2, H[4], 16),
    "arc": (6.285 + 2.232 * np.cos(1.45), -0.083 + 2.232 * np.sin(1.45), 2.32, 10),
}
s = 4.0
a = cv2.resize(cv2.imread(f"{PROJ}ref/f/{f:04d}.png"), None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC).astype(np.float32).mean(2)
b = cv2.resize(C.film(C.crop(C.load(sys.argv[1]), (0, 0, 626, 360), (0, 0, 626, 360), s), s), (a.shape[1], a.shape[0])).astype(np.float32).mean(2)
hp = lambda q: q - cv2.GaussianBlur(q, (0, 0), 5 * s)
a, b = hp(a), hp(b)
R = 12
for n, (x, y, z, h) in pts.items():
    c = M @ (np.array([x, y, z]) - E)
    u, v = c[0] / c[2] * 506.612 + 312.5, c[1] / c[2] * 506.612 + 179.5
    r = [int((u - h + 0.5) * s), int((v - h + 0.5) * s), int((u + h + 0.5) * s), int((v + h + 0.5) * s)]
    r = [max(r[0], 0), max(r[1], 0), min(r[2], a.shape[1]), min(r[3], a.shape[0])]
    if r[2] - r[0] < h * s or r[3] - r[1] < h * s:
        print(f"  {n:22s} outside the picture")
        continue
    T = b[r[1] : r[3], r[0] : r[2]]
    x0, y0 = max(r[0] - int(R * s), 0), max(r[1] - int(R * s), 0)
    S = a[y0 : r[3] + int(R * s), x0 : r[2] + int(R * s)]
    q = cv2.matchTemplate(S, T, cv2.TM_CCOEFF_NORMED)
    _, t, _, p = cv2.minMaxLoc(q)
    print(
        f"  {n:22s} at ({u:5.0f},{v:4.0f})  film lies dx {(p[0] + x0 - r[0]) / s:+.2f} dy {(p[1] + y0 - r[1]) / s:+.2f} px from the render, similarity {t:.2f}"
        + ("  (weak)" if t < 0.45 else "")
    )
