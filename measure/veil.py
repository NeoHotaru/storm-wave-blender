"""Light and veil of the original against our picture, measured on the ship: orig = a * ours + b (linear light, per channel). veil.py exrdir simdir frames"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2, torch

sys.path.insert(0, (PROJ + "src"))
import comp

ex, sim = sys.argv[1:3]
for f in map(int, sys.argv[3].split(",")):
    im = comp.scene(ex, sim, f).cpu().numpy()
    C, Z, I = comp.load(f"{ex}/{f:04d}.exr")
    I = I.cpu().numpy()
    Z = Z.cpu().numpy()
    m = (np.abs(I - 2) < 0.3).astype(np.uint8)
    q = comp.lin(cv2.imread(f"{PROJ}ref/f/{f+1:04d}.png")[..., ::-1] / 255.0)
    sm = lambda a: cv2.resize(cv2.GaussianBlur(a.astype(np.float32), (0, 0), 6), (626, 360), interpolation=cv2.INTER_AREA)
    ours = sm(im)
    m = cv2.resize(cv2.erode(m, np.ones((15, 15), np.uint8)), (626, 360), interpolation=cv2.INTER_NEAREST) > 0
    q = cv2.GaussianBlur(q.astype(np.float32), (0, 0), 3)
    m &= np.mgrid[:360, :626][0] > 200
    sky = ~(I > 0.5)
    sky = cv2.erode(cv2.resize(sky.astype(np.uint8), (626, 360)), np.ones((9, 9), np.uint8)) > 0
    o = []
    for c in range(3):
        x, y = ours[..., c][m], q[..., c][m]
        A = np.stack([x, 0 * x + 1], 1)
        w = np.ones(len(x))
        [w.__imul__(1) for _ in range(1)]
        s = np.linalg.lstsq(A, y, rcond=None)[0]
        o.append((s[0], s[1], y.mean() / x.mean()))
    sk = q[sky].mean(0) / ours[sky].mean(0) if sky.sum() > 500 else np.zeros(3)
    print(
        f,
        "ship a",
        np.round([v[0] for v in o], 2),
        "b",
        np.round([v[1] for v in o], 3),
        "ratio",
        np.round([v[2] for v in o], 2),
        "| sky ratio",
        np.round(sk, 2),
    )
