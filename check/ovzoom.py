"""Zoomed overlay of ship edges for several turns next to each other: ovzoom.py out.jpg x0,y0,x1,y1 scale f:rx,ry,rz;rx,ry,rz ..."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2, OpenEXR

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import yuv
from poseerr2 import K, rot

O = yuv.Reader("ref/orig.mp4")
rows = []
x0, y0, x1, y1 = map(int, sys.argv[2].split(","))
s = float(sys.argv[3])
for q in sys.argv[4:]:
    f, vs = q.split(":")
    f = int(f)
    n = "e1" if 726 <= f < 1048 else "e" if f >= 1048 else "d2" if f > 450 else "a"
    C = {
        k: c.pixels
        for p in OpenEXR.File(f"{HEAVY}r1920/{n}/{f:04d}.exr", separate_channels=True).parts
        for k, c in p.channels.items()
        if "Combined" in k or "Depth" in k or "Index" in k
    }
    Z, I = C["ViewLayer.Depth.Z"], C["ViewLayer.Object Index.X"]
    Y = (
        np.clip(0.299 * C["ViewLayer.Combined.R"] + 0.587 * C["ViewLayer.Combined.G"] + 0.114 * C["ViewLayer.Combined.B"], 0, 1) ** (1 / 2.2) * 255
    ).astype(np.uint8) * (np.abs(I - 2) < 0.5)
    e = cv2.Canny(Y, 70, 160)
    M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s], [0, 0, 1.0]])
    wh = (int((x1 - x0) * s), int((y1 - y0) * s))
    o = cv2.warpPerspective(O(f)[:360, :626], M, wh, flags=cv2.INTER_CUBIC).astype(np.float32)
    L = [o.copy()]
    k = 1920 / 626
    K3 = K.copy()
    K3[:2] *= k
    for v in vs.split(";"):
        v = np.radians([float(x) for x in v.split(",")])
        H = K3 @ rot(v) @ np.linalg.inv(K3)
        T = np.array([[k / s, 0, x0 * k], [0, k / s, y0 * k], [0, 0, 1.0]])
        m = cv2.warpPerspective(e, H @ T, wh, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP).astype(np.float32)[..., None] / 255
        im = o * (1 - m * 0.9) + np.array([60, 60, 255], np.float32) * m * 0.9
        cv2.putText(im, f"{f} {np.degrees(v).round(2)}", (6, 20), 0, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        L.append(im)
    rows.append(np.hstack(L))
cv2.imwrite(sys.argv[1], np.vstack(rows).clip(0, 255).astype(np.uint8), [1, 90])
