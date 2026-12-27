"""Edges of my ship (green: as rendered, red: turned by v) over the clip: overlay.py out.jpg f:rx,ry,rz f:rx,ry,rz ..."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2, OpenEXR

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import yuv
from poseerr2 import K, Ki, rot

O = yuv.Reader("ref/orig.mp4")
L = []
for q in sys.argv[2:]:
    f, v = q.split(":")
    f = int(f)
    v = np.radians([float(x) for x in v.split(",")])
    n = "e1" if 726 <= f < 1048 else "e" if f >= 1048 else "d2"
    C = {
        k: c.pixels
        for p in OpenEXR.File(f"{HEAVY}r1920/{n}/{f:04d}.exr", separate_channels=True).parts
        for k, c in p.channels.items()
        if "Combined" in k or "Depth" in k or "Index" in k
    }
    Z, I = C["ViewLayer.Depth.Z"], C["ViewLayer.Object Index.X"]
    s = 1252
    h = 736
    Y = (
        np.clip(0.299 * C["ViewLayer.Combined.R"] + 0.587 * C["ViewLayer.Combined.G"] + 0.114 * C["ViewLayer.Combined.B"], 0, 1) ** (1 / 2.2) * 255
    ).astype(np.uint8)
    ship = (np.abs(I - 2) < 0.5).astype(np.uint8)
    Y = Y * ship
    e = cv2.Canny(cv2.resize(Y, (s, h), interpolation=cv2.INTER_AREA), 60, 140)[:720]
    o = cv2.resize(O(f)[:360, :626], (s, 720), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    K2 = K.copy()
    K2[:2] *= 2
    H = K2 @ rot(v) @ np.linalg.inv(K2)
    e2 = cv2.warpPerspective(e, H, (s, 720), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    a = o * 0.75
    b = a.copy()
    for m, im, c in ((e, a, (60, 255, 60)), (e2, b, (60, 60, 255))):
        k = (m.astype(np.float32) / 255)[..., None]
        im[:] = im * (1 - k) + np.array(c, np.float32) * k
    [cv2.putText(im, f"{f} {t}", (8, 26), 0, 0.8, (0, 255, 255), 2) for im, t in ((a, "as it is"), (b, q.split(":")[1]))]
    L.append(np.hstack([a, b]))
cv2.imwrite(sys.argv[1], cv2.resize(np.vstack(L), None, fx=0.62, fy=0.62, interpolation=cv2.INTER_AREA), [1, 90])
