"""Outline of my water against the sky (green, as rendered; red: with the turn v) and my ship over the clip: seaedge.py out.jpg f:rx,ry,rz ..."""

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
    I, Z = C["ViewLayer.Object Index.X"], C["ViewLayer.Depth.Z"]
    sz = lambda a: cv2.resize(a.astype(np.float32), (1252, 736), interpolation=cv2.INTER_AREA)[:720]
    sea, ship = sz(np.abs(I - 1) < 0.5), sz(np.abs(I - 2) < 0.5)
    sky = sz(C["ViewLayer.Combined.A"] < 0.3)
    lz = np.log(np.clip(Z, 5, 900))
    st = np.zeros_like(lz)
    st[2:] = np.clip(lz[:-2] - lz[2:], 0, 0.35) * (np.abs(I - 1) < 0.5)[2:]
    E = [cv2.Canny((np.clip(x, 0, 1) * 255).astype(np.uint8), 60, 160) for x in (sky, ship)] + [
        (np.clip(cv2.resize(st.astype(np.float32), (1252, 736), interpolation=cv2.INTER_AREA)[:720] / 0.12, 0, 1) * 255).astype(np.uint8)
    ]
    o = cv2.resize(O(f)[:360, :626], (1252, 720), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    K2 = K.copy()
    K2[:2] *= 2
    H = K2 @ rot(v) @ np.linalg.inv(K2)
    a, b = o * 0.85, o * 0.85
    for e, c in zip(E, ((0, 255, 255), (60, 255, 60), (255, 160, 60))):
        for im, m in ((a, e), (b, cv2.warpPerspective(e, H, (1252, 720), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP))):
            k = (m.astype(np.float32) / 255)[..., None]
            im[:] = im * (1 - k) + np.array(c, np.float32) * k
    [cv2.putText(im, f"{f} {t}", (8, 26), 0, 0.8, (0, 0, 255), 2) for im, t in ((a, "as it is"), (b, q.split(":")[1]))]
    L.append(np.hstack([a, b]))
cv2.imwrite(sys.argv[1], cv2.resize(np.vstack(L), None, fx=0.62, fy=0.62, interpolation=cv2.INTER_AREA).clip(0, 255).astype(np.uint8), [1, 90])
