"""Height of my water surface over the picture (from the depth of the render): is the wave there that the clip shows? heightview.py f,f out.jpg"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2, OpenEXR

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import seacam, yuv, final

O = yuv.Reader("ref/orig.mp4")
rows = []
for f in [int(q) for q in sys.argv[1].split(",")]:
    n = final.runs(f)[-1][0]
    C = {k: v.pixels for q in OpenEXR.File(f"{HEAVY}r1920/{n}/{f:04d}.exr", separate_channels=True).parts for k, v in q.channels.items()}
    Z = C["ViewLayer.Depth.Z"][::3, ::3].astype(np.float32)
    I = C["ViewLayer.Object Index.X"][::3, ::3]
    H, W = Z.shape
    k = W / 626
    eye, A, S, M = seacam.cam(f)
    v, u = np.mgrid[0:H, 0:W]
    d = np.stack([(u + 0.5 - 312.5 * k - 0.5 * k) / (506.6 * k), (v + 0.5 - 179.5 * k - 0.5 * k) / (506.6 * k), np.ones_like(Z)], -1) @ A
    P = eye + d * Z[..., None]
    z = P[..., 2]
    sea = (np.abs(I - 1) < 0.5) & (Z < 3000)
    q = np.clip((z + 8) / 16, 0, 1)
    im = cv2.applyColorMap((q * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    im[~sea] = 60
    rng = np.linalg.norm(d * Z[..., None], axis=-1)
    for r in (50, 100, 150, 200, 300, 500):
        e = (cv2.Canny(((rng < r) & sea).astype(np.uint8) * 255, 50, 150) > 0) & sea
        im[e] = (255, 255, 255)
    hz = np.abs(d[..., 2] / np.linalg.norm(d, axis=-1)) < 0.0012
    im[hz] = (0, 0, 255)
    o = cv2.resize(O(f)[:360, :626], (W, H))
    o[hz] = (0, 0, 255)
    print(
        f,
        "eye height",
        eye[2].round(2),
        "sea z range near",
        [np.percentile(z[sea & (rng > a) & (rng < b)], (2, 50, 98)).round(2).tolist() for a, b in ((20, 60), (60, 120), (120, 200), (200, 400))],
    )
    rows.append(np.hstack([o, im]))
cv2.imwrite(sys.argv[2], np.vstack(rows), [1, 92])
