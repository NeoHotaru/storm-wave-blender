"""How far the ship in my picture lies beside the ship in the original, frames f0..f1: small turn of the phone (yaw, pitch, roll) that brings the near part of the ship (gun deck, box, gun, rail) onto the original. poseerr.py f0 f1 [step] -> printed, qa/poseerr.npz"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["DOWN"] = "3"
os.environ["NOWHITE"] = "1"
import sys, numpy as np, cv2

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import comp, final, yuv, OpenEXR

O = yuv.Reader("ref/orig.mp4")
f0, f1 = int(sys.argv[1]), int(sys.argv[2])
st = int(sys.argv[3]) if len(sys.argv) > 3 else 1
F = 506.6
K = np.array([[F, 0, 312.5], [0, F, 179.5], [0, 0, 1.0]])
out = []
p = np.zeros(3)
rng = np.random.default_rng(1)


def rot(v):
    return cv2.Rodrigues(np.asarray(v, float))[0]


def grad(im, s):
    g = cv2.GaussianBlur(im, (0, 0), s)
    return cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)


for f in range(f0, f1 + 1, st):
    n = final.runs(f)[-1][0]
    C = {k: v.pixels for q in OpenEXR.File(f"{HEAVY}r1920/{n}/{f:04d}.exr", separate_channels=True).parts for k, v in q.channels.items()}
    Z = C["ViewLayer.Depth.Z"].astype(np.float32)
    I = C["ViewLayer.Object Index.X"]
    near = ((np.abs(I - 2) < 0.5) & (Z < 13.0) & (Z > 0)).astype(np.float32)
    near = cv2.resize(near, (626, 360), interpolation=cv2.INTER_AREA)
    s = (comp.srgb(comp.scene(f"{HEAVY}r1920/{n}", "x", f)).clamp(0, 1) * 255).cpu().numpy()
    m = cv2.resize(s, (626, 360), interpolation=cv2.INTER_AREA) @ np.array([0.299, 0.587, 0.114], np.float32)
    o = O(f)[:360, :626].astype(np.float32) @ np.array([0.114, 0.587, 0.299], np.float32)
    m = m.astype(np.float32)
    w = cv2.dilate(near, np.ones((7, 7)))
    m = m * (w > 0.05) + np.float32(np.percentile(o, 80)) * (w <= 0.05)  # bright cloud behind the ship
    best = None
    for sg in (6.0, 3.0, 1.6):
        gx, gy = grad(m, sg)
        ox, oy = grad(o, sg)
        nm = np.sqrt(ox**2 + oy**2) + 0.15 * np.sqrt(ox**2 + oy**2).max()
        ux, uy = ox / nm, oy / nm
        yy, xx = np.mgrid[0:360:2, 0:626:2].astype(np.float32)
        ww = cv2.GaussianBlur(w, (0, 0), sg)

        def score(v):
            H = K @ rot(v) @ np.linalg.inv(K)
            q = H @ np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
            u, t = (q[0] / q[2]).astype(np.float32).reshape(xx.shape), (q[1] / q[2]).astype(np.float32).reshape(xx.shape)
            r = [cv2.remap(a, u, t, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) for a in (gx, gy, ww)]
            g = np.sqrt(r[0] ** 2 + r[1] ** 2)
            return float((r[2] * np.abs(r[0] * ux[::2, ::2] + r[1] * uy[::2, ::2])).sum() / (r[2] * g).sum())

        if best is None:
            C0 = [p] + [p + np.array([a, b, c]) for a in np.linspace(-0.09, 0.09, 13) for b in np.linspace(-0.06, 0.06, 9) for c in (-0.03, 0, 0.03)]
            S_ = [score(v) for v in C0]
            i = int(np.argmax(S_))
            best, bs = C0[i], S_[i]
        else:
            bs = score(best)
        d = {6.0: 0.012, 3.0: 0.006, 1.6: 0.003}[sg]
        for _ in range(160):
            v = best + rng.normal(size=3) * d * np.array([1, 1, 0.8])
            q = score(v)
            if q > bs:
                best, bs = v, q
    p = best
    H = K @ rot(best) @ np.linalg.inv(K)
    c = np.linalg.inv(H) @ np.array([420.0, 280.0, 1])
    c = c[:2] / c[2] - [420, 280]
    out.append((f, *best, bs, score(np.zeros(3))))
    print(
        f,
        "turn x y z deg",
        np.degrees(best).round(2),
        "score",
        round(bs, 3),
        "without",
        round(out[-1][5], 3),
        "shift at the deck",
        c.round(1),
        flush=True,
    )
np.savez("qa/poseerr.npz", v=np.array(out))
