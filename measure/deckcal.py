"""Light of the white water lying on the foredeck, clip against mine: factor DECK of comp.py measured frame by frame (two pictures with different factors give the slope, so that haze on the window does not disturb). deckcal.py dir,dir f,f,..."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ.setdefault("DOWN", "1")
os.environ["NOWHITE"] = "1"
import sys, json, cv2, numpy as np, torch

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import comp, yuv, seacam
from glass import Glass

lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
D0 = comp.DECK
O = yuv.Reader("ref/orig.mp4")
G = Glass(626 if os.environ["DOWN"] == "1" else 1920 // int(os.environ["DOWN"]))
R = []
for f in [int(q) for q in sys.argv[2].split(",")]:
    d = next((q for q in sys.argv[1].split(",") if os.path.exists(f"{q}/{f:04d}.exr")), None)
    if d is None:
        continue
    P = []
    for k in (1.0, 1.3):
        comp.DECK = ([0, 9999], [k, k], [k, k], [k, k]) if "rel" not in sys.argv else (D0[0], *[[k * v for v in q] for q in D0[1:]])
        P.append(
            lin(
                cv2.resize(
                    G.shoot(f, comp.scene(d, (HEAVY + "full/") + ("e1" if f < 1048 else "e"), f), grain=0.0).cpu().numpy(),
                    (626, 360),
                    interpolation=cv2.INTER_AREA,
                )
            )
        )
    _, Z, I = comp.load(f"{d}/{f:04d}.exr")
    H, W = Z.shape
    kk = W / 626
    eye, A, S, M = seacam.cam(f)
    yy, xx = torch.meshgrid(torch.arange(H, device="cuda").float(), torch.arange(W, device="cuda").float(), indexing="ij")
    tt = lambda a: torch.tensor(np.asarray(a, np.float32), device="cuda")
    r = ((xx + 0.5 - 313.0 * kk) / (506.6 * kk))[..., None] * tt(A[0]) + ((yy + 0.5 - 180.0 * kk) / (506.6 * kk))[..., None] * tt(A[1]) + tt(A[2])
    q = (r * Z[..., None] + tt(eye - S)) @ tt(M) + tt(seacam.G)
    dk = ((I - 1).abs() < 0.5) & (q[..., 2] > -0.25) & (q[..., 2] < 2.0) & (q[..., 0] > 2.5) & (q[..., 0] < 25.0) & (q[..., 1].abs() < 5.8)
    sm = lambda a: cv2.resize(a.cpu().numpy(), (626, 360), interpolation=cv2.INTER_AREA)
    m = (sm(dk.float()) > 0.8) & (sm(comp.load.w) > 0.7)
    m = cv2.erode(m.astype(np.uint8), np.ones((7, 7))) > 0
    b = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), 3)
    o, p, q = b(lin(O(f)[:360, :626, ::-1] / 255.0)), b(P[0]), b(P[1])
    Y = o @ np.array([0.21, 0.72, 0.07], np.float32)
    if m.sum() < 400:
        print(f, "too few points", m.sum())
        continue
    m &= Y > np.percentile(Y[m], 35)
    a = [np.median(x[m], 0) for x in (o, p, q)]
    k = 1 + 0.3 * (a[0] - a[1]) / np.maximum(a[2] - a[1], 1e-4)
    R.append((f, k))
    print(
        f,
        "points",
        int(m.sum()),
        "clip",
        (255 * np.clip(a[0], 0, 1) ** (1 / 2.2)).round(0),
        "mine",
        (255 * np.clip(a[1], 0, 1) ** (1 / 2.2)).round(0),
        "factor",
        k.round(2),
        flush=True,
    )
