"""colour of sea, foam and deck in the finished look against the original, frame by frame: colcmp.py exrdir simdir frames"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, cv2, numpy as np, torch

sys.path.insert(0, (PROJ + "src"))
import comp
from glass import Glass

ex, sim, fr = sys.argv[1:4]
G = None
lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
print("frame | region: original sRGB  ours sRGB  ratio in linear light (original/ours) | 10 % and 90 % brightness original, ours")
for f in map(int, fr.split(",")):
    im = comp.scene(ex, sim, f)
    G = G or Glass(im.shape[1])
    v = G.shoot(f, im).cpu().numpy()
    v = cv2.resize(v, (626, 360), interpolation=cv2.INTER_AREA)
    o = cv2.imread(f"ref/f/{f+1:04d}.png")[..., ::-1].astype(np.float32) / 255
    C, Z, I = comp.load(f"{ex}/{f:04d}.exr")
    I = cv2.resize(I.cpu().numpy(), (626, 360), interpolation=cv2.INTER_NEAREST)
    Z = cv2.resize(Z.cpu().numpy(), (626, 360), interpolation=cv2.INTER_NEAREST)
    b = lambda a: cv2.GaussianBlur(a, (0, 0), 4)
    ov, vv = b(o), b(v)
    Y = lambda a: a @ [0.2126, 0.7152, 0.0722]
    sea = np.abs(I - 1) < 0.5
    dark = (Y(ov) < 0.50) & (Y(vv) < 0.55)
    L = [f"{f}"]
    for n, m in (
        ("sea<40m", sea & dark & (Z < 40)),
        ("sea 40-120", sea & dark & (Z >= 40) & (Z < 120)),
        ("sea>120", sea & dark & (Z >= 120)),
        ("ship", np.abs(I - 2) < 0.5),
    ):
        if m.sum() < 600:
            continue
        A, B = ov[m], vv[m]
        r = lin(A).mean(0) / lin(B).mean(0)
        q = lambda a: [int(np.percentile(Y(a) * 255, p)) for p in (10, 90)]
        L.append(f"{n}: {(A.mean(0)*255).astype(int).tolist()} {(B.mean(0)*255).astype(int).tolist()} x{r.round(2).tolist()} {q(A)},{q(B)}")
    print(" | ".join(L), flush=True)
