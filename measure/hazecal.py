"""How the sea fades into the haze: brightness of the original and mine against the distance of my own water, as a share of the sky right above the horizon. python hazecal.py"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["DOWN"] = "1"
os.environ["NOWHITE"] = "1"
import sys, glob, cv2, numpy as np

sys.path.insert(0, (PROJ + "src"))
import comp, seamask
from glass import Glass

lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
G = Glass(626)
G.bare = True
run = lambda f: "a" if f < 334 else "b" if f < 395 else "c" if f < 450 else "d2" if f < 572 else "e1" if f < 1048 else "e"
BN = [64, 90, 120, 150, 190, 240, 300, 400, 550, 800, 1400, 5000]
acc = []
for p in sorted(glob.glob((HEAVY + "r_fm/*.exr"))):
    f = int(os.path.basename(p)[:4])
    if 440 < f < 520 or 860 < f < 1000 or f % 16:
        continue
    im = comp.scene((HEAVY + "r_fm"), f"{HEAVY}full/{run(f)}", f)
    v = lin(G.shoot(f, im, grain=0.0).cpu().numpy())
    o = lin(cv2.imread(f"{PROJ}ref/f/{f+1:04d}.png")[..., ::-1].astype(np.float32) / 255)
    C, Z, I = [q.cpu().numpy() for q in comp.load(p)]
    sea = (np.abs(I - 1) < 0.5) & (C[..., 3] > 0.9) & ~seamask.mask(f, 4)
    sky = C[..., 3] < 0.02
    d = np.zeros((360, 626), bool)
    hy = np.where(sky, np.arange(360)[:, None], 0).max(0)
    for x in range(5, 600):
        d[max(hy[x] - 22, 0) : max(hy[x] - 6, 0), x] = sky[max(hy[x] - 22, 0) : max(hy[x] - 6, 0), x]
    if d.sum() < 1500:
        continue
    so, sv = np.median(o[d], 0), np.median(v[d], 0)
    r = [f]
    for a, b in zip(BN[:-1], BN[1:]):
        m = sea & (Z >= a) & (Z < b)
        r += [np.median(o[m], 0) / so, np.median(v[m], 0) / sv] if m.sum() > 60 else [np.full(3, np.nan)] * 2
    acc.append(r)
A = np.array([np.stack(r[1:]) for r in acc])
print("frames", len(acc))
print("distance      original (share of sky) R G B      mine")
for part, s in (("0-440", np.array([r[0] < 450 for r in acc])), ("1000-1300", np.array([r[0] > 900 for r in acc]))):
    print(part)
    for i, (a, b) in enumerate(zip(BN[:-1], BN[1:])):
        print(
            f"{a:5d}-{b:<5d}",
            np.nanmedian(A[s][:, 2 * i], 0).round(3),
            np.nanmedian(A[s][:, 2 * i + 1], 0).round(3),
            " spread of original G",
            np.round(np.nanpercentile(A[s][:, 2 * i, 1], [15, 85]), 2),
        )
