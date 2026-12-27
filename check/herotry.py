"""quick look at the white water of the great wave beside the original at the clip's own size: herotry.py frames out.jpg [scale]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ.setdefault("DOWN", "2")
import sys, time, numpy as np, cv2, torch

sys.path[:0] = [(PROJ + "src"), (PROJ + "src")]
import comp, final, yuv, soft
from glass import Glass

W = 1920 // int(os.environ["DOWN"])
G = Glass(W)
O = yuv.Reader("ref/orig.mp4")
L = []
s = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
wt = np.array([0.114, 0.587, 0.299])
np.set_printoptions(linewidth=220)
BX = dict(left=(20, 240, 190, 350), mid=(250, 60, 440, 130), crestL=(120, 60, 240, 100), right=(500, 120, 620, 200))
for f in map(int, sys.argv[1].split(",")):
    t0 = time.time()
    v = (G.shoot(f, final.scene((HEAVY + "r1920"), f)) * 255).cpu().numpy()[..., ::-1]
    m = soft.picture(v.astype(np.float32))
    o = O(f).astype(np.float32)
    r = np.hstack([o, m]).clip(0, 255).astype(np.uint8)
    cv2.putText(r, str(f), (8, 28), 0, 0.9, (0, 0, 255), 2)
    L.append(cv2.resize(r, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC))
    t = f"{f} {time.time() - t0:.1f}s "
    for n, (x0, y0, x1, y1) in BX.items():
        a, b = [(q[y0:y1, x0:x1] @ wt) for q in (o, m)]
        t += f"| {n} {a.mean():.0f}/{b.mean():.0f} p90 {np.percentile(a, 90):.0f}/{np.percentile(b, 90):.0f} "
    print(t, flush=True)
n = 2 if len(L) > 1 else 1
L += [L[-1] * 0] * (-len(L) % n)
cv2.imwrite(sys.argv[2], np.vstack([np.hstack(L[i : i + n]) for i in range(0, len(L), n)]), [1, 91])
