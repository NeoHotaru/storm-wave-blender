"""Second threshold picture: only the fine structure of foam (dots, small lace) for places whose cover was measured. -> heavy/tex/foamF.npy, qa/foamF.jpg"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import re

s = open((PROJ + "src/foamtex.py"), encoding="utf8").read()
i = s.index("w1x, w1y")
exec(s[:i].replace("manual_seed(11)", "manual_seed(23)"))
w1x, w1y, w2x, w2y = noise(0.9, 0.8), noise(0.9, 0.8), noise(0.22, 0.2), noise(0.22, 0.2)
W = lambda a, s=1.0: warp(a, s * (0.12 * w1x + 0.035 * w2x), s * (0.10 * w1y + 0.035 * w2y))
d2 = line(W(noise(0.95, 0.5, 0.35)))
d3 = line(W(noise(0.42, 0.27, 0.4), 0.7))
d4 = line(noise(0.17, 0.14, 0.4))
big = noise(1.1, 0.7, 0.5)
gr = noise(0.075, 0.07, 0.5)
gr2 = noise(0.04, 0.04, 0.5)
soft = lambda *a: -torch.logsumexp(torch.stack([-x * 2.2 for x in a]), 0) / 2.2
T = soft(d2 / 0.055 + 0.5 * big, d3 / 0.04 + 1.3 + 0.5 * big, d4 / 0.028 + 2.5 + 0.5 * big) + 1.05 * gr + 0.5 * gr2 + 0.3 * big
r = torch.argsort(torch.argsort(T.reshape(-1))).view(N, N).float() / N**2
np.save((HEAVY + "tex/foamF.npy"), (r * 65535).cpu().numpy().astype(np.uint16))
O = []
for c in (0.05, 0.12, 0.25, 0.45, 0.65, 0.85):
    a = torch.clamp((c - r) / 0.06 + 0.5, 0, 1)
    a = F.avg_pool2d(a[None, None], 2)[0, 0][:600, :400].T.cpu().numpy()
    im = (np.stack([a * 150 + 70, a * 160 + 52, a * 175 + 36], -1)).astype(np.uint8).copy()
    cv2.putText(im, f"c={c}", (8, 24), 0, 0.7, (0, 255, 255), 2)
    O.append(im)
cv2.imwrite((PROJ + "qa/foamF.jpg"), np.vstack([np.hstack(O[i : i + 3]) for i in (0, 3)]), [1, 92])
