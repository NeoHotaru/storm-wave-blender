"""Contact sheet of original frames. sheet.py out.jpg cols width f f f ... [crop=x0,y0,x1,y1]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, cv2, numpy as np

a = [x for x in sys.argv[1:] if "=" not in x]
o = dict(x.split("=") for x in sys.argv[1:] if "=" in x)
out, n, w = a[0], int(a[1]), int(a[2])
c = [int(v) for v in o.get("crop", "0,0,626,360").split(",")]
T = []
for f in map(int, a[3:]):
    im = cv2.imread(f"{PROJ}ref/f/{f+1:04d}.png")[c[1] : c[3], c[0] : c[2]]
    im = cv2.resize(im, (w, round(w * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA if w < im.shape[1] else cv2.INTER_CUBIC)
    cv2.putText(im, str(f), (6, 20), 0, 0.6, (0, 0, 0), 3)
    cv2.putText(im, str(f), (6, 20), 0, 0.6, (80, 255, 255), 1)
    T.append(im)
while len(T) % n:
    T.append(T[-1] * 0)
cv2.imwrite(out, np.vstack([np.hstack(T[i : i + n]) for i in range(0, len(T), n)]), [1, 92])
