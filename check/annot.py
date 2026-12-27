"""enlarged upper part of frames with ticks for reading coordinates: python annot.py out f,f y0 y1 scale per_row"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, cv2, numpy as np

o, q = sys.argv[1:3]
y0, y1 = int(sys.argv[3]), int(sys.argv[4])
s = float(sys.argv[5])
k = int(sys.argv[6])
I = []
for f in map(int, q.split(",")):
    im = cv2.imread(f"{PROJ}ref/f/{f + 1:04d}.png")[y0:y1]
    g = cv2.createCLAHE(2.5, (4, 3)).apply(cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[..., 0])
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    lab[..., 0] = g
    im = cv2.resize(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    for x in range(0, 626, 50):
        cv2.line(im, (int(x * s), 0), (int(x * s), 5), (0, 0, 255), 1)
        cv2.putText(im, str(x), (int(x * s) + 2, 12), 0, 0.35, (0, 0, 255), 1, cv2.LINE_AA)
    for y in range((y0 // 20 + 1) * 20, y1, 20):
        cv2.line(im, (0, int((y - y0) * s)), (im.shape[1], int((y - y0) * s)), (0, 0, 255) if y % 100 == 0 else (90, 90, 200), 1)
        cv2.putText(im, str(y), (2, int((y - y0) * s) - 2), 0, 0.35, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(im, str(f), (im.shape[1] - 60, 26), 0, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    I.append(im)
while len(I) % k:
    I.append(I[0] * 0)
cv2.imwrite(o, np.vstack([np.hstack(I[i : i + k]) for i in range(0, len(I), k)]), [1, 90])
