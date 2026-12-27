"""crop of the stacked picture with a grid in key-0 pixels: python crop.py out x0 y0 x1 y1 scale"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, cv2, numpy as np

o = sys.argv[1]
x0, y0, x1, y1 = map(float, sys.argv[2:6])
s = float(sys.argv[6])
a = cv2.imread((PROJ + "ref/ship_sr_soft.png"))
X0, Y0, S = -160, -60, 3
T = np.array([[S / s, 0, (x0 - X0) * S + 1], [0, S / s, (y0 - Y0) * S + 1], [0, 0, 1.0]])
W, H = int((x1 - x0) * s), int((y1 - y0) * s)
b = cv2.warpPerspective(a, T, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP).astype(np.float32)
g = cv2.GaussianBlur(b, (0, 0), s * 0.8)
b = np.clip(b + 1.0 * (b - g), 0, 255)
lo, hi = np.percentile(b, [1, 99])
b = np.clip((b - lo) / (hi - lo) * 235 + 10, 0, 255).astype(np.uint8).copy()
st = 10 if s >= 7 else 20
for x in range(int(np.ceil(x0 / st) * st), int(x1), st):
    X = int((x - x0) * s)
    cv2.line(b, (X, 0), (X, 6), (0, 255, 255), 1)
    cv2.putText(b, str(x), (X + 2, 16), 0, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
for y in range(int(np.ceil(y0 / st) * st), int(y1), st):
    Y = int((y - y0) * s)
    cv2.line(b, (0, Y), (6, Y), (0, 255, 255), 1)
    cv2.putText(b, str(y), (8, Y + 4), 0, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(o, b, [1, 94])
