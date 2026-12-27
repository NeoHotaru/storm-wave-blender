"""Light of the white water while it closes over the window (frames 558-577), 8 x 6 fields, dark deck left out -> ref/close.json (same way as overmeas.py)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, json, numpy as np, cv2

sys.path.append((PROJ + "src"))
import yuv

O = yuv.Reader((PROJ + "ref/orig.mp4"))
GX, GY = 8, 6
raw = []
for f in range(558, 582):
    o = O(f)[:360, :626, ::-1].astype(np.float32)
    Y = o @ np.array([0.299, 0.587, 0.114], np.float32)
    ok = cv2.erode((Y > float(np.interp(f, [570, 571, 574, 578, 581], [138, 128, 126, 108, 95]))).astype(np.uint8), np.ones((11, 11))) > 0
    g = np.full((GY, GX, 3), np.nan)
    for j in range(GY):
        for i in range(GX):
            b = slice(round(j * 360 / GY), round((j + 1) * 360 / GY)), slice(round(i * 626 / GX), round((i + 1) * 626 / GX))
            m = ok[b]
            if m.mean() > 0.30:
                g[j, i] = o[b][m].mean(0)
    for _ in range(12):
        h = np.isnan(g[..., 0])
        if not h.any():
            break
        p = np.pad(g, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
        n = np.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = np.nanmean(n, 0)
        g[h] = a[h]
    raw.append(g)
raw = np.array(raw)
k = np.exp(-0.5 * (np.arange(-2, 3) / 0.9) ** 2)
k /= k.sum()
s = sum(k[q + 2] * raw[np.clip(np.arange(len(raw)) + q, 0, len(raw) - 1)] for q in range(-2, 3))
json.dump(dict(first=558, grid=np.round(s, 1).tolist()), open((PROJ + "ref/close.json"), "w"))
for f in (560, 566, 570, 575):
    print(f)
    print((s[f - 558] @ np.array([0.299, 0.587, 0.114])).round().astype(int))
