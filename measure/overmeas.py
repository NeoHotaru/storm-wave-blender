"""Light in the white water while it closes over the ship, measured in the original on a coarse raster (8 x 6 fields) for frames 522-563: mean colour of each field over pixels that are white water; ship (own render) and dark water left out, empty fields filled from their neighbours. -> ref/over.json"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, json, numpy as np, cv2

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import yuv, OpenEXR

O = yuv.Reader((PROJ + "ref/orig.mp4"))
GX, GY = 8, 6
out = {}
raw = []
for f in range(522, 564):
    o = O(f)[:360, :626, ::-1].astype(np.float32)
    Y = o @ np.array([0.299, 0.587, 0.114], np.float32)
    C = {k: v.pixels for p in OpenEXR.File(f"{HEAVY}r1920/d2/{f:04d}.exr", separate_channels=True).parts for k, v in p.channels.items()}
    I = cv2.resize((np.abs(C["ViewLayer.Object Index.X"] - 2) < 0.5).astype(np.float32), (626, 360), interpolation=cv2.INTER_AREA)
    ship = cv2.dilate((I > 0.3).astype(np.uint8), np.ones((9, 9))) > 0
    ok = (Y > 135) & ~ship
    ok = cv2.erode(ok.astype(np.uint8), np.ones((7, 7))) > 0
    g = np.full((GY, GX, 3), np.nan)
    for j in range(GY):
        for i in range(GX):
            b = slice(round(j * 360 / GY), round((j + 1) * 360 / GY)), slice(round(i * 626 / GX), round((i + 1) * 626 / GX))
            m = ok[b]
            if m.mean() > 0.18:
                g[j, i] = o[b][m].mean(0)
    for _ in range(12):  # fill
        h = np.isnan(g[..., 0])
        if not h.any():
            break
        p = np.pad(g, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
        n = np.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
        with np.errstate(all="ignore"):
            a = np.nanmean(n, 0)
        g[h] = a[h]
    raw.append(g)
raw = np.array(raw)
k = np.exp(-0.5 * (np.arange(-3, 4) / 1.2) ** 2)
k /= k.sum()
s = np.stack([sum(k[q + 3] * raw[np.clip(np.arange(len(raw)) + q, 0, len(raw) - 1)] for q in range(-3, 4))])[0]
json.dump(dict(first=522, grid=np.round(s, 1).tolist()), open((PROJ + "ref/over.json"), "w"))
np.set_printoptions(linewidth=200)
for f in (526, 534, 541, 547, 553, 559):
    print(f)
    print((s[f - 522] @ np.array([0.299, 0.587, 0.114])).round().astype(int))
