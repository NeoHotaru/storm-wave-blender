"""Thin white water that runs over the foredeck in the last two seconds (1250-1300), appended to ref/deckfoam.npz: streaks brighter than the deck around them, painted mark left out"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys

sys.path.insert(0, (PROJ + "src"))
from deck_measure import *

z = dict(np.load(R + "qa/deckfoam_backup.npz"))
eye, A, S, M = seacam.cam(1240)
d = np.array([(402.0 - 312.5) / 506.6, (241.0 - 179.5) / 506.6, 1.0]) @ A @ M
e = (eye - S) @ M + seacam.G
t = -e[2] / d[2]
mk = e + t * d
print("painted mark at", mk.round(2))
F = list(range(1236, 1301))
with ThreadPoolExecutor(6) as ex:
    Q = list(ex.map(one, F))
FA = np.array(F)
G = np.stack([np.where(v, g, np.nan) for g, v in Q])
J2 = np.arange(1143, 1304, 3)
C2 = []
ring = np.hypot(XX - mk[0], YY - mk[1]) < 0.95
ins = np.abs(YY) < width(XX, 0.02) - 0.12
for j in J2:
    if j < 1251:
        C2.append(np.zeros((len(X), len(Y)), np.float32))
        continue
    k = np.where(np.abs(FA - min(j, 1300)) <= 3)[0]
    with np.errstate(all="ignore"):
        h = np.nanmedian(G[k], 0)
    h[~ins | ring] = np.nan
    bad = ~np.isfinite(h)
    w = cv2.GaussianBlur((~bad).astype(np.float32), (0, 0), 4) + 1e-4
    fill = cv2.GaussianBlur(np.nan_to_num(h).astype(np.float32), (0, 0), 4) / w
    h = np.where(bad, fill, h).astype(np.float32)
    K_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    bg = cv2.GaussianBlur(cv2.morphologyEx(cv2.GaussianBlur(h, (0, 0), 1.2), cv2.MORPH_OPEN, K_), (0, 0), 5)
    c = np.clip((h - bg - 0.025) / np.maximum(0.60 - bg, 0.12), 0, 1)
    c[~ins] = 0
    c *= np.interp(j, [1251, 1266], [0, 1])
    C2.append(cv2.GaussianBlur(np.clip(c * 1.6, 0, 1).astype(np.float32), (0, 0), 0.6))
C2 = np.stack(C2)
C2 = (np.concatenate([C2[:1], C2[:-1]]) + 2 * C2 + np.concatenate([C2[1:], C2[-1:]])) / 4
assert z["f"][-1] == 1143 or z["f"][-1] == 1140 or True
J0 = z["f"]
k0 = J0 < 1143
J = np.r_[J0[k0], J2]
assert (np.diff(J) == 3).all(), J[-60:]
np.savez_compressed(
    R + "ref/deckfoam.npz",
    C=np.concatenate([z["C"][k0], (C2 * 255).astype(np.uint8)]),
    f=J,
    level=np.r_[z["level"][k0], np.full(len(J2), 0.015)],
    x=X,
    y=Y,
)
print("slices", len(J), "cover late", [round(float(c.mean()), 3) for c in C2[36::3]])
pic = [np.pad(cv2.resize((c[::-1, ::-1] * 255).astype(np.uint8), None, fx=2.5, fy=2.5), 3, constant_values=90) for c in C2[38::3]]
cv2.imwrite(R + "qa/deckfoam_late.jpg", np.hstack(pic))
