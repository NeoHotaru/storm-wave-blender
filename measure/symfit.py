"""Camera of key frame 0 from the symmetry of the bow: 9 frames on each side, tops on the rail and feet on the deck. Ship axes: x forward, y to port (left), z up, deck = 0, metres. -> ref/cam0.npz"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import numpy as np
from scipy.optimize import least_squares

R = PROJ
Lt = [(285, 240), (296, 231), (303.5, 221.5), (310.5, 211.5), (317.5, 203), (324, 196), (329, 190), (337, 185.5), (355, 183)]
Rt = [(534.5, 257), (510.5, 244.5), (485, 232), (462, 221), (442, 211), (423, 201.5), (410, 195.5), (393, 189), (372.5, 184.5)]
Lf = [(314, 275), (321, 262), (329, 251), (337, 240), (342, 231), (346, 226), (349, 222), (354, 219), (359, 219.5)]
Rf = [(509, 286), (479.5, 270.5), (455, 258), (432, 246), (413.5, 234), (396.5, 224), (389.5, 223), (384, 220.5), (375, 219.5)]
wF = np.array([1, 0.3, 1, 1, 1, 0.3, 1, 1, 1.0])
wR = np.array([1, 1, 1, 1, 1, 0.5, 1, 1, 0.6])
C = np.array([312.5, 179.5])
H = 8.0
n = 9
PL = [((290.5, 293), (550.5, 305)), ((301.5, 292.5), (538.5, 304.5))]  # feet of the end plates


def rot(yaw, pitch, roll):  # rows: camera right, down, forward in ship axes
    f = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)])
    r = np.array([np.sin(yaw), -np.cos(yaw), 0])
    d = np.cross(f, r)
    c, s = np.cos(roll), np.sin(roll)
    return np.array([c * r + s * d, -s * r + c * d, f])


def pr(P, q, f):
    M = rot(*q[:3])
    X = (P - np.array([0, q[3], H])) @ M.T
    return X[:, :2] / X[:, 2:] * f + C


def un(p):
    q = p[:4]
    f = np.exp(p[4]) * 500
    a = p[5 : 5 + 3 * n].reshape(n, 3)
    b = np.c_[p[5 + 3 * n : 5 + 5 * n].reshape(n, 2), np.zeros(n)]
    e = np.c_[p[5 + 5 * n :].reshape(2, 2), np.zeros(2)]
    return q, f, a, b, e


m = np.array([1, -1, 1.0])


def res(p):
    q, f, a, b, e = un(p)
    r = [
        pr(a, q, f) - Lt,
        pr(a * m, q, f) - Rt,
        (pr(b, q, f) - Lf) * wF[:, None],
        (pr(b * m, q, f) - Rf) * wR[:, None],
        pr(e, q, f) - [x[0] for x in PL],
        pr(e * m, q, f) - [x[1] for x in PL],
    ]
    A = np.array([(390, 312.5), (560, 321.5)])
    M = rot(*q[:3])
    d = np.c_[(A - C) / f, np.ones(2)] @ M
    g = d * ((0.9 - H) / d[:, 2])[:, None]
    return np.r_[
        np.concatenate(r).ravel() / 0.8,
        (g[0, 0] - g[1, 0]) / 0.1,
        p[4] / 0.06,
        (np.diff(a[:, 2], 2)) / 0.15,
        (np.diff(a[:, 0], 2)) / 0.5,
        (np.diff(b[:, 0], 2)) / 0.5,
    ]


best = None
for yaw in (0, -0.1, 0.1):
    for y0 in (0, 3, 6):
        x = np.linspace(21, 35, n)
        y = 4.8 * np.sqrt(np.clip(1 - ((x - 21) / 14.5) ** 2, 0.01, 1))
        p = np.r_[yaw, 0.15, 0, y0, 0, np.c_[x, y, np.full(n, 1.2)].ravel(), np.c_[x - 1, y - 0.5].ravel(), 20, 4.8, 20, 4.4]
        s = least_squares(res, p, loss="soft_l1", f_scale=1.5, max_nfev=400)
        if best is None or s.cost < best.cost:
            best = s
q, f, a, b, e = un(best.x)
print("cost", best.cost.round(2), "yaw pitch roll deg", np.degrees(q[:3]).round(2), "eye y", q[3].round(2), "height", H, "focal", f.round(1))
print("tops (x y z)\n", a.round(2))
print("feet\n", b.round(2))
print("plates", e.round(2))
E = np.concatenate([pr(a, q, f) - Lt, pr(a * m, q, f) - Rt, pr(b, q, f) - Lf, pr(b * m, q, f) - Rf])
print("errors px\n", np.abs(E).max(1).round(1).reshape(4, 9))
A = lambda uv, z: (lambda d: d * ((z - H) / d[2]) + [0, q[3], H])(np.r_[(np.array(uv) - C) / f, 1] @ rot(*q[:3]))
print("platform corner", A((390, 312.5), 0.9).round(2), "right", A((560, 321.5), 0.9).round(2), "45 deg end", A((317.5, 380), 0.9).round(2))
print("circle", A((345.5, 288), 0).round(2), "width", (A((332.5, 286), 0) - A((359, 290), 0)).round(2))
print("windlass left drum foot", A((398, 296), 0).round(2), "right drum foot", A((432, 302), 0).round(2))
print("gun canvas foot", A((585, 372), 0.9).round(2))
print("right front bollard", A((415, 246), 0).round(2), "left", A((354, 241), 0).round(2))
print("horizon of the deck plane at row", (C[1] - f * np.tan(q[1])).round(1))
np.savez(R + "ref/cam0.npz", q=q, f=f, tops=a, feet=b, plates=e, H=H)
