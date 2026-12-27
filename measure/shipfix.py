"""How the ship really moves after the great wave (572-1040): pitch and roll from the sea edge of the clip seen by a phone whose direction against the ship is known (camfix.py). Old values were only drawn through between 571 and 1031.
python shipfix.py [write]   reads qa/motion_v6.npz + qa/camfix_v6.npz, writes ref/motion.npz + ref/camfix.npz (phone turn after 726 now inside motion.npz: cam)
"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np
from scipy.interpolate import UnivariateSpline as US
from scipy.spatial.transform import Rotation as Ro

R = PROJ
mo = dict(np.load(R + "qa/motion_v6.npz"))
fx = np.load(R + "qa/camfix_v6.npz")
Q = mo["q"].astype(float)
deg = np.degrees
FP = 506.6
at = lambda n, f: float(np.interp(f, Q, mo[n]))


def rot(y, p, r):
    cy, sy, cp, sp, cr, sr = np.cos(y), np.sin(y), np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    return (
        np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        @ np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
        @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    )


def crel(f):
    c = np.array([np.interp(f, Q, mo["cam"][:, j]) for j in range(3)])
    v = np.array([np.interp(f, fx["f"], fx["v"][:, j]) for j in range(3)])
    return Ro.from_rotvec(v).inv() * Ro.from_rotvec(c)  # phone against the ship, before M0


RAIL = {
    728: (0, -13),
    736: (1.5, -16.5),
    738: (0.7, -16.3),
    740: (0.7, -19),
    742: (7.3, -8),
    744: (7.2, -8),
    746: (7.5, -10.5),
    748: (8.1, -1.3),
    750: (8.4, 3.3),
    752: (9.8, 17.2),
    754: (11, 18.2),
    756: (2, 11),
    758: (0.6, 9.1),
    760: (-6.2, 0),
    762: (-4.2, 1.8),
    764: (-3.0, 1.0),
    767: (0, 0),
    770: (0, 0),
}  # posts of the railing in the clip against mine (px), read off qa/rail.jpg: hand movements in the first second behind the wave


def _turn(dx, dy):  # turn of the phone that moves the two post tops by dx, dy
    from scipy.optimize import least_squares as ls

    P = np.array([(544.6, 264.0), (487.5, 260.5)])
    d = np.c_[(P - [312.5, 179.5]) / FP, [1, 1]]

    def e(v):
        q = d @ Ro.from_rotvec([v[0], v[1], 0]).as_matrix()
        return ((q[:, :2] / q[:, 2:] * FP + [312.5, 179.5]) - P - [dx, dy]).ravel()

    return np.r_[ls(e, [0, 0]).x, 0]


_rf = sorted(RAIL)
_rv = np.array([_turn(*RAIL[k]) for k in _rf])


def crel(f, _c=crel):
    return (
        (Ro.from_rotvec([np.interp(f, _rf, _rv[:, j]) for j in range(3)]).inv() * _c(f))
        if _rf[0] <= f < 767
        else (Ro.from_rotvec(_rv[0]).inv() * _c(f) if 700 <= f < _rf[0] else _c(f))
    )


Arel = lambda f: crel(f).as_matrix() @ mo["M0"]


def att(
    f, row, slope, off
):  # sea edge: row at x = 140 and slope -> pitch, roll of the ship in degrees; the edge lies `off` px under the true horizon
    y0 = (row - off + slope * 172.5 - 179.5) / FP
    n = np.array([slope, -1.0, y0])
    n /= np.linalg.norm(n)
    u = Arel(f).T @ n
    return deg(np.arcsin(u[0])), deg(np.arctan2(u[1], u[2]))


def edge(f, p, r):
    u = rot(0, np.radians(p), np.radians(r))[2]
    n = Arel(f) @ u
    return 179.5 + FP * n[2] / -n[1] + n[0] / -n[1] * (140 - 312.5), n[0] / -n[1]  # row at x = 140 and slope of the horizon for a given ship


z = np.load(R + "qa/hz_e.npz")
D = {}
for f, row in {753: 6, 756: 12, 759: 10, 768: 33, 771: 35, 774: 37, 777: 38, 780: 38, 783: 38}.items():
    D[f] = att(f, row, 0.034, 20.0)
SL = lambda f: float(
    np.interp(f, [784, 800, 830, 838, 850, 862, 870, 878, 886, 900], [0.034, 0.036, 0.042, 0.06, 0.08, 0.105, 0.13, 0.135, 0.135, 0.135])
)  # slope read by eye (hzread.py), the tracker's own is too coarse
for f, row in zip(z["f"], z["row"]):
    if 784 <= f <= 897:
        D[int(f)] = att(f, row, SL(f), 22.0 if f < 880 else np.interp(f, [880, 897], [22, 12]))


def old(f):
    o = (Arel(f), crel(f))
    c0 = Ro.from_rotvec([np.interp(f, Q, mo["cam"][:, j]) for j in range(3)]).as_matrix() @ mo["M0"]
    M = rot(at("yaw", f), at("pitch", f), at("roll", f))
    m = (M @ c0.T) @ o[0]
    return deg(np.arcsin(m[2, 0])), deg(
        np.arctan2(m[2, 1], m[2, 2])
    )  # phone keeps its world direction of the first solve, the ship takes the measured turn


P_ = (
    [
        (571, deg(at("pitch", 571)), 9),
        (572, deg(at("pitch", 572)), 9),
        (590, -5.2, 1),
        (620, 0.6, 1),
        (650, 4.2, 1),
        (676, 1.6, 1),
        (700, -3.6, 1),
        (716, -7.6, 1),
        (728, -9.2, 1.0),
        (738, -9.4, 1.0),
        (746, -8.9, 1.0),
    ]
    + [(f, D[f][0], 1.4 if f < 784 else 0.7) for f in sorted(D)]
    + [
        (f, float(np.interp(f, [908, 920, 932, 944, 956, 968, 980, 992, 1004, 1016], [5.5, 4.0, 2.4, 0.5, -1.5, -3.3, -4.9, -6.2, -7.2, -7.9])), 0.8)
        for f in range(908, 1020, 12)
    ]
    + [(f, deg(at("pitch", f)), 5) for f in range(1026, 1060, 2)]
)
R_ = (
    [(571, deg(at("roll", 571)), 9), (572, deg(at("roll", 572)), 9), (600, 2.4, 1), (640, -0.5, 1), (690, 0.8, 1), (730, 2.6, 1)]
    + [(f, D[f][1], 0.5) for f in sorted(D)]
    + [
        (
            f,
            float(
                np.interp(
                    f, [908, 920, 932, 944, 956, 968, 980, 992, 1004, 1016, 1026], [-3.6, -4.6, -5.6, -6.2, -6.3, -6.0, -5.6, -4.9, -4.0, -2.7, -1.5]
                )
            ),
            0.8,
        )
        for f in range(908, 1020, 12)
    ]
    + [(f, deg(at("roll", f)), 5) for f in range(1030, 1060, 2)]
)


def fit(T, s):
    x, y, w = [np.array(v, float) for v in zip(*T)]
    return US(x, y, w=w, k=4, s=s)


if __name__ == "__main__":
    a = np.arange(Q[0], Q[-1] + 1)
    assert (a == Q).all()
    new = {}
    for n, T, s in (("pitch", P_, float(__import__("os").environ.get("SP", 45))), ("roll", R_, 40.0)):
        c = fit(T, s)(Q)
        o = deg(mo[n])
        w = np.clip((Q - 571) / 8, 0, 1) * np.clip((1044 - Q) / 12, 0, 1)
        w = w * w * (3 - 2 * w)
        new[n] = o + (c - o) * w
    for f in list(range(571, 750, 12)) + list(range(753, 1050, 6)):
        i = int(f - Q[0])
        p, r = new["pitch"][i], new["roll"][i]
        e, s = edge(f, p, r)
        d = D.get(f)
        row = float(np.interp(f, z["f"], z["row"])) if 784 <= f <= 930 else None
        print(
            f,
            "pitch %6.2f (old %6.2f) deg/s %5.1f" % (p, deg(mo["pitch"][i]), (new["pitch"][i + 1] - new["pitch"][i - 1]) / 2 * 29.92),
            "roll %6.2f (old %5.2f) deg/s %5.1f" % (r, deg(mo["roll"][i]), (new["roll"][i + 1] - new["roll"][i - 1]) / 2 * 29.92),
            "| read",
            "%6.2f %6.2f" % d if d else "",
            "| turned %5.1f %5.1f" % old(f) if 756 <= f <= 1036 else "",
            "| my horizon %5.1f slope %.2f" % (e, s),
            "edge in the clip %.0f" % row if row else "",
        )
    if "write" in sys.argv:
        out = dict(mo)
        out["pitch"], out["roll"] = np.radians(new["pitch"]), np.radians(new["roll"])
        C = mo["cam"].copy()
        for i, f in enumerate(Q):
            if 726 <= f <= 1040:
                C[i, :3] = crel(f).as_rotvec()
        out["cam"] = C
        v = fx["v"].copy()
        v[fx["f"] >= 700] = 0
        np.savez(R + "qa/motion_v7.npz", **out)
        np.savez(R + "qa/camfix_v7.npz", f=fx["f"], v=v)
        print("written to qa/motion_v7.npz, qa/camfix_v7.npz")
