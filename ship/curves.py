"""Runs outside Blender (needs scipy): turns the measured rail and stay points into tables for geom.py -> ref/curves.npz.  python curves.py"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import json, numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline, splprep, splev

ROOT = PROJ
HERE = ROOT + "ship/"
J = json.load(open(ROOT + "ref/ship_points.json"))
T0 = np.array(J["frames_top_on_rail_port"])[::-1]
B0 = np.array(J["frames_foot_on_deck_port"])[::-1]  # stays from the tip (index 0) to the aft end (index 8)
_r = np.load(HERE + "ref/rail.npz")
_k, _p = _r["k"], _r["p"].copy()
_p[0, 1] = 0
_rail = CubicSpline(_k, _p, bc_type=((1, np.array([0.0, np.linalg.norm(_p[1] - _p[0]) / _k[1], 0.0])), (2, np.zeros(3))))
RAIL_END = np.array([15.43, 4.185, 1.066])
PLATE_OUT, PLATE_IN = np.array([13.795, 4.05, 0.0]), np.array([13.857, 3.709, 0.0])


def rail_u(u):  # u 0 .. 1 measured part, 1 .. 1.12 straight run to the end of the rail
    u = np.atleast_1d(np.asarray(u, float))
    a = _rail(np.clip(u, 0, 1))
    w = np.clip((u - 1) / 0.12, 0, 1)[:, None]
    return a * (1 - w) + RAIL_END * w * (w > 0) + a * 0


_uu = np.linspace(0, 1.12, 2000)
_RR = rail_u(_uu)
STAY_U = np.array([_uu[((_RR - t) ** 2).sum(1).argmin()] for t in T0])
STAY_U[-1] = 1.12
STAY_T = rail_u(STAY_U)
STAY_B = B0.copy()
STAY_W = np.array([0.30, 0.32, 0.34, 0.36, 0.37, 0.38, 0.38, 0.38, 0.38])  # foot width of the stays
_e = STAY_T[:, :2] - STAY_B[:, :2]
_e /= np.linalg.norm(_e, axis=1)[:, None]
STAY_P = np.c_[STAY_B[:, :2] + _e * STAY_W[:, None], np.zeros(9)]  # foot of the plating at the stays
_aft = np.array(
    [
        (13.8, 4.045),
        (13.04, 4.22),
        (12.48, 4.365),
        (11.87, 4.51),
        (11.31, 4.645),
        (10.79, 4.765),
        (10.36, 4.865),
        (9.0, 5.14),
        (8.0, 5.30),
        (7.06, 5.42),
        (5, 5.62),
        (2, 5.80),
        (-2, 5.90),
        (-6.2, 5.92),
    ]
)
_tip = np.array([[STAY_P[0, 0] + 0.05, 0.0]])
_de = np.vstack([_tip, STAY_P[:, :2], _aft])
_full = np.vstack([(_de * [1, -1])[:0:-1], _de])  # mirrored, so the tip is smooth
_w = np.ones(len(_full))
_w[len(_de) - 1] = 3
_tck, _ = splprep(_full.T, w=_w * 30, s=len(_full) * 0.9, k=3)
_q = np.array(splev(np.linspace(0, 1, 6001), _tck)).T
_i0 = np.abs(_q[:, 1]).argmin() if False else int(np.argmax(_q[:, 0]))
_q = _q[_i0:]
_q[0, 1] = 0
_S = np.r_[0, np.cumsum(np.hypot(*np.diff(_q, axis=0).T))]


def deck_edge(s):
    s = np.atleast_1d(np.asarray(s, float))
    return np.c_[np.interp(s, _S, _q[:, 0]), np.interp(s, _S, _q[:, 1]), np.zeros(len(s))]  # s = arc length from the stem at deck level


S_END = _S[-1]
s_of = lambda P: _S[((_q - np.asarray(P)[:2]) ** 2).sum(1).argmin()]
s_of_x = lambda x: np.interp(-x, -_q[:, 0], _S)
STAY_S = np.array([s_of(p) for p in STAY_P])
S_PLATE = s_of(PLATE_OUT)
_map = PchipInterpolator(np.r_[0, STAY_S], np.r_[0, STAY_U])


def rail(s):  # top of the bulwark; aft of the last stay it slopes straight down to the deck
    s = np.atleast_1d(np.asarray(s, float))
    a = rail_u(_map(np.clip(s, 0, STAY_S[-1])))
    w = np.clip((s - STAY_S[-1]) / (S_PLATE - STAY_S[-1]), 0, 1)[:, None]
    b = RAIL_END * (1 - w) + deck_edge(np.maximum(s, S_PLATE)) * w
    return np.where(w > 0, b, a)


s = np.linspace(0, S_END, 12001)
np.savez(
    HERE + "ref/curves.npz",
    s=s,
    edge=deck_edge(s),
    rail=rail(s),
    STAY_S=STAY_S,
    STAY_T=STAY_T,
    STAY_B=STAY_B,
    STAY_P=STAY_P,
    S_PLATE=S_PLATE,
    S_END=S_END,
    RAIL_END=RAIL_END,
    PLATE_OUT=PLATE_OUT,
    PLATE_IN=PLATE_IN,
)
print("S_PLATE", round(float(S_PLATE), 3), "S_END", round(float(S_END), 2), "stays", STAY_S.round(2))
