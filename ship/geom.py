"""Measured shape of the bow in ship axes (x forward, y port, z up, metres; foredeck z = 0). Pure numpy, tables from curves.py: shared by build.py (render model), collision.py and overlay.py."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import json, numpy as np

ROOT = PROJ
HERE = ROOT + "ship/"
J = json.load(open(ROOT + "ref/ship_points.json"))
_c = np.load(HERE + "ref/curves.npz")
_s, _edge, _rl = _c["s"], _c["edge"], _c["rail"]
_q = _edge[:, :2]
STAY_S, STAY_T, STAY_B, STAY_P, RAIL_END, PLATE_OUT, PLATE_IN = (
    _c[k] for k in ("STAY_S", "STAY_T", "STAY_B", "STAY_P", "RAIL_END", "PLATE_OUT", "PLATE_IN")
)
S_PLATE, S_END = float(_c["S_PLATE"]), float(_c["S_END"])


def _round_tip(
    r, s, yc=0.9
):  # the traced rail alone leaves a small beak at the stem (it points away from the camera): round nose in plan, height solved so that the picture stays the same
    from pick import px

    r = r.copy()
    k = int(np.argmax(r[:, 1] > yc))
    d = (r[k + 3] - r[k - 3]) / (s[k + 3] - s[k - 3])
    sl = d[0] / d[1]
    a = -sl / (2 * yc)
    x0 = r[k, 0] + a * yc * yc
    t = s[: k + 1] / s[k]
    m1 = d[1] * s[k]
    m0 = 0.85 * yc
    y = (t**3 - 2 * t * t + t) * m0 + (3 * t * t - 2 * t**3) * r[k, 1] + (t**3 - t * t) * m1
    x = x0 - a * y * y
    old = px(r[: k + 40])
    z = np.interp(y, r[: k + 1, 1], r[: k + 1, 2])
    o = np.argsort(old[:, 0])
    for _ in range(12):
        p = px(np.c_[x, y, z])
        q = px(np.c_[x, y, z + 0.01])
        z = z - np.clip((p[:, 1] - np.interp(p[:, 0], old[o, 0], old[o, 1])) / ((q[:, 1] - p[:, 1]) / 0.01), -0.05, 0.05)
    M = np.c_[np.ones(k + 1), y * y]
    c = np.linalg.lstsq(M, z, rcond=None)[0]
    z = M @ c  # the height follows one smooth arch, not the noise of the trace
    w = np.clip((t - 0.55) / 0.45, 0, 1)[:, None]
    w = w * w * (3 - 2 * w)
    r[: k + 1] = np.c_[x, y, z] * (1 - w) + r[: k + 1] * w
    return r


_rl = _round_tip(_rl, _s)  # stays from the tip (index 0) to the aft end (index 8)
_tab = lambda T, s: np.stack([np.interp(np.atleast_1d(np.asarray(s, float)), _s, T[:, i]) for i in range(3)], 1)


def deck_edge(s):
    return _tab(_edge, s)  # s = arc length from the stem along the deck edge (port side)


def rail(s):
    return _tab(_rl, s)  # top of the bulwark; aft of the last stay it slopes straight down to the deck


s_of = lambda P: _s[((_q - np.asarray(P)[:2]) ** 2).sum(1).argmin()]
s_of_x = lambda x: np.interp(-np.asarray(x, float), -_q[:, 0], _s)


def inward(s):  # normal of the plating pointing inboard
    s = np.atleast_1d(np.asarray(s, float))
    n = np.c_[normal_in(s), np.zeros(len(s))]
    q = rail(s) - deck_edge(s)
    q /= np.linalg.norm(q, axis=1)[:, None] + 1e-9
    n = n - q * (n * q).sum(1)[:, None]
    return n / np.linalg.norm(n, axis=1)[:, None]


def plating(s, h):
    P, Q = deck_edge(s), rail(s)
    h = np.asarray(h, float).reshape(-1, 1)
    return P + (Q - P) * h  # inner face, h 0 deck .. 1 rail


def lean(s, ds=0.02):  # horizontal lean per metre of height at deck level (also used aft of the bulwark, fading out)
    s = np.atleast_1d(np.asarray(s, float))
    q = np.minimum(s, STAY_S[-1])
    d = rail(q) - deck_edge(q)
    L = d[:, :2] / d[:, 2:]
    f = np.interp(s, [STAY_S[-1], S_PLATE, s_of_x(8.0), s_of_x(0.0), S_END], [1, 0.85, 0.5, 0.15, 0.03])
    return L * f[:, None]


def normal_in(s, ds=0.03):
    a, b = deck_edge(np.maximum(np.atleast_1d(s) - ds, 0))[:, :2], deck_edge(np.atleast_1d(s) + ds)[:, :2]
    t = b - a
    t /= np.linalg.norm(t, axis=1)[:, None]
    return np.c_[-t[:, 1], t[:, 0]] * -1 * -1  # inboard direction in plan


M = np.array([1, -1, 1.0])
STAY_T[8], STAY_P[8] = (15.030, 4.000, 0.790), (
    15.055,
    float(np.interp(-15.055, -_q[:, 0], _q[:, 1])),
    0.0,
)  # last stay: ends at the inner edge of the end plate, not at the rail (found from both sides of the picture)


def _bez(a, b, c, d, w):
    w = np.reshape(w, (-1, 1))
    return np.asarray(a) * (1 - w) ** 3 + 3 * np.asarray(b) * w * (1 - w) ** 2 + 3 * np.asarray(c) * w * w * (1 - w) + np.asarray(d) * w**3


END_OUT = lambda w: _bez(
    RAIL_END, (15.356, 4.304, 1.140), (14.498, 4.092, 0.535), PLATE_OUT, w
)  # end plate of the bulwark, outer and inner edge from the rail (w = 0) to the deck (w = 1): one curve fitted to port and starboard side of the picture
END_IN = lambda w: _bez((15.304, 4.105, 1.052), (14.864, 3.964, 0.668), (14.368, 3.846, 0.308), PLATE_IN, w)
RAILING = np.array(
    [
        (12.93, 4.221),
        (12.31, 4.369),
        (11.62, 4.535),
        (10.97, 4.689),
        (10.39, 4.822),
        (9.76, 4.957),
        (9.19, 5.068),
        (8.6, 5.170),
        (8.0, 5.255),
        (7.5, 5.311),
        (7.0, 5.351),
    ]
)  # top pipe of the deck railing (z = .955), x y, port: traced line, 2 - 6 cm inside the deck edge
# --- hull outside: cubic sections from the deck edge (slope = lean) to the waterline z = -6.5, then to the keel z = -10.5
WL, KEEL = -6.5, -10.5
X_STEM_WL, X_STEM_KEEL = 18.35, 16.6


def _wl(s):  # waterline and bilge partner points of deck station s
    f = np.clip(np.atleast_1d(s) / S_END, 0, 1)
    x = X_STEM_WL + (-6.2 - X_STEM_WL) * f**1.02
    d = X_STEM_WL - x
    y = 5.75 * (1 - np.exp(-((d / 8.2) ** 1.05))) * np.interp(d, [0, 0.2, 40], [1, 1, 1])
    return np.c_[x, y]


def _kl(s):
    f = np.clip(np.atleast_1d(s) / S_END, 0, 1)
    x = X_STEM_KEEL + (-6.2 - X_STEM_KEEL) * f**1.02
    d = X_STEM_KEEL - x
    y = 3.2 * (1 - np.exp(-((d / 13.0) ** 1.5)))
    return np.c_[x, y]


def hull(s, z):  # outer skin; z array same length as s
    s = np.atleast_1d(np.asarray(s, float))
    z = np.broadcast_to(np.asarray(z, float), s.shape)
    P = deck_edge(s)[:, :2]
    L = lean(s)
    W, K = _wl(s), _kl(s)
    H = -WL
    t = np.clip((z - WL) / H, 0, 1)[:, None]
    sl = (P - W) / H
    m1, m0 = L * H, sl * H * 0.35
    h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
    up = h00 * W + h10 * m0 + h01 * P + h11 * m1
    u = np.clip((z - KEEL) / (WL - KEEL), 0, 1)[:, None]
    dn = K + (W - K) * np.sin(u * np.pi / 2) ** 0.8 if False else K + (W - K) * (1 - (1 - u) ** 2.2)
    r = np.where((z >= WL)[:, None], up, dn)
    r[:, 1] = np.maximum(r[:, 1], 0)
    return np.c_[r, z]


# --- gun deck. The brief says about 0.7 m; the picture only fits 2.40 (see NOTES.md). All of it was measured on rays from the key-0 eye, so scaling the whole group about the eye changes its height without changing the key-0 picture.
EYE = np.array([0.0, 5.31347, 6.24])
TOP_Z, FLOOR_Z = 2.40, 2.32
LOW_K = (EYE[2] - 0.70) / (EYE[2] - TOP_Z)


def to_low(P):
    return EYE + (np.asarray(P, float) - EYE) * LOW_K  # the same thing with the coaming top at z = 0.70


PLATFORM = np.array([(7.897, 2.837), (5.85, 4.33), (4.2, 4.553), (0.55, 4.72), (0.55, -4.72), (4.2, -4.553), (5.80, -4.33), (7.680, -2.855)])
GUN_AXIS = np.array([6.285, -0.083])
ARC_R = 2.232
ARC_END = np.radians(129.0)
HATCH_K = 1.036
HATCH0 = (5.115, 5.873, 1.228, 1.998, 2.95)
HATCH = tuple(
    float(EYE[i] + (q - EYE[i]) * HATCH_K) for i, q in zip((0, 0, 1, 1, 2), HATCH0)
)  # box hatch: first fitted at 2.95 m, then moved along the rays until its foot stands inside the hazard line as in the picture
SLAB = (4.92, 6.30, -0.645, 0.645, 2.67)
SLAB_FRONT = 0.80
TRUNNION = np.array([6.58, 0.0, 3.972])
BARREL_L = 1.76
BARREL_A, BARREL_B = -0.9, 40.0  # elevation in degrees, before / after the wave
POSTS = {
    "P1": ((4.70, 3.93), (4.67, 3.97)),
    "P2": ((5.53, 3.30), (5.56, 3.35)),
    "P3": ((6.36, 2.71), (6.29, 2.76)),
    "P4": ((7.27, 1.62), (7.30, 1.63)),
    "P5": ((7.26, 0.65), (7.30, 0.65)),
}
POST_H = 0.98  # foot xy, top xy
SKIRT_R = 0.615  # radius of the wet cover after the wave (film frame 1141, left edge between z 2.74 and 3.42)
LADDER = (5.345, 4.458)
# --- things on the foredeck
STRINGER = ((0.592, 0.055), (0.252, 0.060))
BOLLARDS = [
    np.array(q)[:, :2]
    for q in (J["bollards_aft_tops"], J["bollards_front_port_tops"], J["bollards_front_centre_tops"], J["bollards_front_starboard_tops"])
]
BOLLARDS.insert(1, BOLLARDS[0] * [1, -1])
CIRCLE = (14.33, 2.33, 0.42)
SCUTTLE = (16.50, 1.645)
VENT_POST = (15.80, 3.41, 0.70)
DARK_VENT = (9.385, 4.87)
