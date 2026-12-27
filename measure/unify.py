"""One continuous movement of ship, phone and long waves for frames -60 ... 1340. World: metres, x = course, y = port, z up, 0 = still water. Real scale .78 of the first guess. -> ref/motion.npz
ship axes: origin = foot of the eye on the foredeck plane, x forward, y port, z up; deck = 0; world = S + Rz(yaw) Ry(pitch, bow up +) Rx(roll, port up +) (p - G)
"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np

sys.path.insert(0, (PROJ + "src"))
from respond import Sea, FPS
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Ro

R = PROJ
A, B = Sea(R + "ref/sea_A2.npz"), Sea(R + "ref/sea_B.npz")
SC = 0.78
po = np.load(R + "ref/pose.npz")
F0, F1 = -60, 1341
q = np.arange(F0, F1)
n = len(q)
at = lambda f: f - F0
# speed: the ship runs into the great wave and loses speed within a second
v = PchipInterpolator(
    [-60, 519, 530, 540, 550, 565, 600, 700, 780, 1031, 1341],
    np.r_[A.U[0], np.array([1, 0.86, 0.47, 0.18, 0.02, -0.06, 0, 0]) * (A.U[0] - B.U[0]) + B.U[0], B.U[0], B.U[0]],
)(q)
X = np.cumsum(v) / FPS
X -= X[at(0)]
vy = np.interp(q, [-60, 520, 700, 1031, 1341], [A.U[1], A.U[1], 0.4, B.U[1], B.U[1]])
Y = np.cumsum(vy) / FPS
Y -= Y[at(0)]
# waves: weights in time and the shift that puts part b under the ship
wa = np.interp(q, [-60, 640, 900, 1341], [1, 1, 0, 0])
wb = np.interp(q, [-60, 790, 900, 1341], [0, 0, 1, 1])
wa, wb = [gaussian_filter1d(3 * w**2 - 2 * w**3, 8) for w in (wa, wb)]
wm = 1 - wa - wb
XB, YB = X[at(1031)], Y[at(1031)]
tb = (q - 1031) / FPS


def join(fa, fb, va, vb, keys, lam=1500.0, wk=0.08):  # measured pieces (weight 1) and hand-set keys (weight wk) under the smoothest third derivative
    from scipy.linalg import solveh_banded

    w, y = np.zeros(n), np.zeros(n)
    w[at(fa)] = 1
    y[at(fa)] = va
    w[at(fb)] = 1
    y[at(fb)] = vb
    for k in keys:
        i = min(at(k[0]), n - 1)
        w[i] += wk
        y[i] = k[1]
    D = np.array([-1.0, 3, -3, 1])
    ab = np.zeros((4, n))
    ab[0] = w
    for a in range(4):
        for b in range(a, 4):
            ab[b - a, a : n - 3 + a] += lam * D[a] * D[b]
    return solveh_banded(ab, w * y, lower=True)


ra = np.arange(2, 531)
rb = np.arange(1033, 1236)
deg = np.degrees
pit = join(
    ra,
    rb,
    A.z["pit"][ra] + deg(A.z["off"]),
    B.z["pit"][rb] + deg(B.z["off"]),
    [
        (-60, -1.9),
        (-30, 0.8),
        (548, -4.8),
        (570, -6.0),
        (595, -7.0),
        (620, -5.6),
        (650, -1.4),
        (690, 3.6),
        (740, 7.2),
        (790, 7.4),
        (845, 7.4),
        (875, 8.8),
        (905, 9.4),
        (930, 8.0),
        (955, 4.2),
        (980, -1.0),
        (1004, -5.8),
        (1020, -8.0),
        (1250, -0.5),
        (1260, -1.6),
        (1270, -3.2),
        (1280, -4.4),
        (1290, -5.2),
        (1300, -6.1),
        (1320, -6.8),
        (1341, -6.4),
    ],
)
rol = join(
    ra,
    rb,
    A.z["rol"][ra] + deg(A.z["rof"]),
    B.z["rol"][rb] + deg(B.z["rof"]),
    [
        (-60, 2.5),
        (-30, 4),
        (550, 6.0),
        (575, 4.4),
        (610, 0),
        (660, -3.6),
        (720, -3.2),
        (780, -0.6),
        (845, -0.8),
        (875, -2.6),
        (910, -4.2),
        (950, -3.8),
        (985, -1.8),
        (1010, -0.6),
        (1250, -8.2),
        (1260, -9.2),
        (1270, -9.4),
        (1280, -9.2),
        (1290, -8.2),
        (1300, -6.6),
        (1320, -3),
        (1341, 0),
    ],
)
ha, pa = A.resp(X, Y, q)
ha = ha + A.spl(np.clip(q, 0, 534), A.z["hv"])
hb, pb = B.resp(X - XB, Y - YB, q)
hb = hb + B.spl(np.clip(q, 1031, 1300), B.z["hv"])
rh = np.arange(1052, 1236)
hv = join(
    ra,
    rh,
    ha[at(ra)],
    hb[at(rh)],
    [
        (-60, ha[at(-60)]),
        (-30, ha[at(-30)]),
        (560, -3.6),
        (580, -3.9),
        (600, -3.8),
        (620, -3.2),
        (650, -2.0),
        (680, -1.3),
        (720, -1.4),
        (760, -2.2),
        (800, -3.0),
        (840, -3.4),
        (870, -3.2),
        (900, -2.0),
        (930, -0.2),
        (960, 1.4),
        (985, 2.0),
        (1010, 1.0),
        (1030, -0.2),
        (1250, hb[at(1250)]),
        (1275, hb[at(1275)]),
        (1300, hb[at(1300)]),
        (1341, hb[at(1300)] - 1),
    ],
)
yaw = join(
    ra,
    rb,
    deg(A.spl(ra, A.z["yaw"])),
    deg(B.spl(rb, B.z["yaw"])),
    [(-60, 0.6), (600, -0.8), (700, -1.6), (850, -2.2), (980, -2.0), (1300, -1.5), (1341, -1.5)],
    2e4,
)
# phone in the ship
P = np.full((n, 6), np.nan)
num, err = po["num"], po["err"]
g = np.isfinite(po["pose"][:, 0]) & (err < 2.5) & ((np.arange(1301) < 547) | (num > 60))
f = np.where(g)[0]
pose = po["pose"].copy()
pose[:, 3:] *= SC
pose[547:, 3:] *= 0.35
out = np.zeros((n, 6))
from scipy.ndimage import median_filter

for j in range(6):
    y = pose[f, j]
    m = median_filter(y, 9)
    k = np.abs(y - m) < (0.02 if j < 3 else 0.12)
    ff, yy = f[k], m[k] * 0.5 + y[k] * 0.5 if False else y[k]
    ex = [(-60, yy[0]), (1341, yy[-1])]
    if j < 3:
        ex += [
            (575, np.radians([3.0, 6.0, 1.5][j])),
            (620, np.radians([3.4, 4.0, 1.0][j])),
            (680, np.radians([5.4, 1.5, -0.5][j])),
            (740, np.radians([6.8, -0.6, -1.4][j])),
            (800, np.radians([7.3, -0.8, -1.5][j])),
            (850, np.radians([7.5, -0.6, -0.8][j])),
            (880, np.radians([7.6, -0.6, 1.2][j])),
            (930, np.radians([7.6, 0.4, 1.4][j])),
            (965, np.radians([6.5, 2.2, 1.0][j])),
        ]
    else:
        ex += [(600, 0), (700, 0.02), (800, 0), (900, 0)]
    fx = np.r_[ff, [e[0] for e in ex]]
    yx = np.r_[yy, [e[1] for e in ex]]
    o = np.argsort(fx)
    fx, yx = fx[o], yx[o]
    u = np.r_[True, np.diff(fx) > 0]
    out[:, j] = PchipInterpolator(fx[u], yx[u])(q)
jit = out - gaussian_filter1d(out, 3, axis=0)
hand = gaussian_filter1d(out, 1.0, axis=0)
late = np.clip((q - 545) / 20, 0, 1)[:, None]
hand = (
    hand * (1 - late) + gaussian_filter1d(out, 3.0, axis=0) * late
)  # the first part keeps the tremble of the hand, the second is measured more roughly
G = np.array([31 * SC - 43, 0, -6.5])
np.savez(
    R + "ref/motion.npz",
    q=q,
    X=X,
    Y=Y,
    Z=hv,
    yaw=np.radians(yaw),
    pitch=np.radians(pit),
    roll=np.radians(rol),
    cam=hand,
    M0=po["M0"],
    E0=po["E0"] * SC,
    G=G,
    f=float(po["f"]),
    wa=wa,
    wb=wb,
    wm=wm,
    XB=XB,
    YB=YB,
    v=v,
    vy=vy,
    SC=SC,
)
fig, a = plt.subplots(5, 1, figsize=(24, 22))
raw = np.load(R + "ref/ship_raw.npz")
a[0].plot(raw["pit"], ".", ms=2, c="gray")
a[0].plot(q, pit)
a[0].set_ylim(-14, 12)
a[0].set_title("pitch")
a[1].plot(raw["rol"], ".", ms=2, c="gray")
a[1].plot(q, rol)
a[1].set_ylim(-14, 12)
a[1].set_title("roll")
a[2].plot(q, hv)
a[2].plot(q, ha, ":", q, hb, ":")
a[2].set_ylim(-10, 9)
a[2].set_title("heave")
a[3].plot(q, np.degrees(hand[:, :3]))
a[3].plot(np.arange(1301), np.degrees(po["pose"][:, :3]), ".", ms=1.5)
a[3].set_ylim(-14, 14)
a[3].set_title("phone turn deg")
a[4].plot(q, v, q, X / 20, q, yaw, q, wa, q, wb)
a[4].set_title("speed, X/20, yaw, weights")
[(x.grid(True), x.set_xlim(-60, 1341), x.set_xticks(range(-50, 1341, 50))) for x in a]
plt.tight_layout()
plt.savefig(R + "qa/unify.png", dpi=50)
print("done", X[at(1300)].round(1))
