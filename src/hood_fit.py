"""The sheet of water that the bow throws up when it runs into the great wave: when and how fast does the water leave every place of the bow rim? Fitted so that its first and last water fly along the edges seen in the original (ref/hood_edges.json). -> ref/hood.json"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, json, numpy as np

sys.path.insert(0, (PROJ + "src"))
import seacam
from scipy.optimize import least_squares

FPS = 29.921
F = 506.6
RX = np.array([24.75, 24.5, 24.0, 23.25, 22.5, 21.75, 21, 20.25, 19.5, 18.75, 18, 17.25, 16.5, 15.75, 15.0, 14.25])
RY = np.array([0, 0.62, 1.32, 1.92, 2.22, 2.5, 2.77, 3.01, 3.24, 3.46, 3.68, 3.89, 4.10, 4.29, 4.29, 4.21])
RZ = np.array([1.30, 1.33, 1.35, 1.34, 1.29, 1.25, 1.23, 1.21, 1.18, 1.16, 1.14, 1.12, 1.10, 1.08, 1.01, 0.55])
AL = np.r_[0, np.cumsum(np.hypot(np.diff(RX), np.diff(RY)))]
AL = AL / AL[-1]


def rim(u):  # u -1 (starboard) .. 0 stem .. 1 (port): place on the top edge of the bulwark and the horizontal direction away from the ship
    a = np.abs(u)
    s = np.where(u < 0, -1.0, 1.0)
    p = np.stack([np.interp(a, AL, RX), s * np.interp(a, AL, RY), np.interp(a, AL, RZ)], -1)
    e = 0.02
    q = lambda b: np.stack([np.interp(b, AL, RX), np.interp(b, AL, RY)], -1)
    t = q(np.clip(a + e, 0, 1)) - q(np.clip(a - e, 0, 1))
    n = np.stack([t[..., 1], -t[..., 0]], -1)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where((a < 0.03)[..., None], np.array([1.0, 0.0]), n)
    return p, np.stack([n[..., 0], s * n[..., 1], 0 * a], -1)


_c = {}


def shipv(f):  # place, turn and speed of the ship at a frame
    k = round(float(f), 2)
    if k not in _c:
        S, M = seacam.ship(k)
        S1, M1 = seacam.ship(k + 0.5)
        S0, M0 = seacam.ship(k - 0.5)
        _c[k] = (S, M, (S1 - S0) * FPS, (M1 - M0) * FPS)
    return _c[k]


def start(u, t, vz, vo, vx):  # world place and speed of water that leaves the rim at u, frame t (arrays)
    p, n = rim(u)
    X, V = np.zeros(p.shape), np.zeros(p.shape)
    G = seacam.G
    tq = np.round(np.asarray(t, float), 1)
    v = n * np.asarray(vo)[..., None]
    v[..., 2] += vz
    v[..., 0] += vx
    for k in np.unique(tq):
        m = tq == k
        S, M, dS, dM = shipv(k)
        q = p[m] - G
        X[m] = S + q @ M.T
        V[m] = dS + q @ dM.T + v[m] @ M.T
    return X, V


def fly(X, V, dt, wind, tau):
    W = np.array([wind, 0.0, -9.81 * tau])
    e = np.exp(-dt / tau)[..., None]
    return X + W * dt[..., None] + tau * (V - W) * (1 - e)


def proj(P, f):
    eye, A, S, M = seacam.cam(f)
    q = (P - eye) @ A.T
    z = np.maximum(q[..., 2], 0.3)
    return np.stack([q[..., 0] / z * F + 312.5, q[..., 1] / z * F + 179.5], -1), q[..., 2]


UK = np.array([-1, -0.66, -0.33, 0, 0.33, 0.66, 1.0])
NK = len(UK)
NAMES = ("t0", "z0", "o0", "x0", "t1", "z1", "o1", "x1")
PRI = dict(t0=(521.2, 1.2), z0=(15.0, 3.5), o0=(3.5, 2.5), x0=(-1.0, 3.0), t1=(526.0, 1.6), z1=(10.0, 3.0), o1=(3.0, 2.5), x1=(-1.0, 3.0))


def unpack(p):
    return {n: p[i * NK : (i + 1) * NK] for i, n in enumerate(NAMES)}, p[-2], p[-1]


def curve(q, which, f, wind, tau, u):
    g = lambda n: np.interp(u, UK, q[n + which])
    t = np.minimum(g("t"), f)
    X, V = start(u, t, g("z"), g("o"), g("x"))
    return fly(X, V, (f - t) / FPS, wind, tau)


def dist(P, L):  # distance of points to a polyline
    a, b = L[:-1][None], L[1:][None]
    d = b - a
    t = np.clip(((P[:, None] - a) * d).sum(-1) / np.maximum((d**2).sum(-1), 1e-6), 0, 1)
    r = P[:, None] - (a + t[..., None] * d)
    k = np.linalg.norm(r, axis=-1).argmin(1)
    return r[np.arange(len(P)), k]


if __name__ == "__main__":
    E = json.load(open((PROJ + "ref/hood_edges.json")))
    I = {int(k): np.array(v) for k, v in E["inner"].items()}
    O = {int(k): np.array(v) for k, v in E["outer"].items()}
    ug = np.linspace(-1, 1, 41)

    def res(p, full=False):
        q, wind, tau = unpack(p)
        r = []
        info = []
        for f, P in I.items():
            L, _ = proj(curve(q, "1", f, wind, tau, ug), f)
            d = dist(P, L)
            r.append(d.ravel() / 4.0)
            info.append(("inner", f, np.linalg.norm(d, axis=1).mean()))
        for f, P in O.items():
            c = curve(q, "0", f, wind, tau, ug)
            side = []
            for e in (0, -1):
                ts = np.linspace(q["t0"][e], min(q["t1"][e], f), 9)
                w = (ts - q["t0"][e]) / max(q["t1"][e] - q["t0"][e], 0.1)
                mixv = lambda n: q[n + "0"][e] * (1 - w) + q[n + "1"][e] * w
                X, V = start(np.full(9, UK[e]), ts, mixv("z"), mixv("o"), mixv("x"))
                side.append(fly(X, V, (f - ts) / FPS, wind, tau))
            L, _ = proj(np.concatenate([side[0][::-1], c, side[1]]), f)
            m = P[:, 1] > 12
            d = dist(P[m], L)
            r.append(d.ravel() / 6.0)
            info.append(("outer", f, np.linalg.norm(d, axis=1).mean()))
        for n in NAMES:
            m, s = PRI[n]
            r.append((q[n] - m) / s * 0.35)
            r.append(np.diff(q[n], 2) / s * 0.8)
            sym = q[n] - q[n][::-1]
            r.append(sym / s * 0.25)
        r.append(np.maximum(q["t0"] + 1.5 - q["t1"], 0) * 3)
        r.append(np.array([(wind + 8) / 4 * 0.5, (tau - 1.6) / 0.5 * 0.5]))
        return (np.concatenate(r), info) if full else np.concatenate(r)

    LO = dict(t0=519.0, z0=6.0, o0=-2.0, x0=-8.0, t1=522.5, z1=2.0, o1=-2.0, x1=-9.0)
    HI = dict(t0=525.0, z0=24.0, o0=11.0, x0=5.0, t1=533.0, z1=19.0, o1=11.0, x1=5.0)
    lo = np.concatenate([np.full(NK, LO[n]) for n in NAMES] + [[-14.0, 0.5]])
    hi = np.concatenate([np.full(NK, HI[n]) for n in NAMES] + [[2.0, 4.0]])
    best = None
    rg = np.random.default_rng(1)
    for k in range(5):
        p0 = np.concatenate([np.full(NK, PRI[n][0] + (rg.normal() * PRI[n][1] * 0.5 if k else 0)) for n in NAMES] + [[-8.0, 1.6]])
        S = least_squares(
            res,
            np.clip(p0, lo + 1e-3, hi - 1e-3),
            bounds=(lo, hi),
            x_scale=np.concatenate([np.full(NK, PRI[n][1]) for n in NAMES] + [[3.0, 0.4]]),
            diff_step=0.01,
            max_nfev=25,
            loss="soft_l1",
        )
        print("start", k, "cost", round(S.cost, 1), flush=True)
        best = S if best is None or S.cost < best.cost else best
    S = best
    r, info = res(S.x, True)
    q, wind, tau = unpack(S.x)
    print("cost", round(S.cost, 1), "wind", round(wind, 1), "tau", round(tau, 2))
    [print(n, np.round(q[n], 1).tolist()) for n in NAMES]
    print("mean distance px", [(a, f, round(float(d), 1)) for a, f, d in info])
    json.dump(
        dict(u=UK.tolist(), wind=float(wind), tau=float(tau), **{n: q[n].tolist() for n in NAMES}), open((PROJ + "ref/hood.json"), "w"), indent=1
    )
    import cv2

    T = []
    for f in sorted(set(I) | set(O)):
        a = cv2.resize(cv2.imread(f"{PROJ}ref/f/{f+1:04d}.png"), None, fx=1.4, fy=1.4, interpolation=cv2.INTER_CUBIC)
        pl = lambda L, c, w=2: cv2.polylines(a, [np.int32(np.clip(L, -2000, 3000) * 1.4)], False, c, w, cv2.LINE_AA)
        if f in I:
            pl(I[f], (60, 60, 255))
        if f in O:
            pl(O[f], (80, 255, 80))
        for wh, c in (("0", (255, 200, 0)), ("1", (255, 0, 255))):
            L, _ = proj(curve(q, wh, f, wind, tau, ug), f)
            pl(L, c)
        P, _ = rim(ug)
        S_, M_ = seacam.ship(f)
        L, _ = proj(S_ + (P - seacam.G) @ M_.T, f)
        pl(L, (0, 255, 255), 1)
        cv2.putText(a, str(f), (8, 26), 0, 0.8, (0, 0, 0), 4)
        cv2.putText(a, str(f), (8, 26), 0, 0.8, (80, 255, 255), 2)
        T.append(a)
    while len(T) % 3:
        T.append(T[0] * 0)
    cv2.imwrite((PROJ + "qa/hood_fit.jpg"), np.vstack([np.hstack(T[i : i + 3]) for i in range(0, len(T), 3)]), [1, 86])
