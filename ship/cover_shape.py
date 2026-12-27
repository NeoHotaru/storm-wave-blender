"""Form of the covered gun as a signed distance function (smooth union of soft pillows), shared by cover_sim.py. All in ship axes, metres.
python cover_shape.py out.jpg [A|B]   draws the form (ray march, overcast shading) beside the original at the key-0 camera, with the outline laid over it.
"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, numba as nb

sys.path.insert(0, (PROJ + "ship"))
import pick


# one row per pillow: centre xyz, half axes, yaw (deg about z), pitch (deg, nose up about y), roll (deg about x), exponent (2 = ellipsoid, bigger = boxier), blend radius with the ones before
def rot(yaw, pitch, roll):
    a, b, c = np.radians([yaw, -pitch, roll])
    Z = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    X = np.array([[1, 0, 0], [0, np.cos(c), -np.sin(c)], [0, np.sin(c), np.cos(c)]])
    return Z @ Y @ X


def view_pillow(u, v, au, av, d, ad, ang=0.0, p=2.0, k=0.06):
    """pillow given in the picture: centre px, half size px, distance from the eye, half depth in metres, turn in the picture plane"""
    r = pick.ray(u, v)
    zc = 1.0
    r = r / np.linalg.norm(r)
    C = pick.E0 + r * d
    ri = np.cross(r, [0, 0, 1.0])
    ri /= np.linalg.norm(ri)
    up = np.cross(ri, r)
    a = np.radians(ang)
    R = np.stack([ri * np.cos(a) + up * np.sin(a), -ri * np.sin(a) + up * np.cos(a), r], 1)
    q = 1e-3
    f = lambda ax: np.linalg.norm(pick.px(C + ax * q)[0] - pick.px(C)[0]) / q
    return (C, np.array([au / f(R[:, 0]), av / f(R[:, 1]), ad]), R, p, k)


def pillow(c, h, yaw=0, pitch=0, roll=0, p=2.0, k=0.06):
    return (np.array(c, float), np.array(h, float), rot(yaw, pitch, roll), p, k)


def pack(L):
    return np.array([np.r_[c, h, R.T.ravel(), p, k] for c, h, R, p, k in L])


@nb.njit(cache=True, fastmath=True)
def sdf1(x, y, z, B):
    d = 1e9
    for i in range(len(B)):
        b = B[i]
        X, Y, Z = x - b[0], y - b[1], z - b[2]
        a0 = abs(b[6] * X + b[7] * Y + b[8] * Z) / b[3]
        a1 = abs(b[9] * X + b[10] * Y + b[11] * Z) / b[4]
        a2 = abs(b[12] * X + b[13] * Y + b[14] * Z) / b[5]
        p = b[15]
        if p == 2.0:
            k0 = np.sqrt(a0 * a0 + a1 * a1 + a2 * a2)
            g = np.sqrt((a0 / b[3]) ** 2 + (a1 / b[4]) ** 2 + (a2 / b[5]) ** 2) / max(k0, 1e-6)
        else:
            s = a0**p + a1**p + a2**p
            k0 = max(s, 1e-12) ** (1 / p)
            w = k0 ** (1 - p)
            g = np.sqrt((a0 ** (p - 1) * w / b[3]) ** 2 + (a1 ** (p - 1) * w / b[4]) ** 2 + (a2 ** (p - 1) * w / b[5]) ** 2)
        e = (k0 - 1) / max(g, 1e-6) if k0 > 0.05 else -min(b[3], b[4], b[5])
        k = b[16]
        h = max(k - abs(d - e), 0.0) / k
        d = min(d, e) - h * h * k * 0.25
    return d


@nb.njit(parallel=True, cache=True, fastmath=True)
def field(X, Y, Z, B):
    o = np.empty((len(X), len(Y), len(Z)), np.float32)
    for i in nb.prange(len(X)):
        for j in range(len(Y)):
            for k in range(len(Z)):
                o[i, j, k] = sdf1(X[i], Y[j], Z[k], B)
    return o


@nb.njit(parallel=True, cache=True, fastmath=True)
def march(E, D, B, floor):
    n = len(D)
    T = np.full(n, np.nan)
    N = np.zeros((n, 3))
    AO = np.ones(n)
    for i in nb.prange(n):
        d = D[i]
        t = 5.0
        for _ in range(140):
            x, y, z = E[0] + d[0] * t, E[1] + d[1] * t, E[2] + d[2] * t
            s = sdf1(x, y, z, B)
            if s < 1e-3:
                break
            t += s * 0.8
            if t > 13:
                break
        if t > 13 or z < floor:
            continue
        T[i] = t
        e = 2e-3
        g = np.array(
            [sdf1(x + e, y, z, B) - sdf1(x - e, y, z, B), sdf1(x, y + e, z, B) - sdf1(x, y - e, z, B), sdf1(x, y, z + e, B) - sdf1(x, y, z - e, B)]
        )
        g /= np.sqrt((g * g).sum())
        N[i] = g
        o = 0.0
        for q in (0.05, 0.12, 0.25, 0.5):
            o += max(q - sdf1(x + g[0] * q, y + g[1] * q, z + g[2] * q, B), 0.0) / q * 0.25
        AO[i] = max(1 - o, 0.08)
    return T, N, AO


def draw(P, box, s, floor=2.3):
    u0, v0, u1, v1 = box
    w, h = int((u1 - u0) * s), int((v1 - v0) * s)
    u, v = np.meshgrid(u0 + (np.arange(w) + 0.5) / s - 0.5, v0 + (np.arange(h) + 0.5) / s - 0.5)
    d = np.stack([(u.ravel() - pick.CX) / pick.F, (v.ravel() - pick.CY) / pick.F, np.ones(w * h)], 1) @ pick.M0
    d /= np.linalg.norm(d, axis=1)[:, None]
    T, N, AO = march(pick.E0, d, P, floor)
    L = (0.30 + 0.62 * np.clip(N[:, 2] * 0.5 + 0.5, 0, 1) ** 1.6 + 0.10 * N[:, 1]) * AO**0.7
    L[np.isnan(T)] = np.nan
    return L.reshape(h, w), T.reshape(h, w)


# --- the two forms --------------------------------------------------------------------------------------------------------------------------------
def bump(base, u, v, au, av, out, ad, ang=0.0, p=2.2, k=0.03):
    """pillow that stands out by `out` metres from the surface of the pillows in base, seen at (u, v)"""
    d = pick.ray(u, v)
    d = d / np.linalg.norm(d)
    T, _, _ = march(pick.E0, d[None], pack(base), 2.0)
    return view_pillow(u, v, au, av, float(T[0]) + ad - out, ad, ang, p, k)


def parts():
    """named pillows fitted to the picture (visible side) and completed on the far side"""
    vp = view_pillow
    core = [
        pillow((6.27, -0.03, 3.12), (0.56, 0.50, 0.34), 0, 0, 0, 2.8, 0.10),
        pillow((6.28, -0.03, 2.70), (0.43, 0.50, 0.34), 0, 0, 0, 3.2, 0.06),
        pillow((6.18, 0.02, 3.50), (0.50, 0.42, 0.40), 0, 0, 0, 2.4, 0.12),
    ]
    d0 = [
        vp(611.5, 271.0, 28.5, 25.2, 8.50, 0.46, -8, 2.5, 0.04),
        pillow((6.86, 0.0, 3.968), (0.17, 0.135, 0.13), 0, -0.9, 0, 2.2, 0.12),
        vp(638.5, 280.5, 31.5, 20.5, 8.40, 0.50, -11, 2.6, 0.22),
    ]
    f = lambda *q, **k: bump(core + d0, *q, **k)
    return dict(
        core=core,
        dome=d0
        + [
            f(608.5, 276, 10.0, 20, 0.046, 0.16, 3, k=0.022),
            f(635, 280, 12.0, 19, 0.046, 0.16, -2, k=0.022),
            f(658.0, 284, 7.5, 15, 0.028, 0.14, -6, k=0.02),
            vp(667.0, 290.0, 5.4, 11.0, 8.22, 0.15, -8, 2.3, 0.06),
        ],
        neck=[
            vp(613, 304.5, 21, 10.5, 8.27, 0.30, -20, 2.1, 0.03),
            vp(657, 309, 20.5, 9.5, 8.22, 0.30, 3, 2.3, 0.035),
            pillow((6.30, -0.30, 3.42), (0.46, 0.30, 0.15), 20, 0, 0, 2.3, 0.08),
        ],
        big=[
            vp(584.5, 329.5, 26, 20.5, 8.40, 0.40, -27, 2.3, 0.05),
            vp(619.5, 341, 18.5, 18, 8.26, 0.34, -14, 2.4, 0.035),
            vp(650, 354, 27, 14.5, 8.20, 0.34, -9, 2.4, 0.08),
            vp(650, 329, 25, 13, 8.45, 0.36, -20, 2.2, 0.08),
            pillow((6.40, -0.55, 3.02), (0.40, 0.34, 0.25), 20, 0, 8, 2.3, 0.05),
            pillow((6.62, -0.14, 3.08), (0.22, 0.38, 0.20), 0, 0, 0, 2.3, 0.08),
        ],
        low=[vp(586, 354, 18.5, 13, 8.45, 0.24, -14, 2.3, 0.03)],
    )


def form(which="A"):
    p = parts()
    if which == "A":
        return pack(p["core"] + p["dome"] + p["neck"] + p["big"] + p["low"])
    if which == "low":
        return pack(p["core"] + p["neck"][:0] + p["big"] + p["low"])  # without the hood


if __name__ == "__main__":
    import cv2
    import compare as C

    out = sys.argv[1]
    which = sys.argv[2] if len(sys.argv) > 2 else "A"
    box = (545, 222, 695, 392)
    s = 6
    P = form(which)
    L, T = draw(P, box, s, 2.67)
    a = C.ref(*box, s, "ship_sr.png") if which == "A" else None
    im = np.where(np.isnan(L), 0.30, L)
    im = (np.clip(C.srgb(im * 0.5), 0, 1) * 255).astype(np.uint8)
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    e = cv2.morphologyEx((~np.isnan(L)).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)) > 0
    dz = np.abs(np.diff(np.nan_to_num(T, nan=20), axis=0, prepend=0)) > 0.03
    b = a.copy()
    b[e] = (0, 0, 255)
    b[dz & ~e] = (0, 200, 255)
    for q in range(0, 170, 10):
        cv2.putText(b, str(box[1] + q), (0, q * s + 4), 0, 0.4, (0, 255, 255), 1)
    for q in range(0, 150, 10):
        cv2.putText(b, str(box[0] + q), (q * s - 10, 10), 0, 0.4, (0, 255, 255), 1)
    cv2.imwrite(out, np.hstack([b, im]), [1, 92])
