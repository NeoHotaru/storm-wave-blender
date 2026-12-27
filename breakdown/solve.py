"""Part 2 of the breakdown: lines of the ship model and a net on the computed sea, laid over the clip through the solved camera; curves of the ship's movement."""

from kit import *

_e = np.load(B + "edges.npz")
SEG, GRP = _e["s"].astype(float), _e["g"]
MO = np.load(R + "ref/motion.npz")
QF = MO["q"]


def lines(f, tol=0.02):  # visible parts of the model's edges
    Z, I = depth(f)
    n = 7
    u = np.linspace(0, 1, n)
    P = SEG[:, None, :3] * (1 - u[None, :, None]) + SEG[:, None, 3:] * u[None, :, None]
    m = len(SEG)
    p, z = project(ofship(P.reshape(-1, 3), f), f)
    ix, iy = np.round(p[:, 0]).astype(int), np.round(p[:, 1]).astype(int)
    ok = (z > 0.4) & (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    d = np.zeros(len(z))
    d[ok] = Z[iy[ok], ix[ok]]
    mn = cv2.erode(np.where(I == 2, Z, 1e6).astype(f32), np.ones((5, 5)))
    mx = cv2.dilate(np.where(I == 2, Z, 0).astype(f32), np.ones((5, 5)))
    dm = np.zeros(len(z))
    dm[ok] = mx[iy[ok], ix[ok]]
    vis = ok & (dm > 0) & (z < dm * (1 + tol) + 0.06)
    p, vis = p.reshape(m, n, 2), vis.reshape(m, n)
    L = {0: layer(), 1: layer(), 2: layer()}
    for k in range(n - 1):
        q = vis[:, k] & vis[:, k + 1]
        for gr in (0, 1, 2):
            s = np.round(p[q & (GRP == gr)][:, k : k + 2] * 16).astype(np.int32)
            (cv2.polylines(L[gr], list(s), False, 255, (2, 1, 1)[gr], cv2.LINE_AA, 4) if len(s) else None)
    return L


def net(f, step=5.0):  # net fixed in the world, drawn on the surface of the computed sea
    Z, I = depth(f)
    eye, A, S, M = seacam.cam(f)
    s = 626 / W
    yy, xx = np.mgrid[0:H, 0:W].astype(f32)
    vx, vy = ((xx + 0.5) * s - 0.5 - 312.5) / 506.6, ((yy + CUT + 0.5) * s - 0.5 - 179.5) / 506.6
    r = [vx * A[0, i] + vy * A[1, i] + A[2, i] for i in range(3)]
    X, Y, hh = [(eye[i] + r[i] * Z).astype(f32) for i in range(3)]
    sea = (np.abs(I - 1) < 0.5) & (Z < 400)
    o = np.zeros((H, W), f32)
    wide = np.zeros((H, W), f32)
    for V in (X, Y):
        dx = np.abs(cv2.Sobel(V, cv2.CV_32F, 1, 0, scale=1 / 8))
        dy = np.abs(cv2.Sobel(V, cv2.CV_32F, 0, 1, scale=1 / 8))
        fw = np.maximum(np.hypot(dx, dy), 1e-4)
        a = np.abs(V / step - np.round(V / step)) * step / fw
        l = np.clip(1.35 - a, 0, 1) * np.clip((step / fw - 4.5) / 8, 0, 1)
        b = np.abs(V / (5 * step) - np.round(V / (5 * step))) * 5 * step / fw
        l2 = np.clip(1.9 - b, 0, 1) * np.clip((5 * step / fw - 5) / 10, 0, 1)
        o = np.maximum(o, l * 0.55)
        wide = np.maximum(wide, l2 * 0.95)
    m = np.maximum(o, wide) * sea
    edge = cv2.erode(sea.astype(np.uint8), np.ones((3, 3)))
    return m * edge * np.clip((260 - Z) / 180, 0.15, 1)


ROW = [
    ("纵摇", lambda f: np.degrees(np.interp(f, QF, MO["pitch"])), "°", 8.0),
    ("横摇", lambda f: np.degrees(np.interp(f, QF, MO["roll"])), "°", 8.0),
    ("升沉", lambda f: np.interp(f, QF, MO["Z"]) - 0.0, "m", 3.2),
]


def curves(im, f, a=1.0, x0=1330, y0=92, w=470, h=58, span=110.0):  # last seconds of the ship's movement
    for i, (n, fn, un, mx) in enumerate(ROW):
        y = y0 + i * h
        fr = np.arange(max(f - span, 0), f + 0.01, 1.0)
        m = layer()
        pline(m, [(x0, y), (x0 + w - 150, y)], 1, v=80)
        im = paint(im, m, (1, 1, 1), a)
        m = layer()
        p = np.stack([x0 + (fr - f + span) / span * (w - 150), y - fn(fr) / mx * h * 0.46], 1)
        pline(m, p, 3)
        im = glow(im, m, GOLD, a, 4.0, 0.35)
        m = layer()
        cv2.circle(m, tuple(int(v * 16) for v in p[-1]), 5 * 16, 255, -1, cv2.LINE_AA, 4)
        im = paint(im, m, (1, 1, 1), a)
        text(im, n, x0 - 18, y + 9, 25, a, 400, anchor="r")
        v = float(fn(f))
        text(im, f"{v:+.1f}", x0 + w - 62, y + 10, 31, a, col=GOLD, face="num", anchor="r")
        text(im, un, x0 + w - 54, y + 10, 25, a * 0.9, 400, face="num" if un == "m" else "cn")
    return im


def frame(t, dark=0.0):  # t = film time; the clip with lines, net, curves
    f = K.solve(t)
    u = t - K.S["solve"]
    fi = int(round(f))
    im = orig(fi)
    la, na = soft((u - 0.35) / 0.5), soft((u - 0.95) / 0.6)
    im = im * (1 - 0.22 * f32(max(la, na)))
    if dark:
        im = mix(im, BACKS, dark)
    if na > 0:
        n = net(fi)
        im = glow(im, n, SEA, float(na) * 0.80, 3.0, 0.25)
    if la > 0:
        L = lines(fi)
        im = paint(im, g(L[0], 5.0), GOLD, 0.5 * la)
        im = paint(im, L[2], GOLD, 0.62 * la)
        im = paint(im, L[1], GOLD, 0.8 * la)
        im = paint(im, L[0], (1.0, 0.87, 0.45), la)
    return im


if __name__ == "__main__":
    for t in map(float, sys.argv[2].split(",")):
        cv2.imwrite(sys.argv[1] % int(round(t * 30)), (np.clip(curves(frame(t), K.solve(t), 1.0), 0, 1)[..., ::-1] * 255).astype(np.uint8), [1, 92])
