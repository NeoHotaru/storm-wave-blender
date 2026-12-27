"""How the foam of the original drifts over my water: points on the sea are followed from one slice (8 frames) to the next in the original, their place on my water is read off lab/####.npy at both ends. The smooth remainder is a drift of the whole skin of the water (short waves, foam, threads).
python fm_drift.py  -> heavy/tex/drift.npz: J, U (slice, 2, nx, ny) with place on the skin = label + U; U = 0 from slice 512 on (great wave) and at 1296
"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os, sys, numpy as np, cv2

sys.path.insert(0, (PROJ + "src"))
import seamask, spraymask

R = PROJ
LAB = HEAVY + "lab_raw"
h, x0, y0, NX, NY = 3.0, -40.0, -190.0, 150, 124
bad = lambda f: any(a <= f <= b for a, b in ((68, 73), (88, 93), (218, 223), (238, 243), (343, 348), (362, 366), (514, 800), (879, 984)))
gray = {}


def im(f):
    if f not in gray:
        g = cv2.imread(R + f"ref/f/{f+1:04d}.png", 0)
        gray[f] = cv2.createCLAHE(3.0, (6, 4)).apply(g)
    return gray[f]


dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
dis.setUseSpatialPropagation(True)
FL = {}


def flow(a, b):
    if (a, b) not in FL:
        FL[a, b] = dis.calc(im(a), im(b), None)
    return FL[a, b]


def lab(f):
    q = np.load(f"{LAB}/{f:04d}.npy").astype(np.float32)
    p = (q.shape[1] - 626) // 2
    return q[p : p + 360, p : p + 626]


def smp(a, p):
    return cv2.remap(
        a.astype(np.float32),
        p[:, 0].astype(np.float32).reshape(-1, 1),
        p[:, 1].astype(np.float32).reshape(-1, 1),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).reshape(len(p), -1)


def follow(p, f, g):
    s = 1 if g > f else -1
    [p := p + smp(flow(k, k + s), p) for k in range(f, g, s)]
    return p


def ok_mask(f):
    L = lab(f)
    m = ~seamask.mask(f, 7) & np.isfinite(L[..., 0])
    m[:4] = m[-4:] = False
    m[:, :4] = m[:, -4:] = False
    m &= ~spraymask.mask(f)
    return m, L


def pair(f, g):  # drift between two slices as a smooth field (m), and how much was seen
    ma, La = ok_mask(f)
    mb, Lb = ok_mask(g)
    yy, xx = np.mgrid[6:354:4, 6:620:4]
    p = np.stack([xx.ravel(), yy.ravel()], 1).astype(np.float32)
    t = im(f).astype(np.float32)
    tx = cv2.GaussianBlur((t - cv2.GaussianBlur(t, (0, 0), 4)) ** 2, (0, 0), 3)
    p = p[ma[p[:, 1].astype(int), p[:, 0].astype(int)]]
    q = follow(p, f, g)
    r = follow(q, g, f)
    k = (np.abs(r - p).max(1) < 2.0) & (q[:, 0] > 5) & (q[:, 0] < 620) & (q[:, 1] > 5) & (q[:, 1] < 354)
    p, q = p[k], q[k]
    k = mb[np.clip(q[:, 1].round().astype(int), 0, 359), np.clip(q[:, 0].round().astype(int), 0, 625)]
    p, q = p[k], q[k]
    A, B = smp(La[..., :2], p), smp(Lb[..., :2], q)
    w = smp(tx, p)[:, 0]
    w = np.clip(w / 60, 0, 1)
    gy = np.abs(np.gradient(La[..., 0], axis=0)) + np.abs(np.gradient(La[..., 1], axis=0))
    fp = smp(gy, p)[:, 0]
    k = np.isfinite(A).all(1) & np.isfinite(B).all(1) & np.isfinite(fp) & (fp < 2.5)
    s, A, w = (B - A)[k], A[k], (w / (0.12 + fp) ** 1)[k]
    k = np.abs(s).max(1) < 14
    s, A, w = s[k], A[k], w[k]
    if len(s) < 60:
        return None
    o = np.argsort(s, 0)
    med = np.array([s[o[:, i], i][np.searchsorted(np.cumsum(w[o[:, i]]), w.sum() / 2)] for i in (0, 1)])
    mad = np.median(np.abs(s - med), 0) + 0.15
    c = np.exp(-0.5 * (((s - med) / (3.5 * mad)) ** 2).sum(1))
    w = w * c

    def field(s, w):
        N = np.zeros((3, NX, NY), np.float32)
        i, j = ((A[:, 0] - x0) / h).astype(int), ((A[:, 1] - y0) / h).astype(int)
        k = (i >= 0) & (i < NX) & (j >= 0) & (j < NY)
        [np.add.at(N[a], (i[k], j[k]), v[k]) for a, v in enumerate((s[:, 0] * w, s[:, 1] * w, w))]
        F = np.zeros((2, NX, NY))
        C = np.zeros((NX, NY))
        for sg, th in ((2.2, 3.0), (4.5, 2.0), (10.0, 1.0)):
            G = [cv2.GaussianBlur(a, (0, 0), sg) for a in N]
            a = np.clip(G[2] / (th * 0.02 * np.percentile(w, 60) * 30 / sg + 1e-6), 0, 1)
            F += (1 - C) * a * np.stack([G[0], G[1]]) / np.maximum(G[2], 1e-6)
            C = C + (1 - C) * a
        return F + (1 - C) * med[:, None, None]

    F = field(s, w)
    e = s - np.stack(
        [F[a][np.clip(((A[:, 0] - x0) / h).astype(int), 0, NX - 1), np.clip(((A[:, 1] - y0) / h).astype(int), 0, NY - 1)] for a in (0, 1)], 1
    )
    md = np.median(np.abs(e), 0) + 0.1
    w2 = w * np.exp(-0.5 * ((e / (3 * md)) ** 2).sum(1))
    F = field(s, w2)
    return F, len(s), med, md


def seq(J, f_min=1300):  # chain of slices, fields for the gaps from their neighbours
    S = [None] * (len(J) - 1)
    for i in range(len(J) - 1):
        a, b = J[i], J[i + 1]
        if b - a > 8 or any(bad(k) for k in range(a, b + 1)):
            continue
        S[i] = pair(a, b)
        if S[i] and f_min and S[i][1] < f_min:
            print(f"{a}>{b} only {S[i][1]} points, taken from its neighbours", end=" | ")
            S[i] = None
        if S[i]:
            print(f"{a}>{b} points {S[i][1]} drift m {S[i][2].round(2)} left {S[i][3].round(2)}", end=" | ", flush=True)
    print()
    kn = [i for i in range(len(S)) if S[i]]
    o = []
    for i in range(len(S)):
        t = J[i] + (J[i + 1] - J[i]) / 2
        T = [J[k] + 4 for k in kn]
        a = np.interp(t, T, range(len(kn)))
        l = int(a)
        u = a - l
        f0 = S[kn[l]][0]
        f1 = S[kn[min(l + 1, len(kn) - 1)]][0]
        o.append((f0 * (1 - u) + f1 * u) * (J[i + 1] - J[i]) / 8 if not S[i] else S[i][0])
    o = [(o[max(i - 1, 0)] + 2 * o[i] + o[min(i + 1, len(o) - 1)]) / 4 if J[i + 1] - J[i] == 8 else o[i] for i in range(len(o))]
    return o


def shift(U, s):  # U seen from the slice before: U(L + s) + s
    X, Y = np.meshgrid(np.arange(NX, dtype=np.float32), np.arange(NY, dtype=np.float32), indexing="ij")
    m = lambda a: cv2.remap(
        a.astype(np.float32), (Y + s[1] / h).astype(np.float32), (X + s[0] / h).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return np.stack([m(U[0]), m(U[1])]) + s


if __name__ == "__main__":
    out = {}
    for J, last in (
        ([f for f in range(0, 513, 8) if not bad(f)], 0.0),
        ([f for f in range(984 + 8, 1297, 8)], 0.0),
        ([f for f in range(808, 873, 8)], None),
    ):
        s = seq(J, 1300 if last is not None else 0)
        U = np.zeros((2, NX, NY)) if last is not None else out[992].copy()
        out[J[-1]] = U
        late = J[-1] > 600
        M_, V_ = U.mean((1, 2), keepdims=True), U - U.mean((1, 2), keepdims=True)
        for i in range(
            len(J) - 2, -1, -1
        ):  # the common part adds up, the part that differs from place to place is let go again over a few slices: the skin must not be drawn out
            m = np.median(s[i][:, 14:50, 45:81].reshape(2, -1), 1)[:, None, None]
            v = np.stack([cv2.GaussianBlur((s[i] - m)[a].astype(np.float32), (0, 0), 2.0 if late else 5.0) for a in (0, 1)]) * (1.0 if late else 0.6)
            V_ = shift(V_ * (0.80 if late else 0.7), s[i]) - s[i] + v
            M_ = M_ + m
            out[J[i]] = M_ + V_
    if "keep" in sys.argv:
        q = np.load((HEAVY + "tex/drift.npz"))
        print("largest change of the kept slices", max(float(np.abs(out[int(k)] - u).max()) for k, u in zip(q["J"], q["U"]) if 1048 <= k))
        out.update({int(k): u.astype(np.float64) for k, u in zip(q["J"], q["U"]) if k >= 1040 or k <= 512})  # run e1: only 808-1032 new
    K = sorted(out)
    V = np.stack([out[k] for k in K]).astype(np.float32)
    np.savez_compressed((HEAVY + "tex/drift.npz"), J=np.array(K), U=V, x0=x0, y0=y0, h=h)
    print(
        "saved",
        V.shape,
        "largest stretch per slice",
        [
            round(float(max(np.abs(np.gradient(V[i, a], h, axis=x))[8:70, 35:90].max() for a in (0, 1) for x in (0, 1))), 2)
            for i in range(0, len(V), 6)
        ],
    )
    q = [(k, out[k][:, 20:45, 50:76].mean((1, 2)).round(1).tolist(), out[k][:, 20:45, 50:76].std((1, 2)).round(1).tolist()) for k in K]
    print("U in front of the ship:", q[::4])
