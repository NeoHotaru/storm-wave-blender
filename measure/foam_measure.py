"""Where foam and bubbly (green) water stand in the original, as maps on the water itself (label coordinates that ride with the waves). python foam_measure.py f0 f1 step name -> heavy/tex/fm_<name>.npz: slices every 8 frames: foam C, green B (uint8), known K"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, time, numpy as np, cv2

sys.path.insert(0, (PROJ + "src"))
from mesh import *
import seamask

lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
HZ = torch.tensor([0.599, 0.674, 0.736], device=D)
LH, D0 = 222.0, 64.4
GAIN = np.array(
    [
        (0, 1, 1, 1),
        (560, 1, 1, 1),
        (725, 0.50, 0.61, 0.71),
        (930, 0.53, 0.63, 0.72),
        (975, 0.60, 0.69, 0.76),
        (1030, 0.72, 0.78, 0.83),
        (1100, 0.82, 0.85, 0.88),
        (1301, 0.84, 0.87, 0.89),
    ],
    float,
)  # haze and light as fitted (gradefit2.py, glass.py)
H = 0.3
X0, Y0, NX, NY = -40.0, -190.0, 1500, 1240  # label grid: x forward -40..410, y -190..182


def bad(f):
    return any(a <= f <= b for a, b in ((68, 73), (88, 93), (218, 223), (238, 243), (343, 348), (362, 366), (513, 784), (879, 976)))


def blur(a, k):
    return cv2.GaussianBlur(a, (0, 0), k)


def alpha(f, dist):  # share of foam and green per picture point; dist (H, W) torch, 0 = sky
    im = cv2.imread(f"{PROJ}ref/f/{f+1:04d}.png")[..., ::-1].astype(np.float32) / 255
    c = torch.tensor((lin(im) / np.array([np.interp(f, GAIN[:, 0], GAIN[:, i]) for i in (1, 2, 3)])).astype(np.float32), device=D)
    T = torch.exp(-(dist - D0).clamp(min=0) / LH)[..., None]
    c = (c - HZ * (1 - T)) / T
    c = c.cpu().numpy()
    r = np.clip(c[..., 0], 0, 1.2)
    sea = (dist > 0).cpu().numpy()
    lo = cv2.erode(np.where(sea, blur(r, 0.8), 9.0).astype(np.float32), np.ones((13, 25), np.uint8))
    lo = np.minimum(lo, 0.30)
    lo = blur(np.where(lo > 5, 0.1, lo).astype(np.float32), 7)
    fo = np.clip((r - lo - 0.035) / (0.66 - lo - 0.035), 0, 1.05)
    w = np.exp(-((fo / 0.12) ** 2)) + 1e-3
    g = [blur(c[..., i] * w, 2.0) / blur(w, 2.0) for i in range(3)]
    gr = np.clip(((g[1] - g[0]) - 0.52 * (g[2] - g[0])) / 0.055, 0, 1.2)
    return fo, gr


SPL = [
    (62, 96, 90, 225, 330, 360),
    (152, 178, 120, 150, 300, 330),
    (196, 242, 60, 200, 330, 360),
    (364, 402, 60, 235, 260, 360),
    (398, 446, 0, 150, 330, 360),
    (508, 575, 0, 215, 330, 360),
    (846, 880, 100, 90, 330, 360),
    (1178, 1262, 300, 60, 626, 330),
    (1244, 1300, 0, 120, 330, 360),
]  # spray in front of the water: frames, x0 y0 x1 y1
if __name__ == "__main__":
    f0, f1, st, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    S = Sea(626)
    S.pad = 0
    gx = X0 + H * (torch.arange(NX, device=D) + 0.5)
    gy = Y0 + H * (torch.arange(NY, device=D) + 0.5)
    LX, LY = [a.reshape(-1).float() for a in torch.meshgrid(gx, gy, indexing="ij")]
    J = np.arange(f0 // 8, f1 // 8 + 1)
    acc = torch.zeros(len(J), 3, NX * NY, device=D, dtype=torch.float16 if False else torch.float32)
    hz = np.load((PROJ + "ref/horizon.npz"))
    HC = {int(a): (b, c) for a, b, c in zip(hz["f"], hz["b"], hz["c"])}
    ed = np.load((PROJ + "ref/edge.npz"))
    EC = {int(a): (b, c) for a, b, c in zip(ed["f"], ed["b"], ed["c"]) if np.isfinite(c)}
    t0 = time.time()
    for f in range(f0, f1 + 1, st):
        if bad(f):
            continue
        eye, A, d, W, Hh, k = S.rays(f)
        v = d.reshape(-1, 3)
        t, hit, dx, dy, maps = S.hit(f, v, eye)
        vd = v / v.norm(dim=1, keepdim=True)
        dist = torch.where(hit, t / vd[:, :2].norm(dim=1), 0 * t).view(Hh, W)
        fo, gr = alpha(f, dist)
        m = seamask.mask(f, 5)
        for a, b, x0, y0, x1, y1 in SPL:
            if a <= f <= b:
                m[y0:y1, x0:x1] = True
        hb, hc = HC.get(f, (0.0, 20.0))
        eb, ec = EC.get(f, (hb, hc + 34))
        vv, uu = np.mgrid[0:Hh, 0:W]
        m = m | (vv < np.maximum(ec + eb * (uu - 313) + 5, hc + 26 + hb * (uu - 313))) | (dist.cpu().numpy() > 210)
        q8 = cv2.imread(f"{PROJ}ref/f/{f+1:04d}.png")
        dk = cv2.dilate((q8.max(2) < 42).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0 if 465 < f < 560 else np.zeros(m.shape, bool)
        m = m | dk
        ok = torch.tensor((~m).astype(np.float32), device=D)
        F_ = torch.tensor(np.stack([fo, gr]), device=D).float()
        E = T_(eye)
        near = torch.where((LX - E[0] > -60) & (LX - E[0] < 420) & ((LY - E[1]).abs() < 40 + 1.0 * (LX - E[0]).clamp(min=0)))[0]
        lx, ly = LX[near], LY[near]
        x, y = lx.clone(), ly.clone()
        m0, o0, m1, o1 = maps

        def at(x, y):
            n = ((x - o0[0]) > 1) & ((x - o0[0]) < 422) & ((y - o0[1]) > 1) & ((y - o0[1]) < 438)
            q = lookup(m1, o1, 1.6, x, y)
            q0 = lookup(m0, o0, 0.4, x, y)
            return torch.where(n, q0, q)

        for _ in range(4):
            q = at(x, y)
            x, y = lx + q[3], ly + q[4]
        q = at(x, y)
        P = torch.stack([x, y, q[0]], 1) - E
        p = P @ T_(A).T
        z = p[:, 2]
        u, w = p[:, 0] / z.clamp(min=0.1) * FPX + 312.5, p[:, 1] / z.clamp(min=0.1) * FPX + 179.5
        r = P.norm(dim=1)
        inside = (z > 1) & (u > 2) & (u < W - 3) & (w > 2) & (w < Hh - 3)
        g = torch.stack([(u + 0.5) / W * 2 - 1, (w + 0.5) / Hh * 2 - 1], -1)[None, None]
        dm = TF.grid_sample(dist[None, None], g, mode="nearest", align_corners=False)[0, 0, 0]
        o = TF.grid_sample(ok[None, None], g, mode="bilinear", align_corners=False)[0, 0, 0]
        nrm = torch.stack([-q[1], -q[2], torch.ones_like(x)], 1)
        ci = (-(nrm * P).sum(1) / r / nrm.norm(dim=1)).clamp(0, 1)
        vis = (inside & ((dm - r).abs() < 0.02 * r + 0.7)).float() * o * (ci * 12).clamp(0, 1)
        s = TF.grid_sample(F_[None], g, mode="bilinear", align_corners=False)[0, :, 0]
        i = torch.where(vis > 0.02)[0]
        ii = near[i]
        vi = vis[i]
        for j in range(len(J)):
            h = 1 - abs(J[j] * 8 - f) / 10.0
            if h > 0:
                acc[j, 0].index_add_(0, ii, s[0, i] * vi * h)
                acc[j, 1].index_add_(0, ii, s[1, i] * vi * h)
                acc[j, 2].index_add_(0, ii, vi * h)
        if f % 40 == 0:
            print(
                f,
                "seen cells k",
                len(i) // 1000,
                "mean foam",
                round(float((s[0, i] * vi).sum() / vi.sum()), 3),
                "green",
                round(float((s[1, i] * vi).sum() / vi.sum()), 3),
                round(time.time() - t0, 1),
                "s",
                flush=True,
            )
    acc = acc.cpu()
    dec = 0.55
    fw = acc.clone()
    bw = acc.clone()  # carry what was seen to earlier and later slices with small weight
    for j in range(1, len(J)):
        fw[j] += dec * 0.25 * fw[j - 1]
    for j in range(len(J) - 2, -1, -1):
        bw[j] += dec * 0.25 * bw[j + 1]
    a = fw + bw - acc
    d = a[:, 2].clamp(min=1e-9)
    C = (a[:, 0] / d).clamp(0, 1)
    B = (a[:, 1] / d).clamp(0, 1)
    K = (a[:, 2] / 0.05).clamp(0, 1)
    q8 = lambda t: (t.view(len(J), NX, NY).numpy() * 255).astype(np.uint8)
    np.savez_compressed(f"{HEAVY}tex/fm_{name}.npz", C=q8(C), B=q8(B), K=q8(K), J=J * 8, x0=X0, y0=Y0, h=H)
    print("saved", round(time.time() - t0, 1), "s")
    for j in (len(J) // 4, len(J) // 2, 3 * len(J) // 4):
        im = np.stack([q8(B)[j], q8(C)[j], q8(K)[j] // 3], -1)
        cv2.imwrite(f"{PROJ}qa/fm_{name}_{J[j]*8}.jpg", im[::-1, ::-1][-1000:, 200:1040])
