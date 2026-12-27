"""Breakdown film, the foam seen from straight above: cover measured in the clip, laid out on the water; computed waves as light and shade; outline of the ship and field of view of the phone.
topview.py outdir f0 n [step]   -> n pictures 1920 x 1080 (png), one per film frame, real speed from clip frame f0"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, numpy as np, torch, cv2

sys.path[:0] = [(PROJ + "breakdown"), (PROJ + "src")]
import wmesh as wm, seacam
from wmesh import FoamMap, Strings, Sea, ship, D

out, f0, n = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
st = int(sys.argv[4]) if len(sys.argv) > 4 else 1
os.makedirs(out, exist_ok=True)
W, H = 1920, 1080
PX = 12.4
S = Sea(626)
S.drift = wm.Drift()
mp = FoamMap((HEAVY + "tex/fm_a.npz"))
sg = Strings()
sx = lambda f: float(np.mean([ship(g)[0][0] for g in range(int(max(f - 45, 0)), int(f) + 46, 5)]))
X0 = 30.0
ss = lambda x: x.clamp(0, 1) ** 2 * (3 - 2 * x.clamp(0, 1))
u, v = torch.meshgrid((torch.arange(W, device=D).float() + 0.5 - W / 2) / PX, (H / 2 - torch.arange(H, device=D).float() - 0.5) / PX, indexing="xy")
u, v = u.reshape(-1), v.reshape(-1)
hull = np.load((HEAVY + "bd/hull_top.npy")) if os.path.exists((HEAVY + "bd/hull_top.npy")) else None
for i in range(0, n, st):
    f = f0 + i * 29.921 / 30
    cx = sx(f) + X0
    Sh, M = ship(f)
    x, y = cx + u, float(Sh[1]) + v
    L = S.long.at(x, y, f)
    fi = int(f)
    S.drift and S.drift.frame(f)
    lx, ly = x - L[3], y - L[4]
    if S.drift:
        lx, ly = S.drift(lx, ly)
    r = mp.at(f, lx, ly)
    C, B, K = r[0], r[1], r[2]
    a = sg.alpha(lx, ly, r[3], torch.full_like(lx, 1 / PX)).clamp(0, 1)
    k = ss((K - 0.05) / 0.5)
    eta = L[0]
    sl = torch.sqrt(1 + L[1] ** 2 + L[2] ** 2)
    lam = ((-L[1] * -0.45 - L[2] * 0.50 + 0.75) / sl).clamp(0, 1.4)
    deep = torch.tensor([0.012, 0.050, 0.066], device=D)
    lit = torch.tensor([0.045, 0.200, 0.225], device=D)
    w = ss((eta + 5.0) / 11.0)[:, None]
    col = (deep * (1 - w) + lit * w) * (0.40 + 0.85 * lam[:, None])
    col = col + (torch.tensor([0.10, 0.36, 0.37], device=D) - col) * (B * 0.55)[:, None].clamp(0, 1)
    col = col * (1 - a[:, None]) + torch.tensor([0.80, 0.84, 0.86], device=D) * (0.62 + 0.42 * lam[:, None]).clamp(0, 1.05) * a[:, None]
    col = col * (0.30 + 0.70 * k[:, None])
    d = torch.sqrt((u / (W / PX / 2)) ** 2 * 0.55 + (v / (H / PX / 2)) ** 2 * 0.55)
    col = col * (1 - 0.35 * ss((d - 0.55) / 0.6))[:, None]
    im = torch.where(col <= 0.0031308, col * 12.92, 1.055 * col.clamp(min=1e-9) ** (1 / 2.4) - 0.055).view(H, W, 3).clamp(0, 1).cpu().numpy()
    cv2.imwrite(f"{out}/{i:04d}.png", (im[..., ::-1] * 255 + 0.5).astype(np.uint8), [16, 3])
    if i == 0:
        print("cx", cx, "ship", Sh, "K", float(k.mean()), flush=True)
    p = lambda q: ((np.asarray(q)[..., 0] - cx) * PX + W / 2, H / 2 - (np.asarray(q)[..., 1] - float(Sh[1])) * PX)
    eye, A, _, _ = seacam.cam(f)
    fw = A[2] / np.linalg.norm(A[2][:2])
    yaw = np.arctan2(fw[1], fw[0])
    h = np.arctan(313 / 506.6)
    rays = [eye[:2] + np.array([np.cos(yaw + q), np.sin(yaw + q)]) * 130 for q in (h, -h)]
    np.savez(
        f"{out}/{i:04d}.npz",
        eye=np.array(p(eye[:2])),
        rays=np.array([p(q) for q in rays]),
        S=np.array(p(Sh[:2])),
        yaw=np.arctan2(M[1, 0], M[0, 0]),
        px=PX,
        f=f,
    )
print("DONE", flush=True)
