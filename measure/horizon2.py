"""Far horizon in every frame. The haze over the sea is darker towards the horizon and looks the same at every bearing: brightness = f(distance to the horizon line). f is found together with the line (slope b, height c at the middle column) of each frame; waves, foam, drops are outliers. -> ref/horizon.npz
python horizon2.py"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, cv2, numpy as np, torch

sys.path.insert(0, (PROJ + "src"))
from track import im, R, N

D = "cuda"
Y = np.load(R + "ref/skyline_raw.npy")
F = np.array([f for f in range(N) if f < 536 or f >= 786])
I = torch.stack([torch.tensor(cv2.GaussianBlur(im(f), (0, 0), 1.0).astype(np.float32) @ np.array([0.114, 0.587, 0.299], np.float32)) for f in F]).to(
    D
)[
    :, None
]  # n 1 360 626
n = len(F)
xs = torch.arange(6, 620, 6.0, device=D)
d = torch.arange(-46, 22, 1.0, device=D)
xm = 313.0
b0, c0 = [], []
for f in F:
    y = Y[f]
    x = np.arange(626)
    ok = np.isfinite(y) & (y < 200) & (y > 7)
    if ok.sum() < 80:
        b0.append(0.03)
        c0.append(60.0)
        continue
    p = np.polyfit(x[ok] - xm, y[ok], 1)
    for _ in range(6):
        r = y - np.polyval(p, x - xm)
        k = ok & (np.abs(r) < max(3.0, 1.5 * np.median(np.abs(r[ok]))))
        p = np.polyfit(x[k] - xm, y[k], 1)
    b0.append(p[0])
    c0.append(p[1])
b = torch.tensor(b0, device=D, dtype=torch.float32, requires_grad=True)
c = torch.tensor(c0, device=D, dtype=torch.float32, requires_grad=True)
prof = torch.linspace(1.0, 0.82, len(d), device=D).requires_grad_(True)
gx = torch.zeros(n, 3, device=D, requires_grad=True)
vig = torch.zeros(len(xs), device=D, requires_grad=True)
opt = torch.optim.Adam(
    [dict(params=[b], lr=0.002), dict(params=[c], lr=0.5), dict(params=[prof], lr=0.006), dict(params=[gx], lr=0.004), dict(params=[vig], lr=0.002)]
)
top = I[:, 0, 3:14].median(1)[0].median(1)[0]  # sky at the upper edge
for it in range(1500):
    if it in (700, 1200):
        [g.update(lr=g["lr"] * 0.3) for g in opt.param_groups]
    y = c[:, None, None] + b[:, None, None] * (xs - xm)[None, None] + d[None, :, None]
    g = torch.stack([(xs[None, None].expand_as(y) + 0.5) / 313 - 1, (y + 0.5) / 180 - 1], -1)
    S = torch.nn.functional.grid_sample(I, g, align_corners=False)[:, 0] / top[:, None, None]
    inside = (y > 3) & (y < 356)
    u = ((xs - xm) / 313)[None, None]
    m = prof[None, :, None] * (1 + gx[:, 0, None, None] + gx[:, 1, None, None] * u) + vig[None, None]
    r = S - m
    s = 0.012 if it > 500 else 0.03
    w = 1.0 + 1.5 * ((d > -25) & (d < 14)).float()[None, :, None]
    L = (w * inside * s * s * (1 - torch.exp(-r * r / (2 * s * s)))).sum() / inside.sum() * 1e4
    L = L + 0.02 * ((prof[2:] - 2 * prof[1:-1] + prof[:-2]) ** 2).sum() * 1e2 + (vig**2).mean() + (gx**2).mean() * 0.1
    opt.zero_grad()
    L.backward()
    opt.step()
    if it % 300 == 0:
        print(it, round(float(L), 4), flush=True)
r = (S - m).detach()
good = ((r.abs() < 0.02) & inside).float().sum((1, 2)) / inside.float().sum((1, 2))
p = prof.detach().cpu().numpy()
i = int(np.argmin(np.gradient(p)))
print("profile", p[::6].round(3), "steepest at d =", float(d[i]))
np.savez(R + "ref/horizon.npz", f=F, b=b.detach().cpu(), c=c.detach().cpu(), good=good.cpu(), prof=p, d=d.cpu())
print("share of explained points", good.cpu().numpy()[::60].round(2))
