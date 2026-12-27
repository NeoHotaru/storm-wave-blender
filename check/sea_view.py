"""Fitted waves drawn through the solved camera beside the original: python sea_view.py name out.jpg f,f,f"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, cv2, numpy as np, torch
from scipy.spatial.transform import Rotation as Ro

D = "cuda"
R = PROJ
FPS = 29.921
z = np.load(R + f"ref/sea_{sys.argv[1]}.npz")
po = np.load(R + "ref/pose.npz")
f = float(po["f"])
C = [312.5, 179.5]
pose = po["pose"]
T = lambda a: torch.tensor(np.asarray(a, np.float32), device=D)
kx, ky, om, a = T(z["kx"]), T(z["ky"]), T(z["om"]), T(z["a"])
f0 = int(z["f0"])
KN = z["KN"]


def bs(q, c):
    x = (q - KN[0]) / 15
    j = np.arange(len(KN))
    d = np.abs(x - j)
    return float((np.where(d < 1, 2 / 3 - d**2 + d**3 / 2, np.where(d < 2, (2 - d) ** 3 / 6, 0)) * c).sum())


def state(q):
    t = (q - f0) / FPS
    yaw, p, r = bs(q, z["yaw"]), np.radians(z["pit"][q]) + z["off"], np.radians(z["rol"][q]) + z["rof"]
    Y = Ro.from_euler("z", yaw).as_matrix()
    cp, sp, cr, sr = np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    return (
        np.array([z["U"][0] * t, z["U"][1] * t, bs(q, z["hv"]) + (z["heave"][q] if "heave" in z.files else 0)]),
        Y @ np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]),
        t,
    )


def wave(x, y, t, der=False):
    ph = x[..., None] * kx + y[..., None] * ky - t * om
    c, s = torch.cos(ph), torch.sin(ph)
    e = (c * a[:, 0] + s * a[:, 1]).sum(-1)
    if not der:
        return e
    g = -s * a[:, 0] + c * a[:, 1]
    return e, (g * kx).sum(-1), (g * ky).sum(-1)


def view(q, sc=1):
    S, M, t = state(q)
    A = Ro.from_rotvec(pose[q, :3]).as_matrix() @ po["M0"]
    eye = T(S + M @ ((po["E0"] + pose[q, 3:]) * (float(z["SC"]) if "SC" in z.files else 1) - z["G"]))
    W, H = 626 // sc, 360 // sc
    yy, xx = torch.meshgrid(torch.arange(H, device=D).float() * sc, torch.arange(W, device=D).float() * sc, indexing="ij")
    d = torch.stack([(xx - C[0]) / f, (yy - C[1]) / f, torch.ones_like(xx)], -1) @ T(A @ M.T)
    d = d / d[..., :2].norm(dim=-1, keepdim=True)
    s = torch.full((H, W), 8.0, device=D)
    hit = torch.zeros_like(s, dtype=torch.bool)
    pv = s.clone()
    for i in range(160):
        h = eye[2] + s * d[..., 2] - wave(eye[0] + s * d[..., 0], eye[1] + s * d[..., 1], t)
        hit |= h < 0
        pv = torch.where(hit, pv, s)
        s = s + torch.where(hit, 0.0, (0.3 * h.clamp(min=0.3) / (0.22 - d[..., 2]).clamp(min=0.1)).clamp(max=12))
        s = s.clamp(max=900)
    lo, hi = pv, s
    for i in range(12):
        m = (lo + hi) / 2
        b = eye[2] + m * d[..., 2] - wave(eye[0] + m * d[..., 0], eye[1] + m * d[..., 1], t) < 0
        hi = torch.where(b, m, hi)
        lo = torch.where(b, lo, m)
    e, gx, gy = wave(eye[0] + hi * d[..., 0], eye[1] + hi * d[..., 1], t, True)
    return hi.cpu().numpy(), (hit & (hi < 880)).cpu().numpy(), e.cpu().numpy(), gx.cpu().numpy(), gy.cpu().numpy(), eye.cpu().numpy()


if __name__ == "__main__":
    O = []
    for q in map(int, sys.argv[3].split(",")):
        s, hit, e, gx, gy, eye = view(q)
        im = cv2.imread(R + f"ref/f/{q + 1:04d}.png")
        sh = np.clip(0.55 - 0.9 * gx, 0, 1)
        col = (
            np.stack([sh * 200 + 30, sh * 170 + 20, sh * 120 + 10], -1) * (1 - np.clip(s / 500, 0, 0.8))[..., None]
            + 200 * np.clip(s / 500, 0, 0.8)[..., None]
        )
        col[~hit] = 225
        lines = (np.abs(((e / 2) % 1) - 0.5) > 0.46) & hit & (s < 250)
        col[lines] = (60, 220, 255)
        j = np.abs(np.diff(s, axis=0)) > 0.12 * s[1:]
        o = im.copy()
        o[1:][j] = (0, 0, 255)
        col[1:][j] = (0, 0, 255)
        [cv2.putText(x, f"{q}", (8, 20), 0, 0.6, (0, 0, 255), 2) for x in (o, col)]
        O.append(np.hstack([o, col.clip(0, 255).astype(np.uint8)]))
        print(q, "eye above still water", eye[2].round(1), "ship speed", z["U"].round(2))
    n = 2
    O += [O[0] * 0] * (-len(O) % n)
    cv2.imwrite(sys.argv[2], np.vstack([np.hstack(O[i : i + n]) for i in range(0, len(O), n)]), [1, 90])
