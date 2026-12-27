"""Place on the skin of the water for every picture point of the small pictures (long waves only) -> heavy/lab_raw (without drift) and, with 'drift', heavy/lab"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, os, glob, numpy as np, torch

sys.path.insert(0, (PROJ + "src"))
from mesh import *
import OpenEXR

drift = None
if "drift" in sys.argv:
    from wmesh import Drift

    drift = Drift()
S = Sea(626)
for p in sorted(glob.glob((HEAVY + "r_fm/*.exr"))):
    f = int(os.path.basename(p)[:4])
    if any(q.startswith("only=") for q in sys.argv) and not int([q for q in sys.argv if q.startswith("only=")][0][5:].split("-")[0]) <= f <= int(
        [q for q in sys.argv if q.startswith("only=")][0].split("-")[1]
    ):
        continue
    if 450 <= f < 572:
        if drift:
            q = torch.tensor(np.load(f"{HEAVY}lab_raw/{f:04d}.npy").astype(np.float32), device=D)
            drift.frame(f)
            a, b = drift(q[..., 0].reshape(-1), q[..., 1].reshape(-1))
            q[..., 0], q[..., 1] = a.view(q.shape[:2]), b.view(q.shape[:2])
            np.save(f"{HEAVY}lab/{f:04d}.npy", q.cpu().numpy())
        continue
    g = {}
    [g.update({k: v.pixels for k, v in q.channels.items()}) for q in OpenEXR.File(p).parts]
    Z = torch.tensor(g["ViewLayer.Depth.Z"].astype(np.float32), device=D)
    I = torch.tensor(g["ViewLayer.Object Index.X"].astype(np.float32), device=D)
    eye, A, Sh, M = cam(f)
    v, u = torch.meshgrid(torch.arange(360, device=D).float(), torch.arange(626, device=D).float(), indexing="ij")
    d = torch.stack([(u - 312.5) / FPX, (v - 179.5) / FPX, torch.ones_like(u)], -1) @ T_(A)
    W = d * Z[..., None] + T_(eye)
    ok = ((I - 1).abs() < 0.5) & (Z > 0) & (Z < 900)
    X, Y = W[..., 0][ok], W[..., 1][ok]
    L = S.long.at(X, Y, f)
    x, y = X - L[3], Y - L[4]
    o = np.full((360, 626, 3), np.nan, np.float32)
    if drift:
        drift.frame(f)
        x, y = drift(x, y)
    o[ok.cpu().numpy()] = torch.stack([x, y, 0 * x], 1).cpu().numpy()
    np.save(f"{HEAVY}lab{'' if drift else '_raw'}/{f:04d}.npy", o)
print("labels done", "with drift" if drift else "raw", flush=True)
