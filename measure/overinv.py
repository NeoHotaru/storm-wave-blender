"""What a plain bright scene behind the window becomes in the final picture (window, light, phone), frame by frame: table to go back from a colour seen in the clip to the light in the scene. -> ref/overinv.npz"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["DOWN"] = "3"
import sys, numpy as np, torch

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
from glass import Glass

W = 640
G = Glass(W)
L = np.array([0.01, 0.03, 0.06, 0.11, 0.18, 0.28, 0.40, 0.54, 0.70, 0.90])
F = np.arange(518, 566)
T = np.zeros((len(F), len(L), 3), np.float32)
hist = None
for i, f in enumerate(F):
    for j, l in enumerate(L):
        im = torch.full((G.H, G.W, 3), float(l), device="cuda")
        o = G.shoot(int(f), im, 1.0, 0.0)
        o = o if o.ndim == 3 else o[0]
        T[i, j] = (o * 255).reshape(-1, 3).median(0).values.cpu().numpy()
np.savez("ref/overinv.npz", F=F, L=L, T=T)
np.set_printoptions(linewidth=200, suppress=True)
for f in (520, 530, 545, 552, 558, 563):
    print(f, T[f - 518, :, 1].round(0))
