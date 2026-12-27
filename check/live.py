"""Pictures of the finished pipeline at a third of the size, as they look after soft.py: live.py f0 f1 step tag  or  live.py f,f,f - - tag  -> heavy/look/<tag>/####.npy (626 x 360, BGR uint8)   env DOWN, LOOK ..."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ.setdefault("DOWN", "3")
import sys, numpy as np

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import comp, final, soft
from glass import Glass

fr = (
    [int(q) for q in sys.argv[1].split(",")]
    if "," in sys.argv[1] or sys.argv[2] == "-"
    else list(range(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])))
)
d = f"{HEAVY}look/{sys.argv[4]}"
os.makedirs(d, exist_ok=True)
G = Glass(1920 // int(os.environ["DOWN"]))
n = 0
for f in fr:
    if 572 <= f <= 725 or not all(os.path.exists(f"{HEAVY}r1920/{r}/{f:04d}.exr") for r, _ in final.runs(f)):
        continue
    v = (G.shoot(f, final.scene((HEAVY + "r1920"), f)) * 255).cpu().numpy()[..., ::-1]
    np.save(f"{d}/{f:04d}.npy", soft.picture(v.astype(np.float32), soft.MASS(f)).clip(0, 255).astype(np.uint8))
    n += 1
print("LIVE", n, "pictures in", d)
