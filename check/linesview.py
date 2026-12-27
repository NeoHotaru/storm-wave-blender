"""The mask of the crest lines alone: linesview.py f,f out.jpg"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import comp, final, sealook as SL

L = []
for f in [int(q) for q in sys.argv[1].split(",")]:
    n = final.runs(f)[-1][0]
    comp.scene(f"{HEAVY}r1920/{n}", "x", f)
    m = SL.crests.last.clamp(0, 1).cpu().numpy()
    L.append(cv2.resize((m * 255).astype(np.uint8), (939, 540), interpolation=cv2.INTER_AREA))
cv2.imwrite(sys.argv[2], np.hstack(L), [1, 90])
