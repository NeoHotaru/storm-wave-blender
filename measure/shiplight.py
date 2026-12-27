"""Light on the ship in the second half measured again after the phone direction was corrected: gun deck, box and gun of the clip against mine (pictures of live.py) -> factor "ship" in ref/seacol.json. shiplight.py tag f0 f1 [write]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, os, glob, json, cv2, numpy as np, OpenEXR
from multiprocessing import Pool

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import yuv

lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
FN = "ref/seacol.json"


def one(q):
    f, fn = q
    C = {
        k: v.pixels[::3, ::3].astype(np.float32)
        for p in OpenEXR.File(f"{HEAVY}r1920/{"e1" if f < 1048 else "e"}/{f:04d}.exr", separate_channels=True).parts
        for k, v in p.channels.items()
        if "Index" in k or "Depth" in k or k.endswith("wa.X")
    }
    I, Z = C["ViewLayer.Object Index.X"], C["ViewLayer.Depth.Z"]
    m = ((np.abs(I - 2) < 0.5) & (Z < 13.0) & (C.get("ViewLayer.wa.X", 0 * Z) < 0.2)).astype(np.uint8)
    m = cv2.erode(cv2.resize(m, (626, 368), interpolation=cv2.INTER_NEAREST)[:360], np.ones((7, 7))) > 0
    m[:60] = False
    m[:, 600:] = False
    o, v = yuv.Reader("ref/orig.mp4")(f)[:360, :626, ::-1], np.load(fn)[..., ::-1]
    b = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), 3)
    o, v = b(o), b(v)
    Y = o @ np.array([0.299, 0.587, 0.114], np.float32)
    m &= Y < np.percentile(Y[m], 85) if m.sum() > 900 else False
    return f, int(m.sum()), (np.median(lin(o[m] / 255), 0) / np.median(lin(v[m] / 255), 0)) if m.sum() > 700 else np.ones(3)


if __name__ == "__main__":
    t, f0, f1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    J = [(int(os.path.basename(p)[:4]), p) for p in sorted(glob.glob(f"{HEAVY}look/{t}/*.npy")) if f0 <= int(os.path.basename(p)[:4]) <= f1]
    with Pool(6) as P:
        R = [r for r in P.map(one, J) if r[1] > 700]
    f = np.array([r[0] for r in R], float)
    r = np.log(np.array([r[2] for r in R]))
    s = np.array([(np.exp(-0.5 * ((f - a) / 6.0) ** 2)[:, None] * r).sum(0) / np.exp(-0.5 * ((f - a) / 6.0) ** 2).sum() for a in f])
    d = json.load(open(FN))
    sh = d["ship"]
    g = np.array([q[0] for q in sh], float)
    c = np.array([q[1] for q in sh])
    old = np.stack([np.interp(f, g, c[:, i]) for i in range(3)], 1)
    new = np.clip(old * np.exp(s), 0.42, 1.4)
    print("|log ratio| before", np.abs(r).mean(0).round(3), "after smoothing left", np.abs(r - s).mean(0).round(3))
    [
        print(int(f[i]), "left over", np.exp(r[i]).round(2), "factor", old[i].round(2), "->", new[i].round(2))
        for i in range(0, len(f), max(1, len(f) // 24))
    ]
    if "write" in sys.argv:
        d["ship"] = sorted(
            [q for q in sh if not f0 - 4 <= q[0] <= f1 + 4] + [[int(a), n.round(3).tolist()] for a, n in zip(f, new)], key=lambda q: q[0]
        )
        json.dump(d, open(FN, "w"))
        print("written")
