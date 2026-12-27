"""Light on water, ship and sky against the original, measured on sample pictures and written as a table over the film: python seacal.py [passes=2] [show]   (pictures: heavy/r_l = whole film, r_h3 = great wave)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["DOWN"] = "2"
os.environ["NOWHITE"] = "1"
import sys, glob, json, cv2, numpy as np, torch

sys.path.insert(0, (PROJ + "src"))
import comp, seamask
from glass import Glass

FN = PROJ + "ref/seacol.json"
opt = dict(x.split("=") for x in sys.argv[1:] if "=" in x)
lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
Y = lambda a: a @ [0.2126, 0.7152, 0.0722]
run = lambda f: "a" if f < 334 else "b" if f < 395 else "c" if f < 450 else "d2" if f < 572 else "e1" if f < 1048 else "e"
P = {int(os.path.basename(q)[:4]): q for q in glob.glob((HEAVY + "r_l/*.exr"))}
P = {f: q for f, q in P.items() if 875 < f < 986 or f in (20, 785, 800)}
P.update({int(os.path.basename(q)[:4]): q for q in glob.glob((HEAVY + "r_h3/*.exr")) if int(os.path.basename(q)[:4]) > 512})
P.update({int(os.path.basename(q)[:4]): q for q in glob.glob((HEAVY + "r_fm/*.exr"))})
FR = sorted(f for f in P if not (735 <= f <= 798 or 879 < f < 984 or f in (542, 539, 537)))
G = None
LIM = dict(near=(0.35, 1.6), mid=(0.4, 1.7), far=(0.6, 1.35), ship=(0.72, 1.2), sky=(0.85, 1.2), foam=(0.62, 1.3))
FM = {n: np.load(f"{HEAVY}tex/fm_{n}.npz") for n in "ab"}
FM = {n: {k: z[k] for k in z.files} for n, z in FM.items()}


def maps(f):
    fn = f"{HEAVY}lab/{f:04d}.npy"
    z = FM["a" if f < 760 else "b"]
    j = np.where(z["J"] == f)[0]
    if not len(j) or not os.path.exists(fn):
        return None
    q = np.load(fn).astype(np.float32)
    p, r = (q.shape[1] - 626) // 2, (q.shape[0] - 360) // 2
    q = np.nan_to_num(q[r : r + 360, p : p + 626], nan=-999)
    h = float(z["h"])
    i, k = ((q[..., 0] - float(z["x0"])) / h).astype(int), ((q[..., 1] - float(z["y0"])) / h).astype(int)
    ok = (i >= 0) & (k >= 0) & (i < z["C"].shape[1]) & (k < z["C"].shape[2])
    i, k = i * ok, k * ok
    return ok & (z["C"][j[0]][i, k] < 16) & (z["B"][j[0]][i, k] < 34)


for ps in range(int(opt.get("passes", 2))):
    comp._c.clear()
    old = json.load(open(FN)) if os.path.exists(FN) else {}
    new = {n: [] for n in LIM}
    import time

    t0 = time.time()
    for f in FR:
        if f == FR[8]:
            print("8 pictures in", round(time.time() - t0, 1), "s", flush=True)
        comp.DOWN = 1 if "r_fm" in P[f] else 2
        im = comp.scene(os.path.dirname(P[f]), f"{HEAVY}full/{run(f)}", f)
        G = G or Glass(im.shape[1])
        G.bare = True
        v = cv2.resize(G.shoot(f, im).cpu().numpy(), (626, 360), interpolation=cv2.INTER_AREA)
        o = cv2.imread(f"{PROJ}ref/f/{f+1:04d}.png")[..., ::-1].astype(np.float32) / 255
        C, Z, I = comp.load(P[f])
        small = lambda a: cv2.resize(a.cpu().numpy(), (626, 360), interpolation=cv2.INTER_NEAREST)
        I, Z, w = small(I), small(Z), small(comp.load.w)
        al = small(C[..., 3])
        b = lambda a: cv2.GaussianBlur(a, (0, 0), 3)
        ov, vv = b(o), b(v)
        sea = np.abs(I - 1) < 0.5
        deck = seamask.mask(f, 3)
        quiet = (Y(ov) < 0.50) & (cv2.GaussianBlur(w, (0, 0), 3) < 0.30)
        yy, xx = np.mgrid[0:360, 0:626]
        fr = (xx > 6) & (xx < 590)
        clear = maps(f) if "r_fm" in P[f] else None
        for n, m in (
            ("near", sea & quiet & (Z < 38)),
            ("mid", sea & quiet & (Z > 44) & (Z < 120)),
            ("far", sea & (Y(ov) < 0.74) & (w < 0.3) & (Z > 150) & (Z < 700)),
            (
                "foam",
                sea & (cv2.GaussianBlur(w, (0, 0), 3) > 0.86) & (Y(ov) > 0.55 * np.quantile(Y(ov), 0.98)) & (Z > 3) & (Z < 140) & ~((yy > 0) & deck),
            ),
            ("ship", (np.abs(I - 2) < 0.5) & (Y(ov) < 0.62) & (yy > 60)),
            ("sky", (al < 0.02) & (yy < 60) & (Y(ov) > 0.55)),
        ):
            m = m & fr
            if n in ("near", "mid", "far") and clear is not None and (m & clear).sum() > 900:
                m = m & clear  # the water itself, away from foam and bubbles
            if m.sum() < 500:
                continue
            r = np.median(lin(ov[m]), 0) / np.median(lin(vv[m]), 0)
            q = (
                np.array([np.interp(f, *(lambda t: ([e[0] for e in t], [e[1][i] for e in t]))(old[n])) for i in range(3)])
                if n in old and old[n]
                else np.ones(3)
            )
            new[n].append((f, np.clip(q * r**0.9, *LIM[n]).round(3).tolist(), r.round(2).tolist()))
    for n in new:  # neighbours pull single odd values towards them
        a = np.array([q[0] for q in new[n]], float)
        b_ = np.log(np.array([q[1] for q in new[n]]))
        if len(a) < 2:
            continue
        W = np.exp(-0.5 * ((a[:, None] - a[None]) / float(opt.get("sm", 9))) ** 2)
        W /= W.sum(1, keepdims=True)
        s = np.exp(W @ b_)
        print(ps, n, "mean |log ratio|", np.abs(np.log(np.array([q[2] for q in new[n]]))).mean(0).round(3), flush=True)
        new[n] = [(int(f), q.round(3).tolist(), r[2]) for f, q, r in zip(a, s, new[n])]
    json.dump({n: [q[:2] for q in v] for n, v in new.items()}, open(FN, "w"))
if "show" in sys.argv:
    for n in new:
        print(n, " ".join(f"{q[0]}:{q[1]}/{q[2]}" for q in new[n]))
