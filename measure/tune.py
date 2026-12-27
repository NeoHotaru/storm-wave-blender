"""Search of the giant wave: crest line in the picture and moment of the hit. python tune.py n seed  (results are added to ref/tune.jsonl)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, json, time, numpy as np

sys.path.insert(0, (PROJ + "src"))
from view import *
from crests import CR

R = PROJ
F = Flip(0.5, (-6, 74, -32, 32, -14.5, 17), sdf=(HEAVY + "ship/sdf_block.npz"))
V = Viewer(F, 313)
C = {k: np.array(CR[k][2], float) for k in (460, 480, 490, 500, 512)}


def run(g, f0=425, shots=None):
    F.L.G.update(g)
    F.stepno = 0
    F.a.zero_()
    F.start(f0)
    e = []
    hit = win = None
    O = []
    nu = g.get("nudge", 0)
    F.nudge = lambda f: 2.5 * np.clip((nu - f) / 10, 0, 1)
    for f in range(f0, 580):
        if f in C or (shots and f in shots):
            im = V.shot(f)
            dep = V.dep.numpy()
            eye, M = V.cam(f)
            if shots and f in shots:
                O.append(pair(im, f))
            if f in C:
                for x, y in C[f]:
                    u = int(np.clip(x / 2, 0, 312))
                    d = M @ np.array([(x - 312.5) / 506.6, (np.arange(V.H) * 2 - 179.5) / 506.6, np.ones(V.H)], dtype=object).T.T if False else None
                    col = dep[:, u]
                    rows = np.arange(V.H) * 2.0
                    dr = np.stack([np.full(V.H, (x - 312.5) / 506.6), (rows - 179.5) / 506.6, np.ones(V.H)], 1)
                    dr /= np.linalg.norm(dr, axis=1)[:, None]
                    w = dr @ M.T
                    X = eye + w * col[:, None]
                    inside = (X[:, 0] < F.on[0] + F.nx * F.dx - 4) & (np.abs(X[:, 1] - F.on[1] - F.ny * F.dx / 2) < F.ny * F.dx / 2 - 4) & (col < 90)
                    r = np.where(inside)[0]
                    e.append((rows[r[0]] if len(r) else 200) - y)
        F.step(0.5)
        F.step(0.5)
        if shots:
            F.aerate(1.0)
        if f > 480 and (hit is None or win is None):
            S, M3 = F.ship(f + 1)
            q = F.rs.numpy() if f % 2 == 0 else None
            if q is not None:
                at = lambda P: q[tuple(((S + M3 @ (np.array(P, float) - F.mo["G"]) - F.on) / F.dx).astype(int))]
                if hit is None and at((23.5, 0, 2.2)) > 0.5:
                    hit = f + 1
                if win is None and max(at((2.0, y, z)) for y in (3.0, 5.3) for z in (5.6, 7.0)) > 0.5:
                    win = f + 1
        if win and f > 512 and not shots:
            break
    e = np.array(e)
    return dict(g=g, crest=float(np.abs(e).mean()), bias=float(e.mean()), hit=hit or 600, win=win or 600, rows=[round(float(v)) for v in e]), O


if __name__ == "__main__":
    n, sd = int(sys.argv[1]), int(sys.argv[2])
    rng = np.random.default_rng(sd)
    best = []
    try:
        best = [json.loads(l) for l in open(R + "ref/tune.jsonl")]
    except FileNotFoundError:
        pass
    key = lambda r: r["crest"] + 0.5 * abs(r["hit"] - 524) + 0.25 * abs(r["win"] - 572)
    for i in range(n):
        if len(best) > 14 and i % 3:
            b = sorted(best, key=key)[rng.integers(0, 4)]["g"]
            g = {k: b[k] + rng.normal() * s for k, s in dict(amp=0.05, delay=4, narrow=0.4, hf=0.12, veer=3, nudge=8).items()}
        else:
            g = dict(
                amp=rng.uniform(0.55, 1.0),
                delay=rng.uniform(-5, 25),
                narrow=rng.uniform(0, 3),
                hf=rng.uniform(0.4, 1.3),
                veer=rng.uniform(-12, 12),
                nudge=rng.uniform(430, 510),
            )
        g["narrow"] = max(g["narrow"], 0)
        g["hf"] = float(np.clip(g["hf"], 0.2, 1.5))
        t = time.time()
        r, _ = run(g)
        best.append(r)
        open(R + "ref/tune.jsonl", "a").write(json.dumps(r) + "\n")
        print(
            i,
            round(key(r), 1),
            "crest",
            round(r["crest"], 1),
            "bias",
            round(r["bias"], 1),
            "hit",
            r["hit"],
            "win",
            r["win"],
            {k: round(v, 2) for k, v in g.items()},
            round(time.time() - t, 1),
            "s",
            flush=True,
        )
