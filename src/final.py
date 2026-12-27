"""Finished frames -> video part. final.py f0 f1 out.mkv root [width] : frames f0..f1-1; root holds the pictures per run (root/a ... root/e), the water of run x is heavy/full/x.
Frames 572-725 need no 3D (window under water). Where two runs meet, a dissolve of a few frames. Missing pictures stop the run."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, os, time, subprocess, numpy as np, torch

sys.path.insert(0, (PROJ + "src"))
sys.path.insert(1, (PROJ + "src"))
import comp, yuv
from glass import Glass

SEG = [("a", 0, 338), ("b", 330, 398), ("c", 392, 454), ("d2", 446, 571), ("e1", 726, 1052), ("e", 1044, 1300)]
SIM = HEAVY + "full"


def runs(f):  # [(run, weight)] for a frame
    r = [q for q in SEG if q[1] <= f <= q[2]]
    if len(r) < 2:
        return [(q[0], 1.0) for q in r]
    x0, x1 = r[1][1], r[0][2]
    u = (f - x0 + 1) / (x1 - x0 + 2)
    u = u * u * (3 - 2 * u)
    return [(r[0][0], 1 - u), (r[1][0], u)]


def scene(root, f):
    r = runs(f)
    o = 0.0
    if len(r) > 1:  # while two runs dissolve the foam lines lie on the mean of both surfaces: one line, not two side by side
        q = [comp.load(f"{root}/{n}/{f:04d}.exr") for n, _ in r]
        se = [(z[2] - 1).abs() < 0.5 for z in q]
        b = se[0] & se[1]
        zm = q[0][1] * r[0][1] + q[1][1] * r[1][1]
        b = b & ((q[0][1] - q[1][1]).abs() < 0.35 * zm)
        zl = [torch.where(b, zm, z[1]) for z in q]
    else:
        zl = [None]
    for (n, w), z in zip(r, zl):
        o = o + comp.scene(f"{root}/{n}", f"{SIM}/{n}", f, zl=z) * w
    return o


if __name__ == "__main__":
    f0, f1, out, root = int(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:5]
    op = dict(x.split("=") for x in sys.argv[5:] if "=" in x)
    ar = [x for x in sys.argv[5:] if "=" not in x]
    W = int(ar[0]) if ar else 1920
    G = Glass(W)
    H = G.H
    need = lambda f: not 572 <= f <= 725
    mis = [(n, f) for f in range(f0, f1) if need(f) for n, _ in runs(f) if not os.path.exists(f"{root}/{n}/{f:04d}.exr")]
    if mis:
        sys.exit(f"missing pictures: {len(mis)} {mis[:12]}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    p = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", *yuv.ARGS_IN(W, H, "29921/1000"), "-c:v", "libx264", "-preset", "veryfast", "-crf", "6", *yuv.ARGS_OUT, out],
        stdin=subprocess.PIPE,
    )
    t0 = time.time()
    for f in range(f0, f1):
        im = scene(root, f) if need(f) else None
        v = (G.shoot(f, im) * 255).cpu().numpy()[..., ::-1]
        p.stdin.write(yuv.i420(v))
        if f % 20 == 0:
            print(f, round(time.time() - t0, 1), "s", flush=True)
    p.stdin.close()
    p.wait()
    print("DONE", f0, f1, round(time.time() - t0, 1), "s", flush=True)
