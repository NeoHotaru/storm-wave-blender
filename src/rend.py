"""Final pictures of one run in chunks: water surface -> Blender -> its own geometry is removed again. rend.py run f0 f1 [chunk=30] [width=1920] [samples=24] [tag=]  (frames f0..f1 inclusive; pictures that exist are kept)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, os, subprocess, time, glob

a = [x for x in sys.argv[1:] if "=" not in x]
o = dict(x.split("=") for x in sys.argv[1:] if "=" in x)
n, f0, f1 = a[0], int(a[1]), int(a[2])
ch, W, spp = int(o.get("chunk", 30)), o.get("width", "1920"), o.get("samples", "24")
P = PYTHON
B = BLENDER
geo, out = f"{HEAVY}geo_{n}{o.get('tag', '')}", f"{HEAVY}r{W}/{n}"
os.makedirs(out, exist_ok=True)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
t0 = time.time()
fr = [f for f in range(f0, f1 + 1) if not os.path.exists(f"{out}/{f:04d}.exr")]
for i in range(0, len(fr), ch):
    q = fr[i : i + ch]
    L = ",".join(map(str, q))
    w0 = time.time()
    while os.path.exists((HEAVY + "COMP")) and time.time() - w0 < 600:
        time.sleep(1)  # a picture test is using the graphics memory (gpu.sh)
    open((HEAVY + "WMESH"), "w").close()
    t1 = time.time()
    r = subprocess.run([P, "src/wmesh.py", L, f"{HEAVY}full/{n}", geo, W], capture_output=True, text=True, errors="replace")
    t2 = time.time()
    os.remove((HEAVY + "WMESH"))
    if r.returncode:
        print("WMESH FAILED", q[0], (r.stdout + r.stderr)[-1500:], flush=True)
        sys.exit(1)
    r = subprocess.run(
        [B, "-b", "--factory-startup", "-P", "src/render.py", "--", L, W, spp, out, f"geo={geo}"], capture_output=True, text=True, errors="replace"
    )
    t3 = time.time()
    mis = [f for f in q if not os.path.exists(f"{out}/{f:04d}.exr")]
    if mis:
        print(
            "BLENDER MISSED", mis[:9], "\n".join(l for l in (r.stdout + r.stderr).splitlines() if "rror" in l and "HIP" not in l)[-1500:], flush=True
        )
        sys.exit(1)
    for f in glob.glob(f"{geo}/*"):
        os.remove(f)  # only this script writes there
    print(
        n,
        q[0],
        q[-1],
        f"surface {(t2 - t1) / len(q):.1f} s, picture {(t3 - t2) / len(q):.1f} s per frame, total {(t3 - t0) / 60:.1f} min",
        flush=True,
    )
print("RUN DONE", n, f0, f1, flush=True)
