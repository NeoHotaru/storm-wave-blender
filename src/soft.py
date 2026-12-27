"""The film with the sharpness of the original: every picture down to 626 x 360, edges of the closed white water smoothed the way the clip's own compression does it, then the same kind of file as the original (h264 main, no b frames, ~620 kbit/s).
soft.py out.mkv part.mkv [part.mkv ...] [rate=760] [first=0] : first = rate of a first generation before (0 = none)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, os, subprocess, numpy as np, cv2

sys.path.append((PROJ + "src"))
import yuv

W, H = 626, 360
el = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
MASS = lambda f: float(
    np.interp(f, [455, 480], [0.2, 1.0])
)  # the closed white water of the first half keeps its torn structure in the clip, the great wave and the bow wave behind it are smooth masses


def picture(v, mass=1.0):
    a = cv2.resize(v, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    if mass <= 0:
        return a
    Y = a @ np.array([0.114, 0.587, 0.299], np.float32)
    hi = (Y > 158).astype(np.uint8)
    m = cv2.morphologyEx(hi, cv2.MORPH_OPEN, el(9))
    _, lb, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    g = np.clip((st[:, 4].astype(np.float32) - 450) / 700, 0, 1)
    g[0] = 0.0
    m = cv2.GaussianBlur(cv2.dilate(g[lb], el(9)), (0, 0), 2.0)[..., None] * mass
    # only large closed areas: the round mark on the deck and small white things stay as they are
    b = a.clip(0, 255).astype(np.uint8)
    b = cv2.medianBlur(cv2.medianBlur(b, 5), 5).astype(np.float32)
    return a * (1 - m) + b * m


X = ["-c:v", "libx264", "-profile:v", "main", "-bf", "0", "-refs", "1", "-g", "150", "-preset", "medium"]


def press(src, out, rate, tmp):  # two passes, like the original: few bits, no b frames
    a = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        src,
        *X,
        "-b:v",
        f"{rate}k",
        "-maxrate",
        f"{int(rate * 2.2)}k",
        "-bufsize",
        f"{int(rate * 3)}k",
        "-passlogfile",
        tmp,
    ]
    subprocess.run([*a, "-pass", "1", "-an", "-f", "null", "NUL"], check=True)
    subprocess.run([*a, "-pass", "2", *yuv.ARGS_OUT, out], check=True)


if __name__ == "__main__":
    ar = [q for q in sys.argv[1:] if "=" not in q]
    o = dict(q.split("=") for q in sys.argv[1:] if "=" in q)
    out, parts = ar[0], ar[1:]
    T = out + ".raw.mkv"
    p = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", *yuv.ARGS_IN(W, H, "29921/1000"), "-c:v", "libx264", "-qp", "0", "-preset", "veryfast", *yuv.ARGS_OUT, T],
        stdin=subprocess.PIPE,
    )
    n = 0
    for q in parts:
        r = yuv.Reader(q)
        for f in range(r.n):
            p.stdin.write(yuv.i420(picture(r(f), float(o["mass"]) if "mass" in o else MASS(n))))
            n += 1
    p.stdin.close()
    p.wait()
    src = T
    if int(o.get("first", 0)):
        press(T, out + ".g1.mkv", int(o["first"]), out + ".p1")
        src = out + ".g1.mkv"
    press(src, out, int(o.get("rate", 760)), out + ".p2")
    print("SOFT", n, "frames", os.path.getsize(out) * 8 * 29.921 / n / 1000, "kbit/s")
