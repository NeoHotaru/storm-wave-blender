"""Time stands still: the film runs, stops at frame 498, the camera leaves the bridge and goes round to the back of the wave, comes back, the film goes on.
freeze.py still out.jpg n,n,..   |  freeze.py film out.mp4   (30 fps, 1920 x 1080). Pictures: deliver/3_sea_1080p.mp4 and the orbit out of the frozen .blend
"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, os, subprocess, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

R = PROJ
ORB = HEAVY + "orbit/"
FILM = R + "deliver/3_sea_1080p.mp4"
F0, FZ, F1 = 400, 498, 612
O0, O1 = 13, 223
ss = lambda x: (lambda q: q * q * (3 - 2 * q))(np.clip(x, 0, 1))


def plan():  # list of (kind, value ...) for every picture
    P = (
        [("film", f) for f in range(F0, FZ + 1)]
        + [("film", FZ)] * 14
        + [("mix", FZ, O0, ss((i + 1) / 15)) for i in range(14)]
        + [("orb", o, 1) for o in range(O0, O1 + 1)]
        + [("orb", O1, 1)] * 26
        + [("orb", o, 4) for o in range(O1, O0 - 1, -3)]
        + [("mix", FZ, O0, 1 - ss((i + 1) / 9)) for i in range(8)]
        + [("film", f) for f in range(FZ, F1)]
    )
    return P


P = plan()
A, B, C, D, E, G = 0, FZ - F0 + 1, FZ - F0 + 1 + 28, FZ - F0 + 29 + O1 - O0 + 1, 0, 0
cap = {}


def frames(a, b):
    if (a, b) not in cap:
        r = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                FILM,
                "-vf",
                f"select=between(n\\,{a}\\,{b}),crop=1920:1080",
                "-fps_mode",
                "passthrough",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            capture_output=True,
        ).stdout
        cap[(a, b)] = np.frombuffer(r, np.uint8).reshape(-1, 1080, 1920, 3)
    return cap[(a, b)]


def film(f):
    a = f // 40 * 40
    q = frames(a, a + 39)
    [cap.pop(k) for k in list(cap) if k != (a, a + 39) and k[0] < a - 40]
    return q[f - a].astype(np.float32) / 255


_g = {}


def orb(o, n=1):
    L = []
    for i in range(n):
        q = min(max(o + i - n // 2, O0), O1)
        im = cv2.imread(f"{ORB}{q:04d}.png")
        if im is None:
            im = cv2.imread(f"{ORB}{q // 2 * 2 + 1:04d}.png")
        L.append(im[12:1092, :, ::-1].astype(np.float32) / 255)
    v = np.mean([x**2.2 for x in L], 0) ** (1 / 2.2) if n > 1 else L[0]
    if "m" not in _g:  # the grade of the film, measured on the same view: mean and spread of the three channels
        a = film(FZ)[::4, ::4].reshape(-1, 3)
        b = (cv2.imread(f"{ORB}{O0:04d}.png")[12:1092:4, ::4, ::-1].astype(np.float32) / 255).reshape(-1, 3)
        g = np.minimum(a.std(0) / b.std(0), 1.35)
        _g["m"] = (g, a.mean(0) - b.mean(0) * g)
        print("grade", _g["m"])
    g, c = _g["m"]
    return np.clip(v * g + c, 0, 1)


FT = lambda s: ImageFont.truetype(os.environ.get("FONT_TEXT", "NotoSansSC-VF.ttf"), s)


def text(im, s, k):
    if k <= 0:
        return im
    if s not in _g:
        f = FT(40)
        f.set_variation_by_axes([400])
        L = Image.new("L", (1920, 1080))
        d = ImageDraw.Draw(L)
        d.text((84, 948), s, font=f, fill=255)
        a = np.asarray(L, np.float32) / 255
        _g[s] = (a, np.clip(cv2.GaussianBlur(a, (0, 0), 7) * 1.3, 0, 1))
    a, sh = _g[s]
    im = im * (1 - 0.45 * k * sh[..., None])
    return im + (0.97 - im) * (a * k)[..., None]


N1 = FZ - F0 + 1
N2 = N1 + 28
N3 = N2 + O1 - O0 + 1
N4 = N3 + 26
N5 = N4 + len(range(O1, O0 - 1, -3))
N6 = N5 + 8


def picture(n):
    p = P[n]
    im = film(p[1]) if p[0] == "film" else orb(p[1], p[2]) if p[0] == "orb" else film(p[1]) * (1 - p[3]) + orb(p[2]) * p[3]
    w = lambda a, b, u=9.0: float(ss((n - a) / u) * ss((b - n) / u))
    im = text(im, "第 498 帧，时间停住", w(N1 + 2, N2 + 62))
    im = text(im, "还是这一帧，从浪的背后看", w(N3 - 52, N4 + 4))
    k = float(ss((len(P) - n) / 16))
    return np.clip(im * k, 0, 1)


if __name__ == "__main__":
    print(len(P), "pictures", len(P) / 30, "s", dict(stop=N1, orbit=N2, hold=N3, back=N4, film=N6))
    if sys.argv[1] == "still":
        T = [cv2.resize(picture(int(q)), (960, 540), interpolation=cv2.INTER_AREA) for q in sys.argv[3].split(",")]
        T += [T[0] * 0] * (-len(T) % 3)
        cv2.imwrite(sys.argv[2], (np.vstack([np.hstack(T[i : i + 3]) for i in range(0, len(T), 3)]) * 255).astype(np.uint8)[..., ::-1], [1, 90])
    if sys.argv[1] == "part":
        a, b, out = int(sys.argv[2]), min(int(sys.argv[3]), len(P)), sys.argv[4]
        q = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1920x1080",
                "-r",
                "30",
                "-i",
                "-",
                "-vf",
                "scale=out_color_matrix=bt709:out_range=tv",
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                "-crf",
                "14",
                "-pix_fmt",
                "yuv420p",
                "-color_range",
                "tv",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                out,
            ],
            stdin=subprocess.PIPE,
        )
        rg = np.random.default_rng(a)
        for n in range(a, b):
            q.stdin.write(np.clip(picture(n) * 255 + rg.random((1080, 1920, 1)), 0, 255).astype(np.uint8).tobytes())
        q.stdin.close()
        q.wait()
        print("PART DONE", a, b)
