"""How sharp is the original, how sharp is mine: ring means of the power spectrum of brightness at 626 x 360.  sharp.py mine_626.mkv f0 [box]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2

sys.path.append((PROJ + "src"))
import yuv


def read(p, a, b):
    r = yuv.Reader(p)
    return [r(f).astype(np.float32) @ np.array([0.114, 0.587, 0.299], np.float32) for f in range(a, b)]


def spec(im, box):
    x0, y0, x1, y1 = box
    q = im[y0:y1, x0:x1]
    h, w = q.shape
    q = q - cv2.GaussianBlur(q, (0, 0), 25)
    q = q * np.hanning(h)[:, None] * np.hanning(w)[None]
    p = np.abs(np.fft.fft2(q)) ** 2
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None]
    r = np.hypot(fy, fx)
    b = np.minimum((r * 40).astype(int), 21)
    return np.bincount(b.ravel(), p.ravel(), 22)[:21] / np.bincount(b.ravel(), minlength=22)[:21]


if __name__ == "__main__":
    f0 = int(sys.argv[2])
    m = yuv.Reader(sys.argv[1])
    n = m.n
    box = tuple(map(int, sys.argv[3].split(","))) if len(sys.argv) > 3 else (0, 60, 600, 360)
    A = read((PROJ + "ref/orig.mp4"), f0, f0 + n)
    B = read(sys.argv[1], 0, n)
    a, b = [np.mean([spec(q, box) for q in L[::3]], 0) for L in (A, B)]
    r = 10 * np.log10(b / a)
    print("cycles/pixel", " ".join(f"{(i + .5) / 40:5.2f}" for i in range(21)))
    print("original dB ", " ".join(f"{10 * np.log10(v):5.1f}" for v in a))
    print("mine - orig ", " ".join(f"{v:5.1f}" for v in r))
