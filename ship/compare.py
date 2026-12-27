"""Render against the stacked original: python compare.py render.exr u0 v0 u1 v1 out.jpg [scale] [blur px of key 0 = 0.55] : left original, middle render at the same softness + haze, right render as it is; below: blink-free difference edges"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import sys, cv2, numpy as np

R = PROJ
srgb = lambda a: np.where(a <= 0.0031308, a * 12.92, 1.055 * np.clip(a, 0, None) ** (1 / 2.4) - 0.055)
lin = lambda a: np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def ref(u0, v0, u1, v1, s, name="ship_sr_soft.png"):
    a = cv2.imread(R + "ref/" + name)
    A = np.array([[3 / s, 0, 3 * (u0 + 160) + 1], [0, 3 / s, 3 * (v0 + 60) + 1], [0, 0, 1.0]])
    return cv2.warpPerspective(a, A, (int(round((u1 - u0) * s)), int(round((v1 - v0) * s))), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)


def load(fn):
    return cv2.imread(fn, cv2.IMREAD_UNCHANGED)[..., :3].astype(np.float32)


def crop(im, box, want, s):
    U0, V0, U1, V1 = box
    k = im.shape[1] / (U1 - U0)
    u0, v0, u1, v1 = want
    A = np.array([[k / s, 0, (u0 - U0) * k + (k / s - 1) / 2], [0, k / s, (v0 - V0) * k + (k / s - 1) / 2], [0, 0, 1.0]])
    f = cv2.INTER_AREA if k > s else cv2.INTER_CUBIC
    return cv2.warpPerspective(im, A, (int(round((u1 - u0) * s)), int(round((v1 - v0) * s))), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)


def film(a, s, blur=0.55, veil=0.040):
    return np.clip(srgb(cv2.GaussianBlur(a, (0, 0), max(blur * s, 0.3)) + np.array([1.05, 1.0, 0.96], np.float32) * veil) * 255, 0, 255).astype(
        np.uint8
    )


if __name__ == "__main__":
    fn, out = sys.argv[1], sys.argv[6]
    w = tuple(map(float, sys.argv[2:6]))
    s = float(sys.argv[7]) if len(sys.argv) > 7 else 6.0
    box = tuple(map(float, sys.argv[8].split(","))) if len(sys.argv) > 8 else (0, 0, 626, 360)
    im = load(fn)
    c = crop(im, box, w, s)
    a = ref(*w, s)
    b = film(c, s)
    n = np.clip(srgb(c) * 255, 0, 255).astype(np.uint8)
    sh = lambda q, k=1.0: np.clip(q.astype(np.float32) * (1 + k) - k * cv2.GaussianBlur(q.astype(np.float32), (0, 0), s * 0.8), 0, 255).astype(
        np.uint8
    )
    lab = lambda q, t: cv2.putText(q.copy(), t, (8, 20), 0, 0.6, (0, 255, 255), 2)
    cv2.imwrite(
        out,
        (
            np.hstack([lab(sh(a), "original"), lab(sh(b), "render, same softness"), lab(n, "render")])
            if (w[2] - w[0]) * s * 3 < 2600
            else np.vstack([lab(sh(a), "original"), lab(sh(b), "render, same softness")])
        ),
        [1, 93],
    )
