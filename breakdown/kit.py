"""Drawing for the breakdown film (landscape 1920 x 1080): pictures of the clip and of my film, text, lines, wipes. Same style as the film about the clouds."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import sys, glob, subprocess, cv2, numpy as np
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont

sys.path[:0] = [(PROJ + "breakdown"), (PROJ + "src")]
sys.path.append((PROJ + "src"))
import yuv, seacam, clock as K
from clock import bar, one, soft, ease, ramp

R = PROJ
B = HEAVY + "bd/"
W, H = 1920, 1080
f32 = np.float32
CUT = 12  # the clip is 626 x 360 -> 1920 x 1104, 12 lines are cut off above and below
g = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
mix = lambda a, b, k: a + (b - a) * f32(k)


def srgb(x):
    x = np.maximum(x, 0).astype(f32)
    return np.where(x < 0.0031308, 12.92 * x, 1.055 * cv2.pow(x, 1 / 2.4).reshape(x.shape) - 0.055)


def lin(x):
    x = x.astype(f32)
    return np.where(x < 0.04045, x / 12.92, cv2.pow((np.maximum(x, 0) + 0.055) / 1.055, 2.4).reshape(x.shape))


def back():
    y = np.linspace(0, 1, H)[:, None, None]
    b = np.array([0.0165, 0.0215, 0.0290]) * (1 - y) + np.array([0.0100, 0.0135, 0.0185]) * y
    X = np.linspace(-1, 1, W)[None, :, None]
    Y = np.linspace(-1, 1, H)[:, None, None]
    return (b * (1 - 0.20 * np.clip(X * X * 0.6 + Y * Y * 0.55, 0, 1))).astype(f32)


BACKS = srgb(back())
GOLD, SEA = np.array([1.0, 0.80, 0.27], f32), np.array([0.36, 0.90, 0.92], f32)  # gold = measured in the clip, blue-green = the sea that explains it


class Film:  # frames of one or more video files, any order
    def __init__(s, parts):
        s.P, s.r = sorted(parts), {}

    def __call__(s, f):
        a = max(q for q in s.P if q[0] <= f)
        r = s.r.get(a[1])
        if r is None or f - a[0] < r.i:
            r = s.r[a[1]] = yuv.Reader(a[1])
        return r(int(f - a[0]))[..., ::-1].astype(f32) / 255


ORIG = Film([(0, R + "ref/orig.mp4")])
_mine = []


def big(im):
    return np.clip(cv2.resize(im, (W, 1104), interpolation=cv2.INTER_CUBIC), 0, 1)[CUT : CUT + H]


@lru_cache(4)
def orig(f):
    return big(ORIG(int(f)))


@lru_cache(4)
def mine(f):  # as sharp as the clip (soft.py)
    if not _mine:
        _mine.append(Film([(0, B + "../soft/1_sea_626.mkv")]))
    return big(_mine[0](int(f)))


def between(fun, f):  # a moment between two frames
    a = int(np.floor(f))
    w = f - a
    return fun(a) if w < 0.02 else mix(fun(a), fun(a + 1), w) if w < 0.98 else fun(a + 1)


# ---------------------------------------------------------------- drawing
def layer():
    return np.zeros((H, W), np.uint8)


def pline(m, p, th=2, closed=False, v=255):
    cv2.polylines(m, [np.round(np.asarray(p, float).reshape(-1, 2) * 16).astype(np.int32)], closed, int(v), th, cv2.LINE_AA, 4)


def paint(im, m, col, a=1.0):
    k = (m.astype(f32) / (255 if m.dtype == np.uint8 else 1) * f32(a))[..., None]
    return im * (1 - k) + np.asarray(col, f32) * k


def glow(im, m, col, a=1.0, s=5.0, ga=0.45):
    return paint(paint(im, g(m, s), col, a * ga), m, col, a)


def sweep(a, b, u, d=1):
    """b comes in behind a thin white line; d: 1 from the left, -1 from the right, 2 from above, -2 from below"""
    if u <= 0:
        return a
    if u >= 1:
        return b
    n = W if abs(d) == 1 else H
    x = u * n if d > 0 else (1 - u) * n
    i = int(round(x))
    o = a.copy()
    s = (lambda q: (slice(None), q)) if abs(d) == 1 else (lambda q: (q, slice(None)))
    o[s(slice(0, i) if d > 0 else slice(i, n))] = b[s(slice(0, i) if d > 0 else slice(i, n))]
    q = np.exp(-(((np.arange(n) - x) / 26.0) ** 2)) * 0.10 + (np.abs(np.arange(n) - x) < 1.6) * 0.62
    q = np.clip(q, 0, 1).astype(f32)
    q = q[None, :, None] if abs(d) == 1 else q[:, None, None]
    return o * (1 - q) + q


@lru_cache(32)
def font(size, w, face):
    if face == "num":
        return ImageFont.truetype(os.environ.get("FONT_NUM", "Barlow-Medium.ttf"), size)
    f = ImageFont.truetype(os.environ.get("FONT_TEXT", "NotoSansSC-VF.ttf"), size)
    f.set_variation_by_axes([w])
    return f


@lru_cache(600)
def glyphs(txt, size, w, face):
    f = font(size, w, face)
    n = int(f.getlength(txt)) + 1
    p = 40
    m = Image.new("L", (n + 2 * p, int(size * 1.6) + 2 * p), 0)
    ImageDraw.Draw(m).text((p, p + int(size * 1.15)), txt, 255, font=f, anchor="ls")
    t = np.asarray(m, f32) / 255
    return t, np.clip(g(t, 7.0) * 1.7, 0, 1) * 0.55, p, p + int(size * 1.15), n


def text(im, txt, x, y, size=46, a=1.0, w=500, col=(1, 1, 1), face="cn", anchor="l"):
    """text with a soft dark edge; x, y: start of the base line; changes the picture in place, returns the width"""
    t, s, px, py, n = glyphs(txt, size, w, face)
    x0 = int(round(x - (n if anchor == "r" else n / 2 if anchor == "c" else 0))) - px
    y0 = int(round(y)) - py
    h_, w_ = t.shape
    a0, a1, b0, b1 = max(y0, 0), min(y0 + h_, H), max(x0, 0), min(x0 + w_, W)
    if a <= 0.004 or a1 <= a0 or b1 <= b0:
        return n
    q = slice(a0 - y0, a1 - y0), slice(b0 - x0, b1 - x0)
    r = im[a0:a1, b0:b1]
    r *= 1 - (s[q] * a)[..., None]
    k = (t[q] * a)[..., None]
    r *= 1 - k
    r += np.asarray(col, f32) * k
    return n


def fade(t, a, b, i=0.30, o=0.20):
    return one(soft((t - a) / i)) * one(1 - soft((t - b + o) / o))


# ---------------------------------------------------------------- the place of the phone in the scene
P2 = lambda px, py: ((px + 0.5) * W / 626 - 0.5, (py + 0.5) * W / 626 - 0.5 - CUT)  # point of the clip -> film


def project(p, f):  # world points -> film pixels, distance
    eye, A, S, M = seacam.cam(f)
    q = (np.asarray(p, float) - eye) @ A.T
    z = q[:, 2]
    zz = np.maximum(z, 0.05)
    x, y = P2(312.5 + 506.6 * q[:, 0] / zz, 179.5 + 506.6 * q[:, 1] / zz)
    return np.stack([x, y], -1), z


def ofship(p, f):
    eye, A, S, M = seacam.cam(f)
    return S + (np.asarray(p, float) - seacam.G) @ M.T


RUNS = [("a", 0, 330), ("b", 331, 392), ("c", 393, 447), ("d2", 448, 571), ("e1", 726, 1047), ("e", 1048, 1300)]


@lru_cache(3)
def depth(f):  # distance along the view and what is there (1 sea, 2 ship)
    import OpenEXR

    n = next(q[0] for q in RUNS if q[1] <= f <= q[2])
    fn = f"{HEAVY}r1920/{n}/{f:04d}.exr"
    C = {k: v.pixels for p in OpenEXR.File(fn, separate_channels=True).parts for k, v in p.channels.items()}
    Z, I = C["ViewLayer.Depth.Z"].astype(f32), C["ViewLayer.Object Index.X"].astype(f32)
    J = seacam.jolt(f)
    if np.abs(J - np.eye(3)).max() > 1e-6 and not os.path.exists(fn[:-4] + ".new"):  # turned to the camera with the shake (as comp.turn)
        h, w = Z.shape
        F_ = 506.6 * w / 626
        yy, xx = np.mgrid[0:h, 0:w].astype(f32)
        d = np.stack([(xx + 0.5 - w / 2) / F_, (yy + 0.5 - h / 2) / F_, np.ones_like(xx)], -1) @ J.astype(f32)
        u, v = (d[..., 0] / d[..., 2] * F_ + w / 2 - 0.5).astype(f32), (d[..., 1] / d[..., 2] * F_ + h / 2 - 0.5).astype(f32)
        Z, I = [cv2.remap(q, u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT) for q in (Z, I)]
        Z = Z / d[..., 2]
    return Z[CUT : CUT + H], I[CUT : CUT + H]
