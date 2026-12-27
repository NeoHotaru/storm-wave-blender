"""Exact picture <-> video numbers. The original clip carries no colour tags; its png frames were made with the 601 matrix. Everything here goes back through the same matrix, so the numbers in our files are the numbers of the original, and every player shows both alike (tag: 709, what players assume for untagged clips of this height).
ARGS_IN / ARGS_OUT for ffmpeg: no hidden conversion anywhere."""

import numpy as np, cv2, subprocess

ARGS_IN = lambda w, h, fps="30": [
    "-f",
    "rawvideo",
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
    "-s",
    f"{w}x{h}",
    "-r",
    fps,
    "-i",
    "-",
]
ARGS_OUT = ["-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
M = np.array([[0.114, 0.587, 0.299], [0.5, -0.587 / 1.772, -0.299 / 1.772], [-0.114 / 1.402, -0.587 / 1.402, 0.5]], np.float32)  # b g r -> y cb cr
BIAS = np.array([1.21, 1.21, 1.21], np.float32)  # the png maker rounds down by about one level (measured); taken back here


def i420(bgr):
    """picture (b g r, 0..255) -> bytes of one frame"""
    p = bgr.astype(np.float32) + BIAS
    Y = p @ M[0]
    U, V = p @ M[1], p @ M[2]
    H, W = Y.shape

    def sub(c):
        c = 0.5 * (c[0::2] + c[1::2])
        l = np.concatenate([c[:, :1], c[:, :-1]], 1)
        r = np.concatenate([c[:, 1:], c[:, -1:]], 1)
        return (0.25 * l + 0.5 * c + 0.25 * r)[:, 0::2]

    q = lambda x, lo, hi: np.clip(np.floor(x + 0.5), lo, hi).astype(np.uint8).tobytes()
    return q(16 + Y * (219 / 255), 16, 235) + q(128 + sub(U) * (224 / 255), 16, 240) + q(128 + sub(V) * (224 / 255), 16, 240)


def picture(raw, W, H):
    """bytes of one frame -> b g r, 0..255, float"""
    a = np.frombuffer(raw, np.uint8)
    n = W * H
    Y = (a[:n].reshape(H, W).astype(np.float32) - 16) * (255 / 219)
    up = []
    for k in (0, 1):
        c = (a[n + k * n // 4 : n + (k + 1) * n // 4].reshape(H // 2, W // 2).astype(np.float32) - 128) * (255 / 224)
        up.append(cv2.warpAffine(c, np.array([[2, 0, 0], [0, 2, 0.5]], np.float32), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    U, V = up
    return np.dstack([Y + 1.772 * U, Y - (0.114 * 1.772 * U + 0.299 * 1.402 * V) / 0.587, Y + 1.402 * V]) - BIAS


class Reader:
    """frames of a file one after the other, as b g r uint8, without any hidden conversion"""

    def __init__(s, path):
        v = (
            subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-count_packets",
                    "-show_entries",
                    "stream=width,height,nb_read_packets",
                    "-of",
                    "csv=p=0",
                    path,
                ],
                capture_output=True,
                text=True,
            )
            .stdout.strip()
            .split(",")
        )
        s.w, s.h, s.n = [int(x) for x in v[:3]]
        s.p = subprocess.Popen(
            ["ffmpeg", "-v", "quiet", "-i", path, "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE
        )
        s.i = -1
        s.im = None

    def raw(s):
        b = s.p.stdout.read(s.w * s.h * 3 // 2)
        return b if len(b) == s.w * s.h * 3 // 2 else None

    def __call__(s, f):
        while s.i < f:
            b = s.raw()
            s.i += 1
            if b is None:
                break
            s.b = b
        if s.im is None or s.im[0] != f:
            s.im = (f, np.clip(picture(s.b, s.w, s.h) + 0.5, 0, 255).astype(np.uint8))
        return s.im[1]
