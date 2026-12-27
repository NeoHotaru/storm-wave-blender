"""Own soundtrack of the storm film: public-domain recordings (sources.json: download them to the paths named there) placed on the measured movement of the ship and the splashes. mix.py out.wav [stem names to solo]
Everything is heard from inside the bridge: the outside comes through steel and glass, the water on the window is close."""

import sys, os, json, subprocess, functools, numpy as np
from scipy.signal import butter, sosfiltfilt, fftconvolve
from scipy.io import wavfile

SR = 48000
FPS = 29.921
NF = 1301
N = int(round(NF / FPS * SR))
tt = np.arange(N) / SR
fr = tt * FPS
rg = np.random.default_rng(5)
M = {m["id"]: m["file"] for m in json.load(open("sources.json", encoding="utf8"))}


@functools.lru_cache(None)
def raw(i):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", M[i], "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
    return np.frombuffer(r.stdout, np.float32).reshape(-1, 2).astype(np.float64)


def flt(x, lo=None, hi=None, o=2):
    if lo:
        x = sosfiltfilt(butter(o, lo, "high", fs=SR, output="sos"), x, axis=0)
    if hi:
        x = sosfiltfilt(butter(o, hi, "low", fs=SR, output="sos"), x, axis=0)
    return x


rms = lambda x: np.sqrt(np.mean(x**2) + 1e-20)
db = lambda g: 10 ** (g / 20)


def bed(
    i, a, b, level, lo=None, hi=None, x=1.5, even=0.0
):  # a stretch of a recording, repeated with crossfades over the whole film, at a level in dBFS rms
    s = flt(raw(i)[int(a * SR) : int(b * SR)], lo, hi)
    nx = int(x * SR)
    out = np.zeros((N + len(s), 2))
    p = 0
    w = np.sin(np.linspace(0, np.pi / 2, nx))[:, None]
    s = s.copy()
    s[:nx] *= w
    s[-nx:] *= w[::-1]
    while p < N:
        out[p : p + len(s)] += s
        p += len(s) - nx
    out = out[:N]
    if even:
        e = np.sqrt(np.convolve((out**2).mean(1), np.ones(SR // 2) / (SR // 2), "same") + 1e-12)
        out = out * (rms(out) / e)[:, None] ** even
    return out / rms(out) * db(level)


K = lambda *k: np.interp(fr, [q[0] for q in k], [q[1] for q in k])[:, None]  # gain curve over film frames


def loud(i, n, gap=4.0, lo=60, hi=6000):  # the n strongest hits in a recording (s)
    x = flt(raw(i).mean(1), lo, hi)
    e = np.sqrt(np.convolve(x**2, np.ones(4800) / 4800, "same"))
    o = []
    for k in np.argsort(-e[::480]) * 480:
        if all(abs(k - q) > gap * SR for q in o):
            o.append(int(k))
        if len(o) == n:
            break
    return [q / SR for q in o]


def put(
    out, i, t0, a, b, frame, level, lo=None, hi=None, fi=0.02, fo=0.5, pan=0.0, speed=1.0
):  # one sound: seconds a..b of a recording, its moment t0 on a film frame; level = peak dBFS of its 50 ms loudness
    s = raw(i)[max(int(a * SR), 0) : int(b * SR)]
    if speed != 1:
        q = np.arange(0, len(s) - 1, speed)
        s = np.stack([np.interp(q, np.arange(len(s)), s[:, c]) for c in (0, 1)], 1)
    s = flt(s, lo, hi).copy()
    n1, n2 = min(int(fi * SR), len(s) // 2), min(int(fo * SR), len(s) // 2)
    s[:n1] *= np.linspace(0, 1, n1)[:, None] ** 2
    s[-n2:] *= np.linspace(1, 0, n2)[:, None] ** 2
    e = np.sqrt(np.convolve((s**2).mean(1), np.ones(2400) / 2400, "same").max())
    s *= db(level) / max(e, 1e-9)
    s = s * np.array([1 - max(pan, 0) * 0.7, 1 + min(pan, 0) * 0.7])
    p = int((frame / FPS) * SR - (t0 - max(a, 0)) / speed * SR)
    q0 = max(-p, 0)
    n = min(len(s) - q0, N - max(p, 0))
    if n > 0:
        out[max(p, 0) : max(p, 0) + n] += s[q0 : q0 + n]


def muffle(x, m):  # m(t) 0..1: ears under water: only the low part is left
    a, b = flt(x, None, 900), flt(x, None, 260)
    m = np.clip(m, 0, 1)
    return x * np.clip(1 - 2 * m, 0, 1) + a * np.clip(1 - np.abs(2 * m - 1), 0, 1) + b * np.clip(2 * m - 1, 0, 1)


def limit(x, ceil=-1.2):
    c = db(ceil)
    g = np.minimum(1, c / np.maximum(np.abs(x).max(1), 1e-9))
    w = 480
    from scipy.ndimage import minimum_filter1d, uniform_filter1d

    g = uniform_filter1d(minimum_filter1d(g, 2 * w + 1), w)
    return x * g[:, None]
