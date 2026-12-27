"""The arrangement: film_sound.py out.wav -> 48 kHz stereo, measured afterwards with earshot."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, os, json, numpy as np
from mix import *

sys.path.insert(0, (PROJ + "src"))
import seacam

out = sys.argv[1]
h = np.array([(lambda e, A, S, Mm: (S + Mm @ (np.array([24.4, 0, 0]) - seacam.G))[2])(*seacam.cam(f)) for f in range(NF)])
v = np.gradient(h) * FPS
from scipy.ndimage import gaussian_filter1d as gf

low = np.interp(fr, range(NF), gf(np.clip((7.5 - h) / 8, 0, 1.2), 6))[:, None]
fall = np.interp(fr, range(NF), gf(np.clip(-v / 5, 0, 1.2), 5))[:, None]
gust = (1 + 0.35 * np.sin(tt * 0.83 + 1) + 0.22 * np.sin(tt * 1.9 + 0.4) + 0.12 * np.sin(tt * 4.3))[:, None]
under = K((566, 0), (574, 0.35), (586, 0.62), (592, 1.0), (634, 0.95), (644, 0.45), (660, 0.30), (700, 0.16), (735, 0.06), (760, 0))[:, 0][
    :, None
]  # window under water
S = {}
S["ship"] = bed("872568", 6, 170, -31, 22, 2600) * (1 + 0.5 * fall) + bed("715171", 1, 16, -35, 25, 420) + bed("253606", 1, 26, -43, 80, 1500)
S["wind"] = bed("616222", 70, 140, -34, 120, 5200, even=0.4) * gust * K(
    (0, 1), (440, 1.05), (520, 1.25), (566, 0.9), (590, 0.12), (640, 0.15), (700, 0.5), (760, 0.9), (1301, 1.0)
) + bed("782907", 6, 44, -47, 500, 2600, even=0.5) * gust**2.2 * K(
    (0, 1), (500, 1.4), (566, 0.5), (585, 0), (690, 0), (760, 0.8), (980, 1.2), (1301, 1)
)
S["sea"] = (
    bed("681374", 5, 200, -31, 60, 4200, even=0.3)
    * (0.35 + 1.1 * low)
    * K((0, 1), (480, 1.1), (566, 1.0), (588, 0.2), (690, 0.3), (760, 0.8), (1301, 0.9))
)
hit = np.zeros((N, 2))
A, B = loud("384359", 7), loud("384360", 7)
c = loud("442773", 1, 1.0)[0]


def slam(
    f, level, deep=1.0, bright=2600, src="384359", k=0, pan=0.0, long=2.6
):  # the bow goes into a sea: the crash through the hull, a deep push below it, a rattle of spray after it
    t0 = (A if src == "384359" else B)[k]
    put(hit, src, t0, t0 - 0.9, t0 + long, f, level, 35, bright, 0.5, 1.6, pan)
    put(hit, "534023", BOOM, BOOM - 0.04, BOOM + 2.6, f - 2, level - 3 + 4 * np.log10(max(deep, 0.1)) * 2, 22, 95, 0.03, 2.0, 0, 0.8)


BOOM = loud("534023", 1, 1.0, 30, 400)[0]
slam(66, -23, 0.8, 2400, "384360", 0, -0.5)
slam(163, -26, 0.7, 2200, "384359", 1, -0.4)
slam(204, -21, 1.1, 2600, "384360", 1, -0.4)
slam(372, -22, 0.9, 2600, "384359", 2, -0.5)
slam(408, -18, 1.4, 3000, "384360", 2, 0, 3.2)
slam(872, -25, 0.7, 2200, "384359", 3, 0, 3.0)
slam(1012, -23, 1.0, 1700, "384360", 3, 0.1, 3.2)
slam(1190, -26, 0.6, 2300, "384359", 4, 0.1)
slam(1252, -20, 1.1, 2800, "384360", 4, -0.5, 2.6)
g0 = B[0]
roar = bed("384359", 8, 80, -20, 50, 5000, even=0.7) * K(
    (470, 0), (498, 0.10), (512, 0.35), (524, 0.9), (540, 1.25), (556, 1.6), (565, 2.0), (572, 1.7), (586, 0.7), (600, 0.15), (640, 0.10), (700, 0)
)  # the big one comes up, closes over the bow, comes down on the bridge
put(hit, "384359", A[0], A[0] - 0.8, A[0] + 3.4, 523, -19.5, 30, 3600, 0.5, 2.2)
put(hit, "534023", BOOM, BOOM - 0.05, BOOM + 3.2, 521, -18.5, 20, 90, 0.02, 2.4, 0, 0.7)
put(hit, "442773", c, c - 0.25, c + 2.4, 566, -8, 40, 7500, 0.08, 1.6)
put(hit, "384360", g0, g0 - 0.3, g0 + 3.2, 567, -9, 35, 6500, 0.1, 2.2)
put(hit, "534023", BOOM, BOOM - 0.03, BOOM + 3.4, 566, -7, 20, 120, 0.01, 2.6, 0, 0.62)
S["hits"] = hit
S["roar"] = roar
S["glass"] = bed("672694", 10, 140, -33, 500, 9000, even=0.6) * K(
    (0, 0.10),
    (60, 0.12),
    (90, 0.5),
    (120, 0.12),
    (199, 0.12),
    (236, 0.55),
    (262, 0.15),
    (364, 0.2),
    (412, 0.8),
    (450, 0.35),
    (500, 0.3),
    (540, 1.0),
    (560, 2.4),
    (572, 3.0),
    (585, 1.0),
    (590, 0),
    (636, 0),
    (645, 1.6),
    (664, 2.4),
    (712, 2.2),
    (740, 1.7),
    (790, 1.0),
    (850, 0.45),
    (880, 0.75),
    (950, 0.9),
    (990, 0.35),
    (1110, 0.16),
    (1240, 0.2),
    (1262, 0.7),
    (1301, 0.6),
)


def tame(x, over=8.0):  # single knocks held to a few dB above what surrounds them
    e = np.sqrt(np.convolve((x**2).mean(1), np.ones(240) / 240, "same") + 1e-14)
    l = np.sqrt(np.convolve((x**2).mean(1), np.ones(SR) / SR, "same") + 1e-14)
    g = np.minimum(1, db(over) * l / e)
    from scipy.ndimage import minimum_filter1d, uniform_filter1d

    return x * uniform_filter1d(minimum_filter1d(g, 480), 240)[:, None]


S["glass"] = tame(tame(S["glass"]), 7.0)
UD = len(raw("529794")) / SR
S["under"] = (bed("529794", 1, UD - 1, -27, 25, 700, x=1.0, even=0.4) + bed("852478", 2, 30, -30, 60, 2500, even=0.3)) * K(
    (572, 0), (588, 0.8), (600, 1.0), (634, 1.0), (646, 0.4), (668, 0)
)
cr = np.zeros((N, 2))
C1 = loud("500008", 6, 5.0, 150, 3000)
for q, (f, l, sp) in enumerate(
    ((118, -41, 0.8), (292, -39, 0.72), (452, -38, 0.75), (585, -32, 0.62), (612, -33, 0.55), (842, -40, 0.74), (1040, -39, 0.7), (1215, -41, 0.8))
):
    put(cr, "500008", C1[q % 6], C1[q % 6] - 0.6, C1[q % 6] + 1.6, f, l, 90, 1800, 0.3, 0.9, (-1) ** q * 0.3, sp)
S["creak"] = cr
wp = np.zeros((N, 2))
W = loud("869005", 8, 0.8, 200, 5000)
for q, (f, l) in enumerate(((70, -35), (90, -36), (220, -35), (240, -36), (345, -35), (363, -36), (464, -35), (478, -36), (586, -34))):
    put(wp, "869005", W[q % 8], W[q % 8] - 0.22, W[q % 8] + 0.30, f, l, 160, 5200, 0.06, 0.16, -0.1)
S["wiper"] = wp
mix_ = 0
put(hit, "534023", BOOM, BOOM - 0.03, BOOM + 1.5, 444, -19, 22, 110, 0.02, 1.2, 0, 0.85)
put(hit, "384360", B[1], B[1] - 0.04, B[1] + 0.55, 446, -18, 120, 1500, 0.02, 0.45, 0.15)
put(hit, "442773", c, c - 0.02, c + 0.32, 451, -15, 180, 1900, 0.006, 0.28, 0.1)
put(
    hit, "442773", c, c - 0.02, c + 0.26, 455, -21, 200, 1700, 0.006, 0.22, -0.1
)  # the bow drops into the trough before the great wave: a jolt through the hull, the bridge rattles (the clip shakes and clatters here, 446-456); last, so that nothing else in the mix changes
for k, x in S.items():
    if k not in ("ship", "under", "wiper", "creak"):
        x = muffle(x, under)
    S[k] = x
    mix_ = mix_ + x
wavfile.write("stems.npy.tmp", SR, np.zeros((8, 2), np.int16))
os.remove("stems.npy.tmp")
e = lambda x: [int(round(20 * np.log10(rms(x[int(a * SR) : int((a + 2) * SR)])))) for a in range(0, 42, 3)]
print("levels every 3 s")
[print(f"{k:6s}", e(x)) for k, x in S.items()]
print("mix   ", e(mix_))


def eq(x, pts):  # tone curve over frequency, no phase shift
    m = len(x)
    X = np.fft.rfft(np.concatenate([x, np.zeros((SR, 2))]), axis=0)
    q = np.fft.rfftfreq(m + SR, 1 / SR)
    g = np.interp(np.log10(np.maximum(q, 5)), np.log10([p_[0] for p_ in pts]), [p_[1] for p_ in pts])
    return np.fft.irfft(X * db(g)[:, None], m + SR, axis=0)[:m]


mix_ = (
    eq(
        mix_,
        [
            (10, -9),
            (25, -6),
            (45, -5),
            (75, -1.5),
            (130, 0.3),
            (400, 1),
            (800, 0.2),
            (1300, -3.5),
            (2200, -2.2),
            (4000, 2),
            (8000, 6),
            (12000, 8),
            (20000, 0),
        ],
    )
    * db(
        np.interp(
            fr,
            [0, 30, 90, 150, 210, 270, 330, 390, 450, 510, 560, 600, 630, 690, 750, 810, 870, 930, 990, 1301],
            [3, 3, 2.5, 2.5, 1.2, 3.4, 2, -2.6, -1.6, -1, 0, -0.5, -1.6, 1, 2.4, 2.8, 2, 2, 0.4, 0.2],
        )
    )[:, None]
)


def follow(
    x,
):  # tone over time as in the clip (levels of five bands measured there, sound/bandcmp.py): a closed bridge, dull and heavy before the wave, a hush while the window is under water, the hiss of water running off the glass after it
    from scipy.signal import stft, istft

    F_ = [0, 480, 505, 530, 545, 566, 585, 598, 612, 621, 632, 642, 655, 675, 700, 730, 1301]
    C_ = [70, 220, 700, 2200, 7000]
    T_ = [
        [4.5, 5, 5, 1, 0, 0, -3, -8, -12, -13, -9, -4, -3, -2, 2, 1, 2.5],
        [1, 1, 0, -5, -4, -4, -3, -6, -11, -11, -8, -2, 2, 1, 0, 0, 1],
        [-3.5, -3.5, -6, -8, -2, -1, -2, -4, -8, -8, -5, 0, 3, 2, 2, 0, 0],
        [-8.5, -8, -12, -12, -4, -2, 0, 0, -2, -1, 0, 4, 8, 5, 5, -1, -4],
        [0, 0, -3, -4, -4, -3, 6, 8, 6, 6, 6, 8, 12, 6, 5, 0, 1],
    ]
    y = np.zeros_like(x)
    for c_ in range(2):
        q, t, Z = stft(x[:, c_], SR, nperseg=2048, noverlap=1536)
        g = np.array([np.interp(t * FPS, F_, r) for r in T_])
        lq = np.log10(np.maximum(q, 20))
        G = np.array([np.interp(lq, np.log10([30, *C_]), [min(g[0, i], 1.5), *g[:, i]]) for i in range(len(t))]).T
        y[:, c_] = istft(Z * db(G), SR, nperseg=2048, noverlap=1536)[1][: len(x)]
    return y


if os.environ.get("FOLLOW", "1") == "1":
    mix_ = follow(mix_)
mix_ = limit(mix_ * db(float(os.environ.get("GAIN", "5.6"))) * np.interp(tt, [0, 0.35, tt[-1] - 0.5, tt[-1]], [0, 1, 1, 0])[:, None], -1.8)
wavfile.write(out, SR, (mix_ * 32767).round().astype(np.int16))
print("written", out, "peak", round(20 * np.log10(np.abs(mix_).max()), 2))
