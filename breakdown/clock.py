"""Clock of the breakdown film: bars of the music (120 beats a minute, bar = 2 s), 30 frames a second, 1920 x 1080. What is on screen when, which frame of the clip belongs to a moment."""

import numpy as np

FPS = 30
BAR = 2.0
bar = lambda b: b * BAR
one = lambda x: float(np.clip(x, 0, 1))
soft = lambda x: (lambda q: q * q * (3 - 2 * q))(np.clip(x, 0.0, 1.0))
ease = lambda x: (lambda q: q * q * q * (q * (6 * q - 15) + 10))(np.clip(x, 0.0, 1.0))
ramp = lambda t, a, b: ease((t - a) / (b - a))
CL = 29.921  # frames a second of the clip
S = dict(mine=bar(0), orig=bar(1.5), solve=bar(3), fly=bar(5.5), side=bar(7), foam=bar(10), layer=bar(12.5), last=bar(18.5), end=bar(21.5))
END = bar(23)


def hero(t):
    return 488 + (t - S["mine"]) * CL  # first cut: my film, 3 s up to the cover of the window


def horig(t):
    return 488 + (t - S["orig"]) * CL


FZ = 498  # here the time stands still and the camera leaves the place of the phone


def solve(t):
    return min(384 + (t - S["solve"]) * CL, float(FZ))  # 384 -> 498 in 3.8 s, then it holds


SIDE = [
    (0.0, 498.0),
    (1.55, 498.0),
    (1.85, 500.0),
    (2.2, 505.0),
    (2.7, 513.0),
    (4.9, 552.0),
    (6.0, 571.0),
]  # time still stands while the wave is measured, then at half speed over the bow


def side(t):
    x = t - S["side"]
    return float(np.interp(x, *zip(*SIDE)))
