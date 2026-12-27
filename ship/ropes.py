"""Heights of the lashings round the gun cover as functions of the angle about the neck axis. Visible part: picture points laid on the form (cover_shape.py), hidden part: smooth completion."""

import numpy as np

CX, CY = 6.12, 0.06


def height(a, z):
    a = np.array(a, float)
    z = np.array(z, float)
    o = np.argsort(a)
    a, z = a[o], z[o]
    return lambda x, y: np.interp(np.degrees(np.arctan2(np.asarray(y) - CY, np.asarray(x) - CX)) % 360, a, z, period=360)


ROPE1 = height(
    [10, 30, 49, 80, 103, 112, 122, 132, 151, 170, 188, 205, 222, 245, 280, 315, 345],
    [3.62, 3.605, 3.595, 3.578, 3.560, 3.548, 3.540, 3.538, 3.555, 3.590, 3.630, 3.648, 3.625, 3.585, 3.575, 3.595, 3.615],
)
ROPE0 = height(
    [0, 40, 70, 106, 123, 150, 165, 180, 200, 230, 270, 320], [3.62, 3.622, 3.640, 3.700, 3.712, 3.715, 3.735, 3.790, 3.835, 3.83, 3.78, 3.68]
)
ROPE2 = lambda x, y: -0.374 * np.clip(x, 5.2, 6.1) + 0.205 * np.maximum(y, -0.2) + 4.993
ROPE2B = lambda x, y: 2.700 + 0 * np.asarray(x, float)  # after the wave: lashed round the foot
