"""Hull response of a fitted wave set at any frame (numpy)."""

import numpy as np

FPS = 29.921


class Sea:
    def __init__(s, path, LE=64.0, TN=6.2, ZT=0.42):
        z = np.load(path)
        s.z = z
        s.kx, s.ky, s.om, s.a = z["kx"].astype(float), z["ky"].astype(float), z["om"].astype(float), z["a"].astype(float)
        s.f0 = int(z["f0"])
        s.KN = z["KN"]
        s.U = z["U"].astype(float)
        x = np.abs(s.kx) * LE / 2 + 1e-6
        r = (s.om - s.kx * 3.85) / (2 * np.pi / TN)
        d = 1 / (1 - r * r + 2j * ZT * r)
        s.Hh = d * np.sin(x) / x
        s.Hp = d * 3 * (np.sin(x) - x * np.cos(x)) / x**3
        s.k = np.hypot(s.kx, s.ky)

    def spl(s, q, c):
        x = (np.asarray(q, float) - s.KN[0]) / 15
        j = np.arange(len(s.KN))
        d = np.abs(x[:, None] - j)
        return np.where(d < 1, 2 / 3 - d**2 + d**3 / 2, np.where(d < 2, (2 - d) ** 3 / 6, 0)) @ c

    def resp(s, X, Y, q):  # heave and pitch (rad) at ship places X, Y for frames q
        t = (np.asarray(q, float) - s.f0) / FPS
        ph = np.outer(X, s.kx) + np.outer(Y, s.ky) - np.outer(t, s.om)
        A = (s.a[:, 0] - 1j * s.a[:, 1]) * np.exp(1j * ph)
        return (A * s.Hh.conj()).real.sum(1), (A * s.Hp.conj() * 1j * s.kx).real.sum(1) + float(s.z["pc"])

    def eta(s, x, y, q):
        t = (q - s.f0) / FPS
        ph = x[..., None] * s.kx + y[..., None] * s.ky - t * s.om
        return (np.cos(ph) * s.a[:, 0] + np.sin(ph) * s.a[:, 1]).sum(-1)
