"""numpy helpers shared with scripts outside Blender"""

import numpy as np


def resample(P, step=None, n=None):
    P = np.asarray(P, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = np.linspace(0, L[-1], n or max(2, int(L[-1] / step) + 1))
    return np.stack([np.interp(s, L, P[:, i]) for i in range(P.shape[1])], 1)
