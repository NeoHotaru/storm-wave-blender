"""Quick composite of a render beside the original. look.py exrdir out.jpg frames [L=haze length] [x0 y0 x1 y1 crop in 626 units]"""

import OpenEXR, numpy as np, cv2, sys


def load(fn):
    f = OpenEXR.File(fn)
    g = {}
    [g.update({k: v.pixels for k, v in p.channels.items()}) for p in f.parts]
    return g["ViewLayer.Combined"].astype(np.float32), g["ViewLayer.Depth.Z"], g["ViewLayer.Object Index.X"]


lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
srgb = lambda l: np.where(l <= 0.0031308, l * 12.92, 1.055 * np.clip(l, 1e-9, None) ** (1 / 2.4) - 0.055)
SKY = lin(np.array([203, 205, 207]) / 255.0)
HAZE = lin(np.array([196, 199, 202]) / 255.0)


def comp(fn, L=330.0, d0=15.0):
    C, Z, I = load(fn)
    a = C[..., 3:]
    rgb = C[..., :3]
    Z = np.where(a[..., 0] > 0.02, Z, 0)
    T = np.exp(-np.clip(Z - d0, 0, None) / L)[..., None]
    out = rgb * T + HAZE * (1 - T) * a + SKY * (1 - a)
    return np.clip(srgb(out), 0, 1)


if __name__ == "__main__":
    d, o = sys.argv[1:3]
    fr = [int(x) for x in sys.argv[3].split(",")]
    L = float(sys.argv[4]) if len(sys.argv) > 4 else 330.0
    crop = [float(x) for x in sys.argv[5:9]] if len(sys.argv) > 8 else None
    rows = []
    for f in fr:
        im = (comp(f"{d}/{f:04d}.exr", L)[..., ::-1] * 255).astype(np.uint8)
        s = im.shape[1] / 626
        R = cv2.resize(cv2.imread(f"ref/f/{f+1:04d}.png"), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_CUBIC)
        if crop:
            q = [int(round(v * s)) for v in crop]
            im, R = im[q[1] : q[3], q[0] : q[2]], R[q[1] : q[3], q[0] : q[2]]
        rows.append(np.hstack([R, im]))
    cv2.imwrite(o, np.vstack(rows), [1, 92])
