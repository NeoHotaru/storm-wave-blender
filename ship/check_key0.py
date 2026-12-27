"""Check 1 of the brief: key-0 render against the stacked original.  python check_key0.py wide.exr box normal.exr pos.exr
-> table of local shifts (px of the 626 picture), qa/ship_1_outline.jpg, ship_1_blink.jpg / .gif, ship_1_crop_*.jpg"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import sys, cv2, numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, (PROJ + "ship"))
import compare as C

QA = PROJ + "qa/"
im = C.load(sys.argv[1])
box = tuple(map(float, sys.argv[2].split(",")))
F = {  # name: u, v, half window
    "rail tip": (365, 184, 9),
    "rail port mid": (311, 207, 9),
    "rail port end": (288, 238, 9),
    "rail stbd fwd": (411, 194, 9),
    "rail stbd mid": (455, 215, 9),
    "rail stbd end": (532, 254, 9),
    "centre fairlead": (366, 209, 11),
    "shoulder chock port": (332, 230, 9),
    "shoulder chock stbd": (432, 236, 11),
    "stay port 7": (305, 243, 9),
    "stay stbd 6": (470, 244, 10),
    "stay stbd 7": (494, 257, 10),
    "stay stbd 8": (520, 276, 9),
    "end plate port": (294, 280, 13),
    "end plate stbd": (543, 285, 15),
    "bollard front port": (355, 234, 11),
    "bollard centre": (381, 222, 8),
    "bollard front stbd": (418, 238, 9),
    "bollards aft port": (322, 333, 17),
    "scuttle": (354, 261, 10),
    "white circle": (345, 287, 14),
    "mooring rope": (421, 247, 11),
    "windlass port drum": (396, 268, 16),
    "windlass casing": (424, 268, 15),
    "windlass stbd": (443, 277, 14),
    "canvas heap": (393, 291, 14),
    "drape": (418, 290, 14),
    "rope coil": (462, 296, 12),
    "house corner fwd": (386, 315, 12),
    "house corner port": (319, 381, 12),
    "post P2 top": (403, 332, 10),
    "post P3 top": (432, 308, 10),
    "post P1 top": (370, 370, 10),
    "railing port": (268, 312, 14),
    "vent port": (263, 365, 16),
    "ladder": (309, 402, 11),
    "arc top": (458, 338, 14),
    "arc mid": (478, 385, 14),
    "hatch lid": (525, 355, 26),
    "hatch lid corner": (572, 380, 12),
    "gun dome left": (590, 275, 16),
    "gun dome top": (625, 250, 18),
    "gun neck cord": (600, 310, 18),
    "gun pillow": (575, 335, 20),
    "gun muzzle": (556, 231, 11),
    "gun muff": (580, 245, 12),
}
s = 4.0
w = (228, 172, 712, 428)
a = C.ref(*w, s).astype(np.float32).mean(2)
b = C.film(C.crop(im, box, w, s), s).astype(np.float32).mean(2)
hp = lambda q: q - cv2.GaussianBlur(q, (0, 0), 5 * s)
a, b = hp(a), hp(b)
R = 5
rows = []
for n, (u, v, h) in F.items():
    x, y, k = int((u - w[0]) * s), int((v - w[1]) * s), int(h * s)
    r = int(R * s)
    y0, y1, x0, x1 = y - k, y + k, x - k, x + k
    if y1 > a.shape[0] - 1:
        y1 = a.shape[0] - 1
    T = b[y0:y1, x0:x1]
    S = a[max(y0 - r, 0) : y1 + r, x0 - r : x1 + r]
    M = cv2.matchTemplate(S, T, cv2.TM_CCOEFF_NORMED)
    _, m, _, p = cv2.minMaxLoc(M)
    dy0 = y0 - max(y0 - r, 0)
    rows.append((n, (p[0] - r) / s, (p[1] - dy0) / s, m, M[dy0, r] if dy0 < M.shape[0] else np.nan))
d = np.array([(np.hypot(q[1], q[2]), q[3]) for q in rows])
print("shift that would bring the render onto the original (px at 626 width), similarity at best / at zero shift")
[
    print(
        f"  {n:20s} dx {x:+.2f} dy {y:+.2f}  |{np.hypot(x, y):.2f}|  {m:.2f} / {z:.2f}"
        + ("   <-- > 2 px" if np.hypot(x, y) > 2 else "")
        + ("   (low similarity, shift not reliable)" if m < 0.5 else "")
    )
    for n, x, y, m, z in rows
]
g = d[d[:, 1] >= 0.5, 0]
print(
    f"reliable features {len(g)} of {len(d)}: median {np.median(g):.2f} px, 90 % {np.percentile(g, 90):.2f}, max {g.max():.2f}, within 2 px {100 * (g <= 2).mean():.0f} %"
)
if len(sys.argv) > 4:  # outlines of the model (depth and normal steps) over the original
    N, P = C.load(sys.argv[3]), C.load(sys.argv[4])
    eye = np.array([0, 5.31347, 6.24])[::-1]
    dist = np.linalg.norm(P - eye, axis=2)
    e = np.zeros(dist.shape, bool)
    for ax in (0, 1):
        dn = 1 - (N * np.roll(N, -1, ax)).sum(2)
        pl = np.abs(((np.roll(P, -1, ax) - P) * N).sum(2)) / np.maximum(dist, 1)
        e |= (dn > 0.10) | (pl > 0.0045)
    on = np.linalg.norm(N, axis=2) > 0.5
    any_ = on | np.roll(on, -1, 0) | np.roll(on, -1, 1)
    e &= any_
    e[-1] = e[:, -1] = False
    np.save((PROJ + "ship/out/k0_edges.npy"), e)
    q = 6.0
    A = C.ref(*w, q, "ship_sr.png")
    E = C.crop(cv2.merge([e.astype(np.float32)] * 3), box, w, q)[..., 0]
    al = np.clip(E * 1.3, 0, 0.85)[..., None]
    O = (A * (1 - al) + np.array([40, 60, 255]) * al).astype(np.uint8)
    cv2.imwrite(QA + "ship_1_outline.jpg", O, [1, 93])
q = 3.0
A = C.ref(*w, q, "ship_sr.png")
B = C.film(C.crop(im, box, w, q), q).astype(np.float32)
B = np.clip(2 * B - cv2.GaussianBlur(B, (0, 0), q * 0.8), 0, 255).astype(np.uint8)
k = np.indices(A.shape[:2])
ch = ((k[0] // 90 + k[1] // 90) % 2 == 0)[..., None]
lab = lambda i, t: cv2.putText(i.copy(), t, (10, 26), 0, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
cv2.imwrite(
    QA + "ship_1_blink.jpg",
    np.vstack(
        [
            np.hstack([lab(A, "original (stack)"), lab(B, "render, same softness and haze")]),
            np.hstack([lab(np.where(ch, A, B), "checkerboard of both"), lab((A / 2.0 + B / 2.0).astype(np.uint8), "50 : 50")]),
        ]
    ),
    [1, 92],
)
from PIL import Image

fr = [Image.fromarray(i[..., ::-1]) for i in (lab(A, "original"), lab(B, "render"))]
fr[0].save(QA + "ship_1_blink.gif", save_all=True, append_images=fr[1:], duration=900, loop=0)
for n, c, z in (
    ("bow_tip", (283, 176, 443, 262), 6),
    ("windlass", (374, 246, 478, 310), 9),
    ("gun", (530, 222, 700, 420), 5),
    ("hatch", (468, 335, 640, 426), 6),
    ("port_side", (228, 232, 340, 426), 6),
):
    A = C.ref(*c, z, "ship_sr.png")
    r = C.crop(im, box, c, z)
    B = C.film(r, z).astype(np.float32)
    B = np.clip(2 * B - cv2.GaussianBlur(B, (0, 0), z * 0.8), 0, 255).astype(np.uint8)
    N_ = np.clip(C.srgb(r) * 255, 0, 255).astype(np.uint8)
    st = np.vstack if A.shape[1] > A.shape[0] * 1.3 else np.hstack
    cv2.imwrite(QA + f"ship_1_crop_{n}.jpg", st([lab(A, "original"), lab(B, "render, film softness"), lab(N_, "render, clean")]), [1, 93])
