"""The breakdown film: 46 s, 1920 x 1080, 30 fps.
film.py still t,t,t out_%s.jpg   |   film.py part a b out.mkv (film frames)   |   film.py join dir sound.wav out.mp4   |   film.py sheet out.jpg t,t,t
"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import json, time
from kit import *
import solve as SV

LAB = [
    (0.30, 2.80, "成片", "海、船、浪花都在 Blender 里重做"),
    (3.15, 5.80, "原片", "隔着驾驶台的窗户，手机拍的"),
    (6.25, 8.45, "先解出船怎么晃", "金线是船的模型，一帧一帧对到画面上"),
    (8.60, 10.80, "再把海面对上去", "网格每格 5 米，贴在算出来的海面上"),
    (11.35, 13.80, "离开手机的位置", "时间停住，把海从中间切开"),
    (14.15, 16.75, "从侧面看那道大浪", "量的是模型里从浪谷到浪顶的高度"),
    (16.95, 19.80, "船头扎进去", None),
    (20.25, 24.75, "从正上方看白沫", "分布照原片量，铺在水面上跟着水走。亮的地方是原片拍到过的"),
]
STEP = [
    ("0_relief", "先只有海面的形状"),
    ("1_water", "水的颜色、透光和反光"),
    ("2_foam", "白沫"),
    ("3_ship", "船"),
    ("4_spray", "砸上船头的水"),
    ("5_window", "雾气，和窗上的水"),
    ("6_soft", "最后调得和原片一样糊"),
]
LX, LY = 72, 118


def labels(im, t):
    for a, b, m, s in LAB:
        k = fade(t, a, b)
        if k > 0:
            up = 10 * (1 - one(soft((t - a) / 0.3)))
            text(im, m, LX, LY + up, 50, k, 500)
            s and text(im, s, LX, LY + 54 + up, 30, k * 0.85, 400)
    return im


@lru_cache(4)
def pic(p, crop=False):
    im = cv2.imread(p)[..., ::-1].astype(f32) / 255
    return im[CUT : CUT + H] if crop else im


FLOW = {}


def slow(d, x, lo, hi):  # moment between two pictures: both moved along the measured flow
    a = int(np.clip(np.floor(x), lo, hi - 1))
    w = float(np.clip(x - a, 0, 1))
    p, q = pic(f"{B}{d}/{a:04d}.png"), pic(f"{B}{d}/{a + 1:04d}.png")
    if w < 0.02:
        return p
    if w > 0.98:
        return q
    if (d, a) not in FLOW:
        FLOW.clear()
        s = [
            cv2.resize(cv2.cvtColor((v * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            for v in (p, q)
        ]
        o = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        FLOW[(d, a)] = [cv2.resize(o.calc(m, n, None), (W, H), interpolation=cv2.INTER_LINEAR) * 2 for m, n in (s, s[::-1])]
    f, b = FLOW[(d, a)]
    yy, xx = np.mgrid[0:H, 0:W].astype(f32)
    m = lambda im, u, k: cv2.remap(im, xx - u[..., 0] * f32(k), yy - u[..., 1] * f32(k), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return m(p, f, w) * (1 - w) + m(q, b, 1 - w) * w


@lru_cache(1)
def sidecam():
    j = json.load(open(B + "jobs_side.json"))[0]
    return np.array(j["eye"]), np.array(j["R"]), j["lens"]


def spro(p):
    e, R_, l = sidecam()
    q = (np.asarray(p, float) - e) @ R_.T
    s = l / 36 * W
    return np.stack([W / 2 + s * q[:, 0] / q[:, 2], H / 2 + s * q[:, 1] / q[:, 2]], 1)


def bow(f):
    eye, A, S, M = seacam.cam(f)
    return S + M @ (np.array([22.6, 0, 0]) - seacam.G)


def side(t):
    return measure(slow("side", K.side(t), 498, 571).copy(), t)


def measure(im, t):  # height of the wave in the model, trough to crest, while time stands still (frame 498)
    k = fade(t, 14.45, 16.0, 0.2, 0.3)
    if k <= 0:
        return im
    b = bow(498)
    (cx, yc), (tx, yt) = spro([b + [23.4, 0, 0], b + [2.0, 0, 0]] * np.array([1, 1, 0]) + [[0, 0, 8.03], [0, 0, -2.01]])
    X, ym = 205.0, (yc + yt) / 2
    q, n = one(soft((t - 14.5) / 0.5)), one(soft((t - 14.92) / 0.2))
    L = [
        ([[cx + 190, yc], [cx + 190 + (X - 70 - cx - 190) * q, yc]], 2),
        ([[tx, yt], [tx + (X - 70 - tx) * q, yt]], 2),
        ([[X, ym + (yc - ym) * q], [X, ym + (yt - ym) * q]], 3),
    ] + [([[X - 8, y - s * 13], [X, y], [X + 8, y - s * 13]], 3) for y, s in ((ym + (yc - ym) * q, -1), (ym + (yt - ym) * q, 1))]
    m = layer()
    [pline(m, p, th + 5) for p, th in L]
    im = paint(im, g(m, 3.0), (0.01, 0.02, 0.03), 0.55 * k)
    m = layer()
    [pline(m, p, th) for p, th in L]
    im = glow(im, m, GOLD, k, 5.0, 0.3)
    x = X + 30
    x += text(im, "约", x, ym + 16, 34, k * n, 500, col=GOLD) + 12
    x += text(im, "10", x, ym + 18, 62, k * n, col=GOLD, face="num") + 12
    text(im, "米", x, ym + 16, 34, k * n, 500, col=GOLD)
    return im


HULL = np.load(B + "hull_top.npy")


def top(t):
    i = int(np.clip(round((t - K.S["foam"]) * 30), 0, 157))
    im = pic(f"{B}top/{i:04d}.png").copy()
    z = np.load(f"{B}top/{i:04d}.npz")
    c, s = np.cos(z["yaw"]), np.sin(z["yaw"])
    q = HULL - seacam.G[:2]
    px = float(z["px"])
    P = np.stack([z["S"][0] + (c * q[:, 0] - s * q[:, 1]) * px, z["S"][1] - (s * q[:, 0] + c * q[:, 1]) * px], 1)
    a = one(soft((t - K.S["foam"] - 0.5) / 0.5))
    m = layer()
    cv2.fillPoly(m, [np.round(P * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    im = paint(im, m, (0.075, 0.085, 0.10), 0.88 * a)
    m = layer()
    pline(m, P, 3, True)
    im = glow(im, m, GOLD, a, 5.0, 0.35)
    m = layer()
    e, r = z["eye"], z["rays"]
    [pline(m, [e, e + (v - e) * one(soft((t - K.S["foam"] - 0.8) / 0.7))], 2, v=200) for v in r]
    im = paint(im, m, GOLD, 0.85 * a)
    m = layer()
    cv2.circle(m, tuple(int(v * 16) for v in e), 7 * 16, 255, -1, cv2.LINE_AA, 4)
    im = glow(im, m, (1, 1, 1), a, 5.0, 0.5)
    k = fade(t, 21.2, 24.75)
    text(im, "手机", e[0] - 14, e[1] - 18, 27, k, 400, anchor="r")
    return im


def layers(t):
    x = (t - K.S["layer"]) / 1.5
    i = int(np.clip(np.floor(x), 0, 6))
    u = one((x - i) / 0.42)
    im = pic(f"{B}layers/{STEP[i][0]}.png", True)
    if i and u < 1:
        im = sweep(pic(f"{B}layers/{STEP[i - 1][0]}.png", True), im, float(ease(u)), 1)
    im = im.copy()
    k = one(soft((x - i) / 0.25)) * (one(1 - soft((x - i - 0.86) / 0.14)) if i < 6 else fade(t, 0, K.S["last"] - 0.05))
    text(im, STEP[i][1], LX, LY, 50, k, 500)
    m = layer()
    pline(m, [[LX + 8, H - 74], [LX + 188, H - 74]], 20)
    im = paint(im, g(m, 9.0), (0.03, 0.05, 0.07), 0.42)  # a little shade, so that the points are seen on white water too
    for j in range(7):
        m = layer()
        cv2.circle(m, ((LX + 8 + j * 30) * 16, (H - 74) * 16), (7 if j == i else 5) * 16, 255, -1, cv2.LINE_AA, 4)
        im = paint(im, m, GOLD if j <= i else (1, 1, 1), 0.95 if j <= i else 0.35)
    return im


def endcard(t):
    x = t - K.S["end"]
    im = BACKS.copy()
    a, b = one(soft((x - 0.25) / 0.5)), one(soft((x - 0.7) / 0.5))
    z = one(1 - soft((x - 2.55) / 0.4))
    text(im, "海、船、浪花和光都是算出来的", W / 2, 500, 58, a * z, 500, anchor="c")
    text(im, "原片只用来量：船怎么晃，浪在哪里，白沫和水花的形状、明暗", W / 2, 580, 32, b * z * 0.85, 400, anchor="c")
    return im


def picture(t):
    S = K.S
    if t < S["orig"]:
        im = between(mine, min(K.hero(t), 577))
        im = im * f32(one(soft(t / 0.25)))
    elif t < S["solve"]:
        im = (
            sweep(between(mine, 577), between(orig, min(K.horig(t), 577)), float(ease((t - S["orig"]) / 0.45)), 1)
            if t < S["orig"] + 0.5
            else between(orig, min(K.horig(t), 577))
        )
    elif t < S["fly"]:
        im = SV.frame(t)
        a = one(soft((t - S["solve"] - 0.5) / 0.4))
        im = SV.curves(im, K.solve(t), a)
        if t < S["solve"] + 0.5:
            im = sweep(between(orig, 577), im, float(ease((t - S["solve"]) / 0.45)), 1)
    elif t < S["side"]:
        i = int(np.clip(round((t - S["fly"]) * 30), 0, 89))
        im = pic(f"{B}fly/{i:04d}.png")
        u = float(soft((t - S["fly"] - 0.05) / 0.55))
        if u < 1:
            im = mix(SV.frame(S["fly"] - 1e-3), im, u)
    elif t < S["foam"]:
        im = side(t)
    elif t < S["layer"]:
        im = top(t)
        im = sweep(side(S["foam"] - 1e-3), im, float(ease((t - S["foam"]) / 0.5)), 1) if t < S["foam"] + 0.5 else im
    elif t < S["last"]:
        im = layers(t)
        im = sweep(top(S["layer"] - 1e-3), im, float(ease((t - S["layer"]) / 0.5)), 1) if t < S["layer"] + 0.5 else im
    elif t < S["end"]:
        im = between(mine, min(394 + (t - S["last"]) * K.CL, 573.4))
        im = sweep(layers(S["last"] - 1e-3), im, float(ease((t - S["last"]) / 0.45)), 1) if t < S["last"] + 0.5 else im
        im = mix(im, BACKS, float(soft((t - S["end"] + 0.35) / 0.35)))
    else:
        im = endcard(t)
    return np.clip(labels(np.array(im, f32), t), 0, 1)


if __name__ == "__main__":
    c = sys.argv[1]
    put = lambda im: (im[..., ::-1] * 255 + 0.5).astype(np.uint8)
    if c == "still":
        [cv2.imwrite(sys.argv[3] % q.replace(".", "_"), put(picture(float(q))), [1, 93]) for q in sys.argv[2].split(",")]
    elif c == "sheet":
        L = [cv2.resize(put(picture(float(q))), (640, 360), interpolation=cv2.INTER_AREA) for q in sys.argv[3].split(",")]
        L += [L[-1] * 0] * (-len(L) % 3)
        cv2.imwrite(sys.argv[2], np.vstack([np.hstack(L[i : i + 3]) for i in range(0, len(L), 3)]), [1, 92])
    elif c == "part":
        a, b, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        p = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", *yuv.ARGS_IN(W, H, "30"), "-c:v", "libx264", "-preset", "veryfast", "-crf", "8", *yuv.ARGS_OUT, out],
            stdin=subprocess.PIPE,
        )
        t0 = time.time()
        for i in range(a, b):
            p.stdin.write(yuv.i420((picture(i / 30) * 255).astype(f32)[..., ::-1]))
            (print(i, round(time.time() - t0, 1), flush=True) if i % 30 == 0 else None)
        p.stdin.close()
        p.wait()
        print("PART DONE", a, b, flush=True)
    elif c == "join":
        L = sorted(glob.glob(sys.argv[2] + "/[0-9]*.mkv"))
        open(sys.argv[2] + "/list.txt", "w").write("".join(f"file '{os.path.abspath(q)}'\n".replace("\\", "/") for q in L))
        r = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                sys.argv[2] + "/list.txt",
                "-i",
                sys.argv[3],
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                "-crf",
                "15",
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
                "-movflags",
                "+faststart",
                "-c:a",
                "aac",
                "-b:a",
                "256k",
                "-t",
                "46",
                sys.argv[4],
            ],
            capture_output=True,
            text=True,
        )
        print(r.returncode, r.stderr[-500:])
