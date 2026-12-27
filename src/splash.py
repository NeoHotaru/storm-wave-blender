"""The four smaller splashes at the port side of the bow before the great wave (frames 60-107, 151-183, 195-245, 361-445) and the last one (1236-1300).
Taken from the clip, frame by frame: how much of the water behind it the splash covers (features of some 3 points of the clip and more) and its broad light (fields of some 20 points).
Mine: frayed edges, texture, single drops, the sea and the ship.
 python splash.py measure [a-b]  -> ref/splash.npz      python splash.py show f,f out.jpg"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, numpy as np, cv2

R_ = PROJ
WIN = [(60, 107), (151, 183), (195, 245), (361, 445), (1236, 1300)]
EV_ = (0, 1, 2, (3, 4))
lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
G_ = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)
ramp = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
W3 = np.array([0.114, 0.587, 0.299], np.float32)


def region(f):  # where a splash can stand at all: the corners once read from the clip, widened by 36 points
    import plume

    m = np.zeros((520, 786), np.uint8)
    if f > 1200:
        y, x = np.mgrid[0:360, 0:626]
        return (ramp((y - 114.0) / 16.0) * ramp((470.0 - x) / 30.0)).astype(np.float32)
    for i in range(5):
        k = plume.EV[i]["key"]
        F = sorted(k)
        if not F[0] - 3 <= f <= F[-1] + 14:
            continue
        q = [np.interp(f, F, [k[g][0][j][c] for g in F]) for j in range(4) for c in (0, 1)]
        cv2.fillPoly(m, [np.round(np.array(q).reshape(4, 2) + 80).astype(np.int32)], 1)
        if 232 < f < 246:
            cv2.fillPoly(m, [np.array([(150, 330), (235, 300), (262, 340), (262, 430), (110, 430)]) + 80], 1)
    return G_(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (73, 73))), 8.0)[80:440, 80:706]


def measure(arg=None):
    os.environ["LOOK"] = "dclswp"
    os.environ["DOWN"] = "3"
    os.environ["NOSPLASH"] = "1"
    import yuv, torch, comp, final, seamask, plume
    from glass import Glass
    from wsplat import blurk

    comp.white = lambda *a, **k: []
    rd = yuv.Reader(R_ + "ref/orig.mp4")
    G = Glass(640)
    G.bare = True
    G.dr = {k: v[:0] for k, v in G.dr.items()}
    G.dark = lambda f: torch.zeros(G.H, G.W, device="cuda")
    G.armlight = 0.0
    O = dict(f=[], a=[], C=[])
    ptc = np.load(R_ + "ref/patch.npz")
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    F = [f for a, b in WIN for f in range(a, b + 1)]
    if arg:
        a, b = map(int, arg.split("-"))
        F = [f for f in F if a <= f <= b]
    for f in F:
        v = rd(f)[:360, :626].astype(np.float32)
        sh = seamask.mask(f, 1)
        ok = (~sh).astype(np.float32)
        reg = region(f)
        with torch.no_grad():
            dry = np.clip((G.shoot(f, final.scene((HEAVY + "r1920"), f), grain=0.0) * 255).cpu().numpy()[..., ::-1], 0, 255)
            fl = [
                torch.tensor(lin(G.shoot(f, torch.full((G.H, G.W, 3), q, device="cuda"), grain=0.0).cpu().numpy()), device="cuda").float()
                for q in (0.15, 0.45)
            ]
        dry = cv2.resize(dry, (626, 360), interpolation=cv2.INTER_AREA).astype(np.float32)
        g_ = (fl[1] - fl[0]) / 0.30
        ve = fl[0] - g_ * 0.15
        sm = lambda t: cv2.resize(blurk(t.permute(2, 0, 1)[None], 9.0)[0].permute(1, 2, 0).cpu().numpy(), (626, 360))
        g_, ve = sm(g_), sm(ve)
        fill = lambda q, s: q * ok + (1 - ok) * G_(q * ok, s) / np.maximum(G_(ok, s), 1e-3)
        lum = lambda c: fill(lin(c / 255.0).astype(np.float32) @ W3, 5.0)
        op = lambda q: G_(cv2.morphologyEx(G_(q, 0.6), cv2.MORPH_OPEN, el), 0.7)
        big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        Lc, Lm = op(lum(v)), G_(
            cv2.morphologyEx(G_(lum(dry), 0.8), cv2.MORPH_OPEN, big), 5.0
        )  # thin threads of foam are not spray; behind the spray counts the water, not the lumps of foam on it
        if f > 1200:
            rw = np.array(
                [
                    (
                        np.percentile(Lm[max(0, y - 12) : y + 13][ok[max(0, y - 12) : y + 13] > 0.5], 25)
                        if (ok[max(0, y - 12) : y + 13, :460] > 0.5).sum() > 400
                        else np.nan
                    )
                    for y in range(360)
                ]
            )
            g9 = np.isfinite(rw)
            rw = np.interp(np.arange(360), np.where(g9)[0], rw[g9])
            Lm = np.minimum(
                Lm, cv2.GaussianBlur(rw.astype(np.float32)[:, None], (1, 0) if False else (1, 49), 8.0).reshape(360, 1)
            )  # the last splash stands over wide white wash: dark water of the same row counts
        if 150 < f < 239:
            i = int(np.clip(np.searchsorted(ptc["f"], f), 0, len(ptc["f"]) - 1))
            pm = ramp((G_(cv2.resize(ptc["m"][i].astype(np.float32) / 255, (626, 360)), 0.8) - 0.35) / 0.4) * float(np.interp(f, [227, 232], [1, 0]))
        else:
            pm = 0.0
        w = reg * ok * (1 - pm)
        top = np.percentile(Lc[w > 0.5], 98.5) if (w > 0.5).sum() > 200 else 0.5
        C0 = max(float(top), float(lin(np.array(196 / 255.0))))
        wC = w * ramp((Lc - 0.55 * C0) / (0.35 * C0))
        cl = lin(v / 255.0).astype(np.float32)
        flat = cl[(wC > 0.5)].mean(0) if (wC > 0.5).sum() > 60 else np.full(3, C0, np.float32) * [1.03, 1.0, 0.97]
        flat = flat * (C0 / float(flat @ W3)) if float(flat @ W3) < C0 * 0.8 else flat
        n = G_(wC, 18.0)
        C = np.stack([(G_(cl[..., c] * wC, 18.0) + 0.03 * flat[c]) / (n + 0.03) for c in range(3)], -1)
        LC = C @ W3
        a = np.clip((Lc - Lm) / np.maximum(LC - Lm, 0.06), 0, 1.02)
        a = cv2.morphologyEx(a.astype(np.float32), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) if f > 1200 else a
        a = np.clip((a - 0.05) / 0.93, 0, 1) * reg * (1 - pm) * (ramp((np.arange(360)[:, None] - 203.0) / 14.0) if f < 190 and f > 140 else 1.0)
        nc, lb, st, _ = cv2.connectedComponentsWithStats((a > 0.07).astype(np.uint8))
        nr = set(np.unique(lb[cv2.dilate(sh.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0]))
        bad = [j for j in range(1, nc) if st[j][4] < 600 and j not in nr]
        a = a * (1 - G_(cv2.dilate(np.isin(lb, bad).astype(np.uint8), np.ones((9, 9), np.uint8)), 1.5)) if bad else a
        C = ((C[..., ::-1] - ve) / np.maximum(g_, 0.05)).clip(0.004, 2.0)
        O["f"].append(f)
        O["a"].append((a * 255).round().astype(np.uint8))
        O["C"].append(cv2.resize(C.astype(np.float32), (32, 18), interpolation=cv2.INTER_AREA).astype(np.float16))
        if f % 10 == 0:
            print(f, "C0 %.2f" % C0, "cover %.0f" % a.sum(), flush=True)
    O = {k: np.stack(v) if k != "f" else np.array(v) for k, v in O.items()}
    for a, b in WIN:  # tone: calm over time, the places not
        i = (O["f"] >= a) & (O["f"] <= b)
        if i.sum() > 6:
            from scipy.ndimage import gaussian_filter1d as gf

            O["C"][i] = gf(O["C"][i].astype(np.float32), 2.0, axis=0, mode="nearest")
    fn = R_ + "ref/splash.npz"
    if arg and os.path.exists(fn):
        z = dict(np.load(fn))
        kp = ~np.isin(z["f"], O["f"])
        O = {k: np.concatenate([z[k][kp], O[k]]) for k in O}
        i = np.argsort(O["f"])
        O = {k: v[i] for k, v in O.items()}
    np.savez_compressed(fn, **O)
    print("written", len(O["f"]))


_c = {}
PA = dict(fr=0.13, wd=0.50, tex=0.030, fine=0.008, op=0.97, ve=0.07)
PA.update({k: float(v) for k, v in (q.split(":") for q in os.environ.get("SPLASH", "").split(",") if q)})


def win(f):
    return max(
        float(np.interp(f, [a - 1, a + 1, b - 1, b + 1] if b < 1300 else [a - 1, a + 1, b + 1, b + 2], [0.0, 1.0, 1.0, 0.0])) for a, b in WIN
    )  # share of the splash that comes from here


def on(f):
    if os.environ.get("NOSPLASH") == "1" or not os.path.exists(R_ + "ref/splash.npz"):
        return 0.0
    return win(f)


def paint(out, shp, f, kk):
    """out: linear picture with sea and ship; returns it with the splash beside the bow"""
    en = on(f)
    if en <= 0:
        return out
    import torch, sealook as SL, wsplat, crest

    TF = torch.nn.functional
    sm = SL.sm
    D = out.device
    H, W = shp.shape
    if "z" not in _c:
        _c["z"] = dict(np.load(R_ + "ref/splash.npz"))
    z = _c["z"]
    i = np.where(z["f"] == int(round(f)))[0]
    if not len(i):
        return out
    i = int(i[0])
    a = z["a"][i].astype(np.float32) / 255
    if a.max() < 0.03:
        return out
    t3 = lambda v: torch.tensor(np.asarray(v, np.float32), device=D)
    yy, xx = torch.meshgrid(torch.arange(H, device=D).float(), torch.arange(W, device=D).float(), indexing="ij")
    x6, y6 = (xx + 0.5) / kk - 0.5, (yy + 0.5) / kk - 0.5
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    lo, hi, g = G_(cv2.erode(a, k9), 4.0), G_(cv2.dilate(a, k9), 4.0), G_(a, 3.6)
    S = lambda m, u, v, **kw: TF.grid_sample(
        m, torch.stack([(u + 0.5) / m.shape[3] * 2 - 1, (v + 0.5) / m.shape[2] * 2 - 1], -1)[None], align_corners=False, padding_mode="border", **kw
    )[0]
    q = S(t3(np.stack([a, lo, hi, g]))[None], x6, y6, mode="bicubic").clamp(0, 1)
    a, lo, hi, g = q
    T = z["C"][i].astype(np.float32)
    C = (
        S(t3(T).permute(2, 0, 1)[None], (x6 + 0.5) / 626 * T.shape[1] - 0.5, (y6 + 0.5) / 360 * T.shape[0] - 0.5, mode="bicubic")
        .permute(1, 2, 0)
        .clamp(min=1e-3)
    )
    u, v = x6 + 2.4 * f, y6 - 1.1 * f
    nn = lambda sx, sy, o=0.0: crest.nz(u / sx + o, v / sy + 1.7 * o)
    ro = lambda c_, s_, sx, sy, o: crest.nz((u * c_ + v * s_) / sx + o, (v * c_ - u * s_) / sy + 1.7 * o)
    n1 = 0.62 * nn(83.0, 71.0) + 0.36 * ro(0.83, 0.56, 47.0, 41.0, 0.3) + 0.36 * ro(0.45, -0.89, 39.0, 44.0, 0.55)
    n2 = nn(190.0, 150.0, 0.6)
    n3 = 0.7 * ro(0.78, 0.62, 31.0, 28.0, 0.8) + 0.7 * ro(
        0.52, -0.85, 26.0, 29.0, 0.15
    )  # turned against each other, so that no tile of the noise can be seen;       # my own noise, drifts aft and falls with the spray
    r = (hi - lo).clamp(min=0.05)
    s = lo + r * sm(((a - lo) / r + PA["fr"] * (0.7 * n1 + 0.35 * n3) - 0.5) / PA["wd"] + 0.5)
    E = sm((wsplat.blurk((a - g).abs()[None, None], 2.0 * kk)[0, 0] - 0.05) / 0.11)
    q = a + (s - a) * E
    q = (q + PA["ve"] * (0.8 * n1 + 0.25 * n3) * 4 * q * (1 - q)).clamp(0, 1) * PA[
        "op"
    ]  # crisp where the clip has an outline, soft where it is a veil
    sh = wsplat.blurk(shp[None, None], 0.5 * kk)[0, 0]
    q = (q * en * (1 - sh))[..., None]
    return out * (1 - q) + C * (1 + PA["tex"] * n2 + PA["fine"] * n3 + 0.5 * PA["tex"] * n1)[..., None] * q


def near(f, H, W, kk):  # share by which the pale patches of foam step back on the port side of the splash
    import torch

    if on(f) <= 0:
        return torch.zeros((H, W), device="cuda")
    if "z" not in _c:
        _c["z"] = dict(np.load(R_ + "ref/splash.npz"))
    z = _c["z"]
    i = np.where(z["f"] == int(round(f)))[0]
    o = np.zeros((360, 626), np.float32)
    if len(i) and on(f) > 0:
        a = z["a"][int(i[0])].astype(np.float32) / 255
        w = (a > 0.6) * 1.0
        if w.sum() > 40:
            xc = float((w * np.arange(626)[None]).sum() / w.sum())
            o = (
                G_(cv2.dilate((a > 0.12).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))), 9.0)
                * ramp((xc - np.arange(626)[None]) / 26.0)
                * float(np.interp(f, [199, 206, 238, 242], [0, 1, 1, 0]))
            )
    o = torch.tensor(np.asarray(o, np.float32), device="cuda")[None, None]
    o = torch.nn.functional.interpolate(o, (int(round(360 * kk)), int(round(626 * kk))), mode="bilinear", align_corners=False)[0, 0].clamp(0, 1)
    return torch.nn.functional.pad(o, (0, max(0, W - o.shape[1]), 0, max(0, H - o.shape[0])))[:H, :W]


def show(fs, o):
    z = np.load(R_ + "ref/splash.npz")
    import yuv

    rd = yuv.Reader(R_ + "ref/orig.mp4")
    T = []
    for f in sorted(int(q) for q in fs.split(",")):
        i = int(np.where(z["f"] == f)[0][0])
        v = rd(f)[180:360, 0:340].copy()
        cv2.putText(v, str(f), (5, 16), 0, 0.5, (0, 255, 255), 1)
        T.append(np.hstack([v, cv2.cvtColor(z["a"][i][180:360, 0:340], cv2.COLOR_GRAY2BGR)]))
    while len(T) % 3:
        T.append(T[-1] * 0)
    cv2.imwrite(o, np.vstack([np.hstack(T[i : i + 3]) for i in range(0, len(T), 3)]), [1, 92])


if __name__ == "__main__":
    sys.path[:0] = [R_ + "src"]
    sys.path.append((PROJ + "src"))
    dict(measure=measure, show=show)[sys.argv[1]](*sys.argv[2:])
