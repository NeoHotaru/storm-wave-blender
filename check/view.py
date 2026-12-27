"""Quick look at the running water from the phone: ray marching of the particle density, the wave set outside of the box, the ship's distance field. Viewer(F).shot(frame) -> BGR picture."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np

sys.path.insert(0, (PROJ + "src"))
from flip import *
from flip import tri
import cv2
from scipy.spatial.transform import Rotation as Ro


@wp.kernel
def k_emap(em: wp.array2d(dtype=wp.vec3), o: wp.vec3, h: float, kx: fa, ky: fa, ph: fa, A: fa, B: fa, n: int):
    i, j = wp.tid()
    em[i, j] = w_eta(o[0] + float(i) * h, o[1] + float(j) * h, kx, ky, ph, A, B, n)


@wp.func
def emap(em: wp.array2d(dtype=wp.vec3), x: float, y: float, o: wp.vec3, h: float):
    a = wp.clamp((x - o[0]) / h, 0.0, float(em.shape[0]) - 1.01)
    b = wp.clamp((y - o[1]) / h, 0.0, float(em.shape[1]) - 1.01)
    i = int(a)
    j = int(b)
    f = a - float(i)
    g = b - float(j)
    return wp.lerp(wp.lerp(em[i, j], em[i + 1, j], f), wp.lerp(em[i, j + 1], em[i + 1, j + 1], f), g)


@wp.kernel
def k_ray(
    img: wp.array2d(dtype=wp.vec3),
    dep: wp.array2d(dtype=float),
    eye: wp.vec3,
    M: wp.mat33,
    f: float,
    cx: float,
    cy: float,
    rs: f3,
    mc: wp.array3d(dtype=wp.vec2),
    o: wp.vec3,
    dx: float,
    m: float,
    em: wp.array2d(dtype=wp.vec3),
    eo: wp.vec3,
    eh: float,
    S: wp.vec3,
    Rt: wp.mat33,
    G: wp.vec3,
    sd: f3,
    so: wp.vec3,
    sh: float,
    haze: float,
):
    v, u = wp.tid()
    d = wp.normalize(M * wp.vec3((float(u) - cx) / f, (float(v) - cy) / f, 1.0))
    ds0 = Rt * d
    t = float((0.68 - to_ship(eye, S, Rt, G)[0]) / wp.max(ds0[0], 0.2))
    hit = int(0)
    nx = rs.shape[0]
    ny = rs.shape[1]
    nz = rs.shape[2]
    a = o + wp.vec3(m, m, m)
    b = o + dx * wp.vec3(float(nx), float(ny), float(nz)) - wp.vec3(m, m, 0.5)
    last = float(0.0)
    inb = int(0)
    for i in range(900):
        x = eye + t * d
        s = s_sdf(to_ship(x, S, Rt, G), sd, so, sh)
        if s < 0.02:
            hit = 1
            break
        st = s
        ins = x[0] > a[0] and x[1] > a[1] and x[0] < b[0] and x[1] < b[1]
        if ins and x[2] < b[2] and x[2] > a[2]:
            r = tri(rs, (x - o) / dx - wp.vec3(0.5, 0.5, 0.5))
            if r > 0.5:
                hit = 2
                inb = 1
                break
            st = wp.min(st, wp.max(0.12 * dx, (0.5 - r) * 1.6 * dx))
        elif not ins:
            e = emap(em, x[0], x[1], eo, eh)
            h = x[2] - e[0]
            if h < 0.02:
                hit = 2
                inb = 0
                break
            st = wp.min(st, wp.max(0.05, h * 0.5))
        else:
            st = wp.min(st, 0.5)
        t += st
        if t > 900.0:
            break
    sky = wp.vec3(0.80, 0.81, 0.83)
    c = sky
    dep[v, u] = t
    if hit == 1:
        x = eye + t * d
        qs = to_ship(x, S, Rt, G)
        ep = 0.08
        ns = wp.normalize(
            wp.vec3(
                s_sdf(qs + wp.vec3(ep, 0.0, 0.0), sd, so, sh) - s_sdf(qs - wp.vec3(ep, 0.0, 0.0), sd, so, sh),
                s_sdf(qs + wp.vec3(0.0, ep, 0.0), sd, so, sh) - s_sdf(qs - wp.vec3(0.0, ep, 0.0), sd, so, sh),
                s_sdf(qs + wp.vec3(0.0, 0.0, ep), sd, so, sh) - s_sdf(qs - wp.vec3(0.0, 0.0, ep), sd, so, sh),
            )
        )
        c = wp.vec3(0.45, 0.45, 0.48) * (0.55 + 0.45 * ns[2])
    if hit == 2:
        x = eye + t * d
        n = wp.vec3(0.0, 0.0, 1.0)
        w = 0.0
        if inb == 1:
            g = (x - o) / dx - wp.vec3(0.5, 0.5, 0.5)
            n = -wp.normalize(
                wp.vec3(
                    tri(rs, g + wp.vec3(1.0, 0.0, 0.0)) - tri(rs, g - wp.vec3(1.0, 0.0, 0.0)),
                    tri(rs, g + wp.vec3(0.0, 1.0, 0.0)) - tri(rs, g - wp.vec3(0.0, 1.0, 0.0)),
                    tri(rs, g + wp.vec3(0.0, 0.0, 1.0)) - tri(rs, g - wp.vec3(0.0, 0.0, 1.0)),
                )
            )
            q = mc[wp.clamp(int(g[0] + 0.5), 0, nx - 1), wp.clamp(int(g[1] + 0.5), 0, ny - 1), wp.clamp(int(g[2] + 0.5), 0, nz - 1)]
            w = q[1] / wp.max(q[0], 1.0)
        else:
            e = emap(em, x[0], x[1], eo, eh)
            n = wp.normalize(wp.vec3(-e[1], -e[2], 1.0))
        co = wp.clamp(-wp.dot(n, d), 0.0, 1.0)
        F = 0.02 + 0.98 * wp.pow(1.0 - co, 5.0)
        up = wp.clamp(0.5 + 0.5 * n[2], 0.0, 1.0)
        c = wp.lerp(wp.vec3(0.05, 0.13, 0.18) * (0.6 + 0.6 * up), sky, wp.min(F, 0.7))
        w = wp.clamp(w * 1.6, 0.0, 1.0)
        c = wp.lerp(c, wp.vec3(0.86, 0.89, 0.90) * (0.72 + 0.28 * up), w)
    if hit > 0:
        c = wp.lerp(sky, c, wp.exp(-t / haze))
    img[v, u] = c


class Viewer:
    def __init__(s, F, W=626):
        s.F = F
        s.W, s.H = W, W * 360 // 626 // 2 * 2
        s.img = wp.zeros((s.H, s.W), dtype=wp.vec3, device=DEV)
        s.dep = wp.zeros((s.H, s.W), dtype=wp.float32, device=DEV)
        s.em = wp.zeros((900, 800), dtype=wp.vec3, device=DEV)

    def cam(s, f):
        m = s.F.mo
        S, R3 = s.F.ship(f)
        c = np.array([np.interp(f, m["q"], m["cam"][:, j]) for j in range(6)])
        M = Ro.from_rotvec(c[:3]).as_matrix() @ m["M0"]
        return S + R3 @ (m["E0"] + c[3:] - m["G"]), R3 @ M.T

    def shot(s, f):
        F = s.F
        eye, M = s.cam(f)
        eo = wp.vec3(float(eye[0]) - 60, float(eye[1]) - 240, 0.0)
        wp.launch(k_emap, (900, 800), [s.em, eo, 0.6] + F.we, device=DEV)
        k = s.W / 626
        r = F.rs2 = getattr(F, "rs2", None) or wp.zeros_like(F.rs)
        wp.launch(k_smooth, F.d, [F.rs, r], device=DEV)
        wp.launch(
            k_ray,
            (s.H, s.W),
            [
                s.img,
                s.dep,
                wp.vec3(*eye),
                wp.mat33(*M.ravel()),
                float(F.mo["f"]) * k,
                312.5 * k + (k - 1) / 2,
                179.5 * k + (k - 1) / 2,
                r,
                F.mc,
                F.o,
                F.dx,
                F.nb * F.dx + F.dx,
                s.em,
                eo,
                0.6,
                F.S,
                F.Rt,
                F.G,
                F.sd,
                F.so,
                F.sh,
                420.0,
            ],
            device=DEV,
        )
        return (np.clip(s.img.numpy(), 0, 1) ** (1 / 1.0) * 255).astype(np.uint8)[..., ::-1].copy()


def pair(im, f):
    o = cv2.imread(f"{PROJ}ref/f/{f + 1:04d}.png")
    im = cv2.resize(im, (626, 360), interpolation=cv2.INTER_AREA)
    [cv2.putText(q, str(f), (8, 20), 0, 0.6, (0, 0, 255), 2) for q in (o, im)]
    return np.hstack([o, im])


if __name__ == "__main__":  # python view.py dx f0 f1 out.jpg nudge show,show,... [sdf] [video.mp4]
    dx, f0, f1, out, nu = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], float(sys.argv[5])
    show = [int(v) for v in sys.argv[6].split(",")]
    sdf = sys.argv[7] if len(sys.argv) > 7 else (HEAVY + "ship/sdf_block.npz")
    F = Flip(dx, (-6, 64, -26, 26, -14.5, 17), sdf=sdf)
    F.start(f0)
    F.nudge = lambda f: 2.5 * np.clip((nu - f) / 10, 0, 1)
    V = Viewer(F)
    O = []
    t = time.time()
    vid = cv2.VideoWriter(sys.argv[8], cv2.VideoWriter_fourcc(*"mp4v"), 29.921, (1252, 360)) if len(sys.argv) > 8 else None
    for f in range(f0, f1 + 1):
        if f > f0 and (f in show or vid):
            im = pair(V.shot(f), f)
            (O.append(im) if f in show else None)
            (vid.write(im) if vid else None)
        F.step(0.5)
        F.step(0.5)
        F.aerate(1.0)
    cv2.imwrite(out, np.vstack([np.hstack(O[i : i + 2]) for i in range(0, len(O) - len(O) % 2, 2)]), [1, 88])
    print("time", round(time.time() - t, 1), "n", F.n / 1e6, "volume", (F.vol[0] / F.vol[1]).round(3))
