"""Second look at the foam maps: my own finished picture of every 8th frame beside the original; what is still missing (white cover, green light of bubbly water) goes back onto the water, in the label coordinates of the simulation.
python fm_resid.py render [a|b]            water + Blender at 626 px for all slices of the map -> heavy/r_fm, heavy/lab
python fm_resid.py solve a|b [gain=.9]     -> heavy/tex/fm_<a|b>.npz (the version before goes to fm_<a|b>_v<n>.npz)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["DOWN"] = "1"
os.environ["NOWHITE"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, time, glob, subprocess, shutil, numpy as np, cv2

sys.path.insert(0, (PROJ + "src"))
R = PROJ
P, BL = PYTHON, BLENDER
OUT, GEO, LAB = (HEAVY + "r_fm"), (HEAVY + "geo_fm"), (HEAVY + "lab")
opt = dict(x.split("=") for x in sys.argv[1:] if "=" in x)
arg = [x for x in sys.argv[1:] if "=" not in x]
run = lambda f: "a" if f < 334 else "b" if f < 395 else "c" if f < 450 else "d2" if f < 572 else "e1" if f < 1048 else "e"


def bad(f):
    return any(a <= f <= b for a, b in ((68, 73), (88, 93), (218, 223), (238, 243), (343, 348), (362, 366), (514, 800), (879, 984)))


SL = dict(a=[f for f in range(0, 513, 8) if not bad(f)], b=[f for f in range(784, 1297, 8) if not bad(f)])
KEEP = int(opt.get("keep", 99999))  # keep=1040: slices from there on stay as they are (run e1: only 784-1032 is measured again)
if KEEP < 9999:
    SL["b"] = [f for f in SL["b"] if f < KEEP]
if arg[0] == "render":
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(LAB, exist_ok=True)
    fr = [f for n in (arg[1:] or ["a", "b"]) for f in SL[n]]
    t0 = time.time()
    env = dict(os.environ, LAB=LAB)
    if "only" in opt:
        fr = [int(x) for x in opt["only"].split(",")]
    for r in ("a", "b", "c", "d2", "e1", "e"):
        q = [f for f in fr if run(f) == r]
        for i in range(0, len(q), 30):
            L = ",".join(map(str, q[i : i + 30]))
            s = subprocess.run(
                [P, "src/wmesh.py", L, f"{HEAVY}full/{r}", GEO, "626"], capture_output=True, text=True, errors="replace", env=env, cwd=R
            )
            if s.returncode:
                print("WMESH FAILED", (s.stdout + s.stderr)[-1500:])
                sys.exit(1)
            t1 = time.time()
            s = subprocess.run(
                [BL, "-b", "--factory-startup", "-P", "src/render.py", "--", L, "626", "8", OUT, f"geo={GEO}"],
                capture_output=True,
                text=True,
                errors="replace",
                cwd=R,
            )
            for g in glob.glob(f"{GEO}/*.npz"):
                os.remove(g)  # own surfaces of this step
            print(
                r,
                L[:40],
                "...",
                round(time.time() - t0),
                "s",
                "" if all(os.path.getmtime(f"{OUT}/{f:04d}.exr") > t0 for f in q[i : i + 30]) else "PICTURES MISSING " + s.stdout[-800:],
                flush=True,
            )
    sys.exit()
if arg[0] == "zero":  # empty maps: the clean water is the first picture
    for n in ("b" if KEEP < 9999 else "ab"):
        FN = f"{HEAVY}tex/fm_{n}.npz"
        z = np.load(FN)
        v = 1
        while os.path.exists(FN.replace(".npz", f"_v{v}.npz")):
            v += 1
        shutil.copy(FN, FN.replace(".npz", f"_v{v}.npz"))
        k_ = (z["J"] >= KEEP)[:, None, None]
        np.savez_compressed(
            FN, C=k_ * z["C"], B=k_ * z["B"], K=np.where(k_, z["K"], 255).astype(np.uint8), J=z["J"], x0=z["x0"], y0=z["y0"], h=z["h"]
        )
        print("empty map", n, "version before =", v)
    sys.exit()
import torch, torch.nn.functional as TF, comp, seamask, spraymask
from glass import Glass, GAIN
from foam_measure import SPL

D = "cuda"
tt = lambda a: torch.tensor(np.asarray(a, np.float32), device=D)
lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
n = arg[1]
FN = f"{HEAVY}tex/fm_{n}.npz"
z = np.load(FN)
J, x0, y0, h = z["J"], float(z["x0"]), float(z["y0"]), float(z["h"])
C, B, K = [torch.tensor(z[k]).float() / 255 for k in "CBK"]
NX, NY = C.shape[1:]
gain = float(opt.get("gain", 0.9))
G = Glass(626)
G.bare = True


def gauss2(a, sg):
    r = int(3 * sg + 1)
    x = torch.arange(-r, r + 1, device=D).float()
    k = torch.exp(-0.5 * (x / sg) ** 2)
    k = k / k.sum()
    a = TF.pad(a[None, None], (r, r, r, r), mode="replicate")
    return TF.conv2d(TF.conv2d(a, k.view(1, 1, -1, 1)), k.view(1, 1, 1, -1))[0, 0]


bl = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)
dC, dB, V = [torch.zeros(len(J), NX, NY) for _ in range(3)]
st = []
yy, xx = np.mgrid[0:360, 0:626]
t0 = time.time()
for j, f in enumerate(int(q) for q in J):
    fn = f"{OUT}/{f:04d}.exr"
    if f not in SL[n] or not os.path.exists(fn) or not os.path.exists(f"{LAB}/{f:04d}.npy"):
        continue
    im = comp.scene(OUT, f"{HEAVY}full/{run(f)}", f)
    v = G.shoot(f, im, grain=0.0).cpu().numpy()
    v = lin(v).astype(np.float32)
    o = lin(cv2.imread(R + f"ref/f/{f+1:04d}.png")[..., ::-1].astype(np.float32) / 255).astype(np.float32)
    A_, Z, I = [q.cpu().numpy() for q in comp.load(fn)]
    w = comp.load.w.cpu().numpy()
    lab = np.load(f"{LAB}/{f:04d}.npy").astype(np.float32)
    pd = (lab.shape[1] - 626) // 2
    lab = lab[pd : pd + 360, pd : pd + 626]
    sea = (np.abs(I - 1) < 0.5) & np.isfinite(lab[..., 0]) & (Z > 0) & (Z < 230)
    m = seamask.mask(f, 5) | ~sea | (lab[..., 2] > 0.02)
    m |= spraymask.mask(f)
    m |= (xx < 4) | (xx > 621) | (yy < 3) | (yy > 356)
    ok = (~m).astype(np.float32)
    o2 = np.stack([cv2.medianBlur(o[..., i], 5) for i in range(3)], -1) if f > 700 else o
    s = float(opt.get("s", 2.4))
    wt = bl(ok, s)
    bo, bv, bw = [
        bl(q * (ok[..., None] if q.ndim == 3 else ok), s) / (np.maximum(wt, 1e-3)[..., None] if q.ndim == 3 else np.maximum(wt, 1e-3))
        for q in (o2, v, w)
    ]
    good = ok * (wt > 0.5)
    g = np.array([np.interp(f, GAIN[:, 0], GAIN[:, i]) for i in (1, 2, 3)])
    T = np.exp(-np.maximum(Z - 64.4, 0) / 222.0)[..., None]
    tn = {k_: q.cpu().numpy() for k_, q in comp.tone(f).items()}
    near = np.clip(1 - (Z - 32) / 16, 0, 1)[..., None]
    wh = (bw > 0.9) & (good > 0) & (Z < 70)
    W = np.median(bv[wh], 0) if wh.sum() > 150 else 0.74 * g
    W = W * T + np.array([0.599, 0.674, 0.736]) * g * (1 - T)
    a1 = 1.22 * np.maximum(W - bv, 0.02)
    a2 = (
        np.array([0.0367, 0.1595, 0.1773])
        * np.clip(tn["mid"][1] / tn["mid"], 0.7, 1.4)
        * (tn["near"] * near + tn["mid"] * (1 - near))
        * T
        * g
        * (1 - bw[..., None])
    )
    e = 1 / (0.07 + bv)
    Dd = (bo - bv) * e
    a1, a2 = a1 * e, a2 * e
    l1, l2 = 0.06, 0.06
    s11, s12, s22 = (a1 * a1).sum(-1) + l1, (a1 * a2).sum(-1), (a2 * a2).sum(-1) + l2
    r1, r2 = (a1 * Dd).sum(-1), (a2 * Dd).sum(-1)
    dt = s11 * s22 - s12**2
    c = np.clip((r1 * s22 - r2 * s12) / dt, -1, 1)
    b_ = np.clip((r2 * s11 - r1 * s12) / dt, -1, 1)
    c = np.sign(c) * np.maximum(np.abs(c) - 0.008, 0)
    b_ = np.sign(b_) * np.maximum(np.abs(b_) - 0.02, 0)
    i = good > 0
    st.append((f, float(np.abs(np.log((bo[i] + 0.02) / (bv[i] + 0.02))).mean()), float(c[i].mean()), float(b_[i].mean())))
    q = tt(lab[..., :2][i])
    u, u2 = (q[:, 0] - x0) / h - 0.5, (q[:, 1] - y0) / h - 0.5
    fe = np.clip(cv2.distanceTransform((good > 0).astype(np.uint8), cv2.DIST_L2, 3) / 12.0, 0.03, 1)
    wv = tt(fe[i])
    val = torch.stack([tt(c[i]) * wv, tt(b_[i]) * wv, wv, torch.ones(len(q), device=D)])
    acc = torch.zeros(4, NX * NY, device=D)
    i0, i1 = torch.floor(u).long(), torch.floor(u2).long()
    fx, fy = u - i0, u2 - i1
    for a in (0, 1):
        for b in (0, 1):
            X, Y = i0 + a, i1 + b
            k = (X >= 0) & (X < NX) & (Y >= 0) & (Y < NY)
            acc.index_add_(1, (X * NY + Y)[k], (val * ((fx if a else 1 - fx) * (fy if b else 1 - fy)))[:, k])
    acc = acc.view(4, NX, NY)
    out, cov, tru = torch.zeros(2, NX, NY, device=D), torch.zeros(NX, NY, device=D), torch.zeros(NX, NY, device=D)
    for sg in ((0.7, 1.4, 2.8, 5.6, 9.0) if s < 2 else (0.9, 1.8, 3.6, 7.2)):
        q3 = torch.stack([gauss2(a, sg) for a in acc])
        al = (q3[3] / 0.15).clamp(0, 1)
        out += (1 - cov) * al * q3[:2] / q3[2].clamp(min=1e-5)
        tru += (1 - cov) * al * q3[2] / q3[3].clamp(min=1e-4)
        cov = cov + (1 - cov) * al
    dC[j], dB[j], V[j] = out[0].cpu(), out[1].cpu(), tru.cpu()
    if "show" in opt and str(f) in opt["show"].split(","):
        sr = lambda a: (np.clip(a, 0, 1) ** (1 / 2.2) * 255)
        dv = lambda a: np.stack([128 - 0 * a, 128 + 254 * np.clip(a, -0.5, 0.5) * good, 128 - 254 * np.clip(a, -0.5, 0.5) * good], -1)
        cv2.imwrite(R + f"qa/fmr_{f}.jpg", np.vstack([np.hstack([sr(o)[..., ::-1], sr(v)[..., ::-1]]), np.hstack([dv(c), dv(b_)])]), [1, 90])
print(
    "measured",
    len(st),
    "slices",
    round(time.time() - t0, 1),
    "s;  mean |log ratio|",
    round(np.mean([q[1] for q in st]), 4),
    " per slice",
    " ".join(f"{q[0]}:{q[1]:.2f}/{q[2]:+.3f}/{q[3]:+.3f}" for q in st),
)
if "dry" in arg:
    sys.exit()
nC, nB, nK = C.clone(), B.clone(), K.clone()
first = float(C.max()) == 0 or "first" in opt
for j in range(len(J)):  # neighbours in time share what they saw
    if J[j] >= KEEP:
        continue
    K_ = [j + k for k in (-3, -2, -1, 0, 1, 2, 3) if 0 <= j + k < len(J)]
    v_ = torch.stack([V[i] for i in K_]).cuda()
    w_ = torch.tensor([((1.0, 0.06, 0.01, 0.002) if first else (1.0, 0.5, 0.16, 0.05))[abs(i - j)] for i in K_], device=D)[:, None, None] * v_
    c_, b_ = [torch.stack([q[i] for i in K_]).cuda() for q in (dC, dB)]
    nan = torch.where(v_ > 0.3, c_, torch.full_like(c_, float("nan")))
    md = torch.nanmedian(nan, 0).values
    md = torch.nan_to_num(md)
    w_ = (w_ * torch.exp(-0.5 * ((c_ - md).clamp(min=0) / 0.5) ** 2) if not first else w_) + 1e-6 * v_
    a, b, s = (w_ * c_).sum(0).cpu(), (w_ * b_).sum(0).cpu(), w_.sum(0).cpu()
    vv = (v_ * torch.tensor([(1.0, 0.5, 0.16, 0.05)[abs(i - j)] for i in K_], device=D)[:, None, None]).sum(0).cpu()
    a, b = a / s.clamp(min=1e-9), b / s.clamp(min=1e-9)
    s = vv  # drops on the window and other single odd values lose against the slices around them
    q = (s / 0.4).clamp(0, 1)
    nC[j] = (C[j] + gain * q * a).clamp(0, 1)
    nB[j] = (B[j] + gain * q * b).clamp(0, 1)
    nK[j] = q if first else torch.maximum(K[j], q)
for order in (range(1, len(J)), range(len(J) - 2, -1, -1)):  # water that nothing saw in a slice keeps what was seen on it before or after
    for j in order:
        if J[j] >= KEEP:
            continue
        i = j - 1 if order.step > 0 else j + 1
        k_ = (nK[i] * 0.93 - nK[j]).clamp(min=0)
        w_ = k_ / (nK[j] + k_).clamp(min=1e-3)
        nC[j] = nC[j] * (1 - w_) + nC[i] * w_
        nB[j] = nB[j] * (1 - w_) + nB[i] * w_
        nK[j] = nK[j] + k_
v = 1
while os.path.exists(FN.replace(".npz", f"_v{v}.npz")):
    v += 1
shutil.copy(FN, FN.replace(".npz", f"_v{v}.npz"))
q8 = lambda t: (t.numpy() * 255).round().astype(np.uint8)
np.savez_compressed(FN, C=q8(nC), B=q8(nB), K=q8(nK), J=J, x0=x0, y0=y0, h=h)
print(
    "saved, version before =",
    v,
    " mean C",
    round(float(C.mean()), 4),
    "->",
    round(float(nC.mean()), 4),
    " B",
    round(float(B.mean()), 4),
    "->",
    round(float(nB.mean()), 4),
    round(time.time() - t0),
    "s",
)
