"""Breakdown film: one frozen moment (frame 527) built up in layers -> heavy/bd/layers/0_relief.png ... 6_soft.png (1920 x 1104). Extra renders: the water alone without foam, the water alone with foam."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["DOWN"] = "1"
import sys, subprocess, glob, numpy as np, cv2

FL = 527
B = HEAVY + "bd/"
P = PYTHON
BL = BLENDER
os.chdir(PROJ)
os.makedirs(B + "layers", exist_ok=True)


def run(*a):
    r = subprocess.run(a, capture_output=True, text=True, errors="replace")
    print(a[1:4], r.returncode, (r.stdout + r.stderr)[-400:] if r.returncode else "ok", flush=True)


if not os.path.exists(B + f"lay_b/{FL:04d}.exr"):
    run(P, "src/wmesh.py", str(FL), (HEAVY + "full/d2"), B + "geo_l", "1920")
    os.makedirs(B + "geo_l0", exist_ok=True)
    for fn in glob.glob(B + "geo_l/*.npz"):
        z = dict(np.load(fn, allow_pickle=True))
        n = os.path.basename(fn)
        if n.startswith("deck"):
            continue
        if "foam" in z:
            z["foam"] = 0 * z["foam"]
        if "glow" in z:
            z["glow"] = 0 * z["glow"]
        np.savez(B + "geo_l0/" + n, **z)
    for g, o in (("geo_l0", "lay_a"), ("geo_l", "lay_b")):
        run(BL, "-b", "--factory-startup", "-P", "src/render.py", "--", str(FL), "1920", "48", B + o, "geo=" + B + g, "ship=none")
        open(B + f"{o}/{FL:04d}.new", "w").close()  # rendered with the shake of the phone, not to be turned again
import torch

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import comp, final, soft, seacam
from glass import Glass

srgb = lambda t: (comp.srgb(t).clamp(0, 1) * 255).cpu().numpy()[..., ::-1]
save = lambda n, a: cv2.imwrite(f"{B}layers/{n}.png", np.clip(a, 0, 255).astype(np.uint8), [16, 3])
SIM = HEAVY + "full/d2"
C, Z, I = comp.load(B + f"lay_a/{FL:04d}.exr")
H, W = Z.shape
k = W / 626
yy, xx = torch.meshgrid(torch.arange(H, device="cuda").float(), torch.arange(W, device="cuda").float(), indexing="ij")
vx, vy = (xx + 0.5) / k - 0.5 - 312.5, (yy + 0.5) / k - 0.5 - 179.5
q = torch.stack([vx / 506.6 * Z, vy / 506.6 * Z, Z], -1)
dx = torch.zeros_like(q)
dy = torch.zeros_like(q)
dx[:, 1:-1] = q[:, 2:] - q[:, :-2]
dy[1:-1] = q[2:] - q[:-2]
n = torch.cross(dx, dy, dim=-1)
n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-9)
eye, A, S, M = seacam.cam(FL)
nw = n @ torch.tensor(A, device="cuda").float()
nw = nw * torch.sign(nw[..., 2:])
L = torch.tensor([-0.25, 0.55, 0.55], device="cuda")
L = L / L.norm()
lam = (nw @ L).clamp(0, 1)
fr = (1 - (-(n * (q / q.norm(dim=-1, keepdim=True).clamp(min=1e-6))).sum(-1)).abs()) ** 3
col = torch.tensor([0.20, 0.235, 0.26], device="cuda") * (0.18 + 1.25 * lam[..., None]) + 0.05 * fr[..., None]
T = torch.exp(-(Z - 55).clamp(min=0) / 150.0)[..., None]
bg = torch.tensor([0.013, 0.017, 0.023], device="cuda")
ok = ((Z > 0) & (Z < 900))[..., None].float()
save("0_relief", srgb((col * T + bg * (1 - T)) * ok + bg * (1 - ok)))
full = comp.LOOK
comp.NOWHITE = True
os.environ["NOBROAD"] = "1"
comp.LOOK = "l"
wat = srgb(comp.scene(B + "lay_a", SIM, FL))
save("1_water", wat)
comp.LOOK = full.replace("i", "")
foa = srgb(comp.scene(B + "lay_b", SIM, FL))
os.environ["NOBROAD"] = "0"
shi = srgb(comp.scene((HEAVY + "r1920/d2"), SIM, FL))
save("3_ship", shi)
# where the ship will stand the white water of the clip is not known (the ship hides it): there the hollow in the water that the hull has pressed, in the colours of the dark water around it
I2 = comp.load(f"{HEAVY}r1920/d2/{FL:04d}.exr")[2].cpu().numpy()
m = ((I2 > 1.5) & (I2 < 2.5)).astype(np.uint8) if I2.max() >= 2 else (I2 > 0.5).astype(np.uint8)
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))
m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
np.save(B + "shipmask.npy", m)
m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 20.0)
dark = (foa.max(-1) < 135) & (m < 0.02) & (np.arange(foa.shape[0])[:, None] > 330)
w2 = wat.astype(np.float32)
w2 = (w2 - w2[dark].mean(0)) * (foa[dark].std(0) / w2[dark].std(0)).clip(0.7, 1.3) + foa[dark].mean(0)
save("2_foam", foa * (1 - m[..., None]) + w2 * m[..., None])
comp.NOWHITE = False
comp.LOOK = full
shot = lambda: comp.scene((HEAVY + "r1920/d2"), SIM, FL)
win = lambda s: (Glass(1920).shoot(FL, s) * 255).cpu().numpy()[..., ::-1]
os.environ["FINE"] = "1"
s = shot()
save("4_spray", srgb(s))
save("5_window", win(s))
os.environ["FINE"] = "0"
v = win(shot())
m = soft.picture(v.astype(np.float32))
save("6_soft", cv2.resize(m, (1920, H), interpolation=cv2.INTER_CUBIC))
print("LAYERS DONE", flush=True)
