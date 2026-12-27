"""Optical flow of the sea between frames k and k+gap (RAFT at double size, forward and backward), kept on a coarse grid. -> ref/flow_a.npz : k, uv [K, gy, gx, 2], ok [K, gy, gx]
python flow.py first last step gap name"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, time, cv2, numpy as np, torch
from torchvision.models.optical_flow import raft_large, Raft_Large_Weights

a, b, st, gap = map(int, sys.argv[1:5])
R = PROJ
net = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).cuda().eval()
W, H = 1248, 720


def im(k):
    x = cv2.imread(R + f"ref/f/{k + 1:04d}.png")
    x = cv2.resize(x, (W, H), interpolation=cv2.INTER_CUBIC)
    g = cv2.createCLAHE(3, (6, 6)).apply(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY))
    return torch.tensor(np.repeat(g[None], 3, 0)).float()[None].cuda() / 127.5 - 1


K = list(range(a, b - gap, st))
sx, sy = 626 / W, 360 / H
gx, gy = np.arange(4, 626, 8), np.arange(4, 360, 8)
mx, my = np.meshgrid(gx, gy)
g = torch.tensor(np.stack([(mx / sx) / (W - 1) * 2 - 1, (my / sy) / (H - 1) * 2 - 1], -1)).float().cuda()[None]
yy, xx = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing="ij")
yy, xx = yy.cuda(), xx.cuda()
U, O = [], []
t = time.time()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    for k in K:
        A, B = im(k), im(k + gap)
        f = net(torch.cat([A, B]), torch.cat([B, A]), num_flow_updates=12)[-1].float()
        fw, bw = f[:1], f[1:]
        q = torch.stack([(xx + fw[0, 0]) / (W - 1) * 2 - 1, (yy + fw[0, 1]) / (H - 1) * 2 - 1], -1)[None]
        back = torch.nn.functional.grid_sample(bw, q.float(), align_corners=True)
        e = (fw + back).norm(dim=1, keepdim=True)
        s = torch.nn.functional.grid_sample(torch.cat([fw, e], 1).float(), g.float(), align_corners=True)[0].permute(1, 2, 0).cpu().numpy()
        U.append(s[..., :2] * [sx, sy])
        O.append(s[..., 2] < 1.5)
np.savez(R + f"ref/flow_{sys.argv[5]}.npz", k=np.array(K), gap=gap, uv=np.array(U, np.float32), ok=np.array(O), gx=gx, gy=gy)
print(len(K), "pairs", round(time.time() - t), "s, consistent share", np.mean(O).round(3))
