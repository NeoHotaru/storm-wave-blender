"""一个文件做一片风暴海面。只要装了 Blender 就能跑（在 5.1.2 上跑过，4.2 以后应该都行），不用再装别的。

    blender -b --factory-startup -P mini_sea.py -- out=sea.png
    blender -b --factory-startup -P mini_sea.py -- out=sea.png seed=12 waves=9 wind=1.3 foam=1.3 roll=-7 haze=330
    blender -b --factory-startup -P mini_sea.py -- out=clip/sea_####.png frames=0:120      # 连续帧，每秒 30 张

做法和大船那部片子一样，只是缩小了：四张 FFT 波浪贴图从 260 米的长浪一直叠到 5 厘米的细纹，
网格按相机铺（近处密、远处疏），水的颜色是从水里透出来的光，泡沫粘在水面上跟着水走，远处盖一层雾。
"""

import bpy, sys, os, math, numpy as np
from mathutils import Matrix

P = dict(
    out="sea.png",
    width="1280",
    samples="64",
    frames="0",  # 0:120 就是连续 121 张，每秒 30 张
    seed="7",  # 换一个数就是另一片海
    waves="7",  # 有效波高，米。3 是大浪，5 到 6 是风暴，9 以上是狂涛
    length="115",  # 最强的那组浪有多长，米
    wind="1.4",  # 细浪的强度。大了水面更碎、更毛
    foam="1.0",  # 白沫的多少。0 就没有
    eye="11",  # 眼睛离平均海面多高，米
    look="-7",  # 抬头几度，负数是低头
    roll="6",  # 歪几度
    heading="25",  # 视线和浪的来向差几度
    haze="520",  # 雾，米。越小越浓
    soft="1",  # 1：最后做一遍手机画质，0：保留渲染原样
)
P.update(a.split("=", 1) for a in (sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []))
W = int(P["width"])
H = round(W * 9 / 16 / 2) * 2
EYE = float(P["eye"])
FOCAL = 0.81 * W  # 0.81 是那台手机的焦距除以画面宽
rng = np.random.default_rng(int(P["seed"]))
G = 9.81

# ------------------------------------------------------------------ 1  波浪：四张首尾相接的贴图，每张管一段波长
N = 512
# 每一行：贴图边长，最长的浪，最短的浪（都是米），转几度（免得看出重复）
TILES = [
    (1024.0, 260.0, 20.0, 0.0),
    (163.0, 20.0, 3.2, 11.0),
    (26.0, 3.2, 0.5, -23.0),
    (4.2, 0.5, 0.05, 37.0),
]


def spectrum(L, longest, shortest, turn):
    k1 = 2 * np.pi * np.fft.fftfreq(N, L / N)
    kx, ky = np.meshgrid(k1, k1, indexing="ij")
    k = np.maximum(np.hypot(kx, ky), 1e-6)
    a = math.radians(turn)
    wx, wy = kx * math.cos(a) - ky * math.sin(a), kx * math.sin(a) + ky * math.cos(a)
    lam = 2 * np.pi / k
    toward = np.clip(-wx / k, 0, 1)  # 浪迎着镜头来（-x 方向）
    spread = np.clip(2.2 * (lam / 24) ** 0.35 + 0.45, 0.5, 5)  # 长浪方向整齐，短浪四面八方
    kp = 2 * np.pi / float(P["length"])
    psi = (
        k**-4.0
        * np.exp(-1.25 * (kp / k) ** 2)
        * toward ** (2 * spread)
        * np.sqrt(spread)
        * ((lam <= longest) & (lam > shortest))
    )
    amp = np.sqrt(psi) * (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
    om = np.sqrt(G * k * (1 + (k / 363) ** 2))  # 深水波：浪越长跑得越快。整片海像不像真的，一半在这一行
    return dict(L=L, a=a, wx=wx, wy=wy, k=k, amp=amp, om=om, dk=2 * np.pi / L, mid=math.sqrt(longest * shortest))


S = [spectrum(*t) for t in TILES]
for q in S:
    q["amp"] *= q["dk"]
scale = float(P["waves"]) / (4 * np.fft.ifft2(S[0]["amp"] * N * N).real.std())  # 有效波高 = 水面起伏标准差的 4 倍
for i, q in enumerate(S):
    q["amp"] = q["amp"] * scale * (1.0, 1.35 * float(P["wind"]), 1.25 * float(P["wind"]), 1.1 * float(P["wind"]))[i]
    q["slope2"] = float((np.abs(q["amp"]) ** 2 * q["k"] ** 2).sum())


def fields(q, t):  # 时刻 t 的水面，八张图
    e = q["amp"] * np.exp(-1j * q["om"] * t) * N * N
    k, x, y = q["k"], q["wx"], q["wy"]
    F = lambda a: np.fft.ifft2(a * e)
    return np.stack(
        [
            F(1.0).real,  # 高度
            -F(x / k).imag,  # 水平位移
            -F(y / k).imag,
            -F(x).imag,  # 斜率
            -F(y).imag,
            -F(x * x / k).real,  # 位移的变化率
            -F(x * y / k).real,
            -F(y * y / k).real,
        ]
    ).astype(np.float32)


# 浪尖往中间挤才会尖。挤过头网格会翻面，变成一块块黑斑，所以按最挤的地方限一下
for q, room in zip(S, (0.54, 0.28, 0.10, 0.06)):
    f = fields(q, 40.0)
    q["chop"] = min(0.95, room / float(np.quantile(-(f[5] + f[7]), 0.9999)))


def sample(T, u, v):  # 双线性取样，贴图首尾相接
    u, v = (u - np.floor(u)) * N, (v - np.floor(v)) * N
    i, j = u.astype(np.int32), v.astype(np.int32)
    f, g = (u - i).astype(np.float32), (v - j).astype(np.float32)
    i, j = i % N, j % N
    a, b = (i + 1) % N, (j + 1) % N
    return T[:, i, j] * (1 - f) * (1 - g) + T[:, a, j] * f * (1 - g) + T[:, i, b] * (1 - f) * g + T[:, a, b] * f * g


# ------------------------------------------------------------------ 2  网格：以相机为中心，一圈一圈往外铺，间距跟着距离变大
ang = np.radians(np.linspace(-39, 39, int(W * 1.05)))
r = 3.0 * np.exp(np.arange(0, math.log(9000 / 3.0), 0.0048))
R, A = [a.ravel().astype(np.float32) for a in np.meshgrid(r, ang, indexing="ij")]
head = math.radians(float(P["heading"]))
X0, Y0 = R * np.cos(A + head), R * np.sin(A + head)
pixel = np.sqrt((R / FOCAL) * np.minimum(R * R / (EYE * FOCAL), R * 0.03) + 1e-6)  # 一个像素在水面上有多大
nr, na = len(r), len(ang)
i = (np.arange(nr - 1)[:, None] * na + np.arange(na - 1)[None]).ravel()
QUADS = np.stack([i, i + na, i + na + 1, i + 1], -1).astype(np.int32)


def surface(t):
    O = np.zeros((8, len(R)), np.float32)
    lost = np.zeros(len(R), np.float32)
    for n, q in enumerate(S):
        w = np.clip((q["mid"] / pixel - 1.6) / 3, 0, 1)
        w = w * w * (3 - 2 * w)  # 比像素还小的浪不画，改成让反光变糊
        c, s = math.cos(q["a"]), math.sin(q["a"])
        o = sample(fields(q, t), (X0 * c + Y0 * s) / q["L"], (-X0 * s + Y0 * c) / q["L"])
        o[1:3] *= q["chop"]
        o[5:] *= q["chop"]
        O += o * w
        lost += q["slope2"] * (1 - w * w)
    z, dx, dy, hx, hy, xx, xy, yy = O
    pos = np.stack([X0 + dx, Y0 + dy, z - R * R / 1.27e7], -1)
    nrm = np.stack([xy * hy - hx * (1 + yy), xy * hx - hy * (1 + xx), (1 + xx) * (1 + yy) - xy * xy], -1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    to_eye = np.stack([-pos[:, 0], -pos[:, 1], EYE - pos[:, 2]], -1)
    to_eye /= np.linalg.norm(to_eye, axis=1, keepdims=True)
    away = (nrm * to_eye).sum(1, keepdims=True)
    nrm += to_eye * np.maximum(0.06 - away, 0)  # 法线不许背对镜头，不然浪尖上会冒出黑斑
    return pos, nrm / np.linalg.norm(nrm, axis=1, keepdims=True), lost, z


def squeeze(t):  # 水面往一处挤得多厉害。挤过了头，浪尖就碎
    o = 0
    for q, w in zip(S[:2], (1.0, 0.55)):
        c, s = math.cos(q["a"]), math.sin(q["a"])
        f = fields(q, t)
        o = o - w * sample((f[5] + f[7])[None], (X0 * c + Y0 * s) / q["L"], (-X0 * s + Y0 * c) / q["L"])[0]
    return o


# ------------------------------------------------------------------ 3  泡沫：一张“门槛图”。某处的泡沫量超过门槛，那里就是白的
M, FL = 2048, 61.0


def noise(lx, ly, bw=0.42):
    k = np.fft.fftfreq(M, FL / M)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    q = np.maximum(np.hypot(kx * lx, ky * ly), 1e-6)
    a = np.fft.ifft2(np.fft.fft2(rng.standard_normal((M, M))) * np.exp(-0.5 * (np.log(q) / bw) ** 2)).real
    return a / a.std()


def lines(a):  # 到零线的距离：噪声的零线天然就是弯弯曲曲、会分叉的细线
    gx, gy = [(np.roll(a, -1, i) - np.roll(a, 1, i)) * M / FL / 2 for i in (0, 1)]
    g = gx * gx + gy * gy
    return np.abs(a) / np.sqrt(g + 0.15 * g.mean())


def foam_threshold():
    w1, w2 = noise(2.6, 2.0), noise(3.0, 1.8)
    ii, jj = np.meshgrid(np.arange(M), np.arange(M), indexing="ij")
    bend = lambda a, s: a[
        (ii + (s * 0.26 * w1 * M / FL)).astype(int) % M, (jj + (s * 0.22 * w2 * M / FL)).astype(int) % M
    ]
    big, mid = noise(16, 3.4), noise(4.5, 1.3)
    a = lines(bend(noise(46, 3.0, 0.3), 0.7)) / 0.026 + 1.5 * np.maximum(big + 0.2, 0) + 1.0 * mid
    b = lines(bend(noise(11, 1.5, 0.32), 0.8)) / 0.024 + 1.2 + 1.3 * np.maximum(mid + 0.3, 0) + 0.8 * big
    c = lines(bend(noise(1.7, 0.7, 0.4), 0.7)) / 0.026 + 2.6 + 0.9 * mid
    d = lines(noise(0.36, 0.28, 0.4)) / 0.024 + 3.8
    t = (
        -np.logaddexp(np.logaddexp(-2.2 * a, -2.2 * b), np.logaddexp(-2.2 * c, -2.2 * d)) / 2.2
        + 0.7 * noise(0.10, 0.09, 0.5)
        + 0.8 * noise(1.1, 0.7)
        + 0.4 * noise(5, 3)
    )
    rank = np.empty(M * M, np.float32)
    # 门槛排成 0 到 1：泡沫量 0.1 就正好白掉一成
    rank[np.argsort(t, axis=None)] = np.linspace(0, 1, M * M, dtype=np.float32)
    patch = noise(24, 9, 0.5)
    return rank.reshape(M, M), ((patch - patch.min()) / np.ptp(patch)).astype(np.float32)


# ------------------------------------------------------------------ 4  Blender：天、材质、相机
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
cy = sc.cycles
pref = bpy.context.preferences.addons["cycles"].preferences
for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
    try:
        pref.compute_device_type = kind
        pref.get_devices()
    except Exception:
        continue
    if any(d.type == kind for d in pref.devices):
        for d in pref.devices:
            d.use = d.type == kind
        cy.device = "GPU"
        break
cy.samples, cy.use_adaptive_sampling, cy.use_denoising, cy.max_bounces = int(P["samples"]), True, True, 3
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.view_settings.view_transform = "Standard"
HAZE = (0.60, 0.625, 0.655)


def ramp(nt, src, stops):
    n = nt.nodes.new("ShaderNodeValToRGB")
    nt.links.new(src, n.inputs[0])
    e = n.color_ramp.elements
    e[0].position, e[0].color = stops[0][0], (*stops[0][1], 1)
    e[1].position, e[1].color = stops[-1][0], (*stops[-1][1], 1)
    for p, c in stops[1:-1]:
        e.new(p).color = (*c, 1)
    return n.outputs[0]


w = sc.world = bpy.data.worlds.new("sky")
w.use_nodes = True
nt = w.node_tree
nt.nodes.clear()
g = nt.nodes.new("ShaderNodeTexCoord")
s = nt.nodes.new("ShaderNodeSeparateXYZ")
b = nt.nodes.new("ShaderNodeBackground")
o = nt.nodes.new("ShaderNodeOutputWorld")
nt.links.new(g.outputs["Generated"], s.inputs[0])
seen = ramp(nt, s.outputs[2], [(0.0, HAZE), (0.12, (0.70, 0.715, 0.735)), (1.0, (0.80, 0.82, 0.85))])  # 眼睛看到的天
# 照亮海面的天：阴天头顶亮、天边暗，水面的明暗全靠它
light = ramp(
    nt,
    s.outputs[2],
    [(0.0, (0.34, 0.37, 0.41)), (0.12, (0.48, 0.51, 0.55)), (0.5, (0.88, 0.91, 0.96)), (1.0, (1.12, 1.15, 1.20))],
)
pick = nt.nodes.new("ShaderNodeMix")
pick.data_type = "RGBA"
cols = [i for i in pick.inputs if i.type == "RGBA"]
nt.links.new(nt.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"], pick.inputs[0])
nt.links.new(light, cols[0])
nt.links.new(seen, cols[1])
nt.links.new([i for i in pick.outputs if i.type == "RGBA"][0], b.inputs[0])
nt.links.new(b.outputs[0], o.inputs[0])

m = bpy.data.materials.new("sea")
m.use_nodes = True
nt = m.node_tree
nt.nodes.clear()
new, link = nt.nodes.new, nt.links.new


def attr(n):
    q = new("ShaderNodeAttribute")
    q.attribute_name = n
    return q


def math_(op, a, b, c=None):
    n = new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = op == "MULTIPLY_ADD"
    for i, v in enumerate((a, b, c)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            link(v, n.inputs[i])
    return n.outputs[0]


def picture(name, a):
    im = bpy.data.images.new(name, M, M, float_buffer=True, is_data=True)
    px = np.ones((M, M, 4), np.float32)
    px[..., :3] = a[..., None]
    im.pixels.foreach_set(px.ravel())
    im.update()
    n = new("ShaderNodeTexImage")
    n.image = im
    link(attr("label").outputs["Vector"], n.inputs[0])
    return n.outputs[0]


T, PATCH = [picture(n, a) for n, a in zip(("threshold", "patch"), foam_threshold())]
finer = new("ShaderNodeTexImage")
finer.image = T.node.image
zoom = new("ShaderNodeVectorMath")
zoom.operation = "SCALE"
zoom.inputs["Scale"].default_value = 3
link(attr("label").outputs["Vector"], zoom.inputs[0])
link(zoom.outputs[0], finer.inputs[0])
T3 = finer.outputs[0]  # 同一张图缩小三倍，做更细的那一层
body, nrm = attr("body").outputs["Color"], attr("nrm").outputs["Vector"]
water = new("ShaderNodeBsdfPrincipled")  # 水：表面只管反光，颜色全部来自水里
water.inputs["Base Color"].default_value = (0, 0, 0, 1)
water.inputs["IOR"].default_value = 1.333
water.inputs["Emission Strength"].default_value = 1
link(body, water.inputs["Emission Color"])
link(attr("rough").outputs["Fac"], water.inputs["Roughness"])
link(nrm, water.inputs["Normal"])
white = new("ShaderNodeBsdfDiffuse")
white.inputs[0].default_value = (0.80, 0.83, 0.84, 1)
link(nrm, white.inputs["Normal"])
cap = attr("cap").outputs["Fac"]
old = math_("MULTIPLY", math_("POWER", PATCH, 4.5), 0.75 * float(P["foam"]))  # 留在水面上的旧沫：成片，顺着风拉长
over = math_("SUBTRACT", math_("ADD", old, cap), T)
# 亮的白线：中间厚、边上薄
line = math_("MULTIPLY", math_("MULTIPLY_ADD", over, 9.0, 0.30), math_("MULTIPLY_ADD", over, 3.2, 0.34))
thick = math_(
    "ADD",
    math_("MULTIPLY", math_("POWER", math_("MULTIPLY_ADD", PATCH, 2.6, -1.0), 1.7), 0.62 * float(P["foam"])),
    math_("MULTIPLY", cap, 0.9),
)
# 线与线之间是一层半透明的纱：很碎的小气泡，看得见下面的水
veil_ = math_(
    "MULTIPLY",
    math_("MULTIPLY_ADD", math_("SUBTRACT", thick, T3), 1.6, 0.46),
    math_("MULTIPLY", math_("MINIMUM", thick, 1.0), 0.62),
)
alpha = math_("SUBTRACT", 1.0, math_("MULTIPLY", math_("SUBTRACT", 1.0, line), math_("SUBTRACT", 1.0, veil_)))
mix = new("ShaderNodeMixShader")
link(alpha, mix.inputs[0])
link(water.outputs[0], mix.inputs[1])
link(white.outputs[0], mix.inputs[2])
# 雾：越远越接近天边的颜色
fog = new("ShaderNodeEmission")
fog.inputs[0].default_value = (*HAZE, 1)
dist = new("ShaderNodeCameraData").outputs["View Distance"]
veil = math_("SUBTRACT", 1.0, math_("EXPONENT", math_("DIVIDE", dist, -float(P["haze"]) / math.log(2)), 0))
end = new("ShaderNodeMixShader")
link(veil, end.inputs[0])
link(mix.outputs[0], end.inputs[1])
link(fog.outputs[0], end.inputs[2])
link(end.outputs[0], new("ShaderNodeOutputMaterial").inputs[0])

cam = bpy.data.objects.new("eye", bpy.data.cameras.new("eye"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.lens, cam.data.sensor_width, cam.data.clip_end = 36 * FOCAL / W, 36, 20000


def smooth(a, lo, hi):
    x = np.clip((a - lo) / (hi - lo), 0, 1)
    return x * x * (3 - 2 * x)


LIMIT = []


def shoot(f, path):
    t = 40 + f / 30
    pos, nrm_, lost, z = surface(t)
    q0 = fields(S[0], t)[:, 0, 0]  # 船跟着脚下的长浪升降、俯仰
    up = float(P["waves"]) * smooth(z, -0.2 * float(P["waves"]), 0.55 * float(P["waves"])) / float(P["waves"])
    face = np.clip(-(nrm_[:, 0] * X0 + nrm_[:, 1] * Y0) / R, 0, 1)  # 朝着我的浪面：看进水里，能看到透过浪尖的光
    thin = (smooth(z / float(P["waves"]), -0.15, 0.85) * np.clip(0.15 + 1.1 * face, 0, 1))[:, None]
    col = np.array([0.008, 0.029, 0.061]) * (1 - thin) + np.array([0.021, 0.090, 0.120]) * thin
    cap = 0
    # 刚碎的浪尖全白，碎过的地方留一片慢慢散开的沫
    for age, left in ((0.0, 1.0), (0.8, 0.55), (1.8, 0.30), (3.2, 0.17), (5.0, 0.10)):
        a = squeeze(t - age)
        if not LIMIT:  # 整片海面里挤得最厉害的那百分之几，第一帧定下来以后不再变
            LIMIT.extend(np.quantile(a[::7], [0.955, 0.994]))
        cap = np.maximum(cap, left * smooth(a, *LIMIT) * ((0.25 + 0.75 * up) if age == 0 else 1))
    cap *= 0.95 * float(P["foam"])
    me = bpy.data.meshes.new("sea")
    me.vertices.add(len(pos))
    me.vertices.foreach_set("co", pos.astype(np.float32).ravel())
    me.loops.add(QUADS.size)
    me.loops.foreach_set("vertex_index", QUADS.ravel())
    me.polygons.add(len(QUADS))
    me.polygons.foreach_set("loop_start", np.arange(0, QUADS.size, 4, dtype=np.int32))
    me.update(calc_edges=False)
    label = np.stack([Y0 / FL, X0 / FL, 0 * X0], -1)  # 记住每一点水原来在哪：泡沫才会粘在水上，跟着浪面一起拉长、压扁
    for n, v, kind, prop in (
        ("nrm", nrm_, "FLOAT_VECTOR", "vector"),
        ("body", col, "FLOAT_VECTOR", "vector"),
        ("label", label, "FLOAT_VECTOR", "vector"),
        ("rough", (2 * lost + 2e-4) ** 0.25, "FLOAT", "value"),
        ("cap", cap, "FLOAT", "value"),
    ):
        me.attributes.new(n, kind, "POINT").data.foreach_set(prop, np.asarray(v, np.float32).ravel())
    me.materials.append(m)
    ob = bpy.data.objects.new("sea", me)
    sc.collection.objects.link(ob)
    pitch = math.radians(float(P["look"])) + 0.35 * math.atan(q0[3])
    roll = math.radians(float(P["roll"])) + 0.35 * math.atan(q0[4])
    Rz = (
        Matrix.Rotation(head - math.pi / 2, 4, "Z")
        @ Matrix.Rotation(math.pi / 2 + pitch, 4, "X")
        @ Matrix.Rotation(roll, 4, "Z")
    )
    cam.matrix_world = Matrix.Translation((0, 0, EYE + 0.6 * q0[0])) @ Rz
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    if P["soft"] == "1":
        phone(path, f)


def phone(path, f):  # 手机画质：糊一点，暗部抬一点，加一点噪点。太干净的画面最容易被看成 CG
    im = bpy.data.images.load(path)
    a = np.empty(W * H * 4, np.float32)
    im.pixels.foreach_get(a)
    a = a.reshape(H, W, 4)
    c = a[..., :3]
    for _ in range(max(1, round(W / 420))):
        q = np.pad(c, ((1, 1), (1, 1), (0, 0)), "edge")
        q = 0.25 * q[:-2] + 0.5 * q[1:-1] + 0.25 * q[2:]
        c = 0.25 * q[:, :-2] + 0.5 * q[:, 1:-1] + 0.25 * q[:, 2:]
    n = np.random.default_rng(f).standard_normal((H // 2 + 1, W // 2 + 1, 1)).repeat(2, 0).repeat(2, 1)[:H, :W]
    a[..., :3] = np.clip(0.035 + 0.955 * c + 0.004 * n, 0, 1)
    im.pixels.foreach_set(a.ravel())
    im.save()
    bpy.data.images.remove(im)


q = P["frames"].split(":")
todo = range(int(q[0]), int(q[-1]) + 1)
for f in todo:
    path = os.path.abspath(P["out"].replace("####", f"{f:04d}"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    shoot(f, path)
    print("SAVED", path, flush=True)
