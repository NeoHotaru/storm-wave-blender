"""Procedural materials. All textures live in object space (= ship axes). Wetness: node group WET reads the scene property `wet` (0 .. 1) plus the point attribute `flood`."""

import bpy, math, geom as G


class NT:  # tiny node writer: every method returns an output socket
    def __init__(s, tree):
        s.t = tree
        s.n = tree.nodes
        s.l = tree.links

    def node(s, ty, ins=None, **kw):
        n = s.n.new(ty)
        [setattr(n, k, v) for k, v in kw.items()]
        for k, v in (ins or {}).items():
            i = n.inputs[k]
            if hasattr(v, "links") or isinstance(v, bpy.types.NodeSocket):
                s.l.new(v, i)
            elif v is not None:
                i.default_value = v
        return n

    def m(s, op, a, b=None, c=None, clamp=False):
        n = s.n.new("ShaderNodeMath")
        n.operation = op
        n.use_clamp = clamp
        for i, v in enumerate((a, b, c)):
            if v is None:
                continue
            s.l.new(v, n.inputs[i]) if isinstance(v, bpy.types.NodeSocket) else setattr(n.inputs[i], "default_value", v)
        return n.outputs[0]

    def add(s, a, b):
        return s.m("ADD", a, b)

    def sub(s, a, b):
        return s.m("SUBTRACT", a, b)

    def mul(s, a, b):
        return s.m("MULTIPLY", a, b)

    def step(s, x, a, b, y0=0.0, y1=1.0):  # smooth step
        n = s.n.new("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        n.clamp = True
        for i, v in enumerate((x, a, b, y0, y1)):
            s.l.new(v, n.inputs[i]) if isinstance(v, bpy.types.NodeSocket) else setattr(n.inputs[i], "default_value", v)
        return n.outputs[0]

    def mix(s, f, a, b, mode="MIX"):
        n = s.n.new("ShaderNodeMix")
        n.data_type = "RGBA"
        n.blend_type = mode
        n.clamp_factor = True
        I = [i for i in n.inputs if i.enabled]
        for i, v in zip(I, (f, a, b)):
            if isinstance(v, bpy.types.NodeSocket):
                s.l.new(v, i)
            else:
                i.default_value = v if not isinstance(v, tuple) or len(v) == 4 else (*v, 1)
        return [o for o in n.outputs if o.enabled][0]

    def noise(s, v, scale, detail=3.0, rough=0.55, dist=0.0, seed=0.0, stretch=None):
        if stretch:
            v = s.vmul(v, stretch)
        if seed:
            v = s.vadd(v, (seed * 7.13, seed * 3.7, seed * 5.41))
        return s.node("ShaderNodeTexNoise", {"Vector": v, "Scale": scale, "Detail": detail, "Roughness": rough, "Distortion": dist}).outputs["Fac"]

    def vmul(s, v, k):
        n = s.n.new("ShaderNodeVectorMath")
        n.operation = "MULTIPLY"
        s.l.new(v, n.inputs[0])
        n.inputs[1].default_value = k
        return n.outputs[0]

    def vadd(s, v, k):
        n = s.n.new("ShaderNodeVectorMath")
        n.operation = "ADD"
        s.l.new(v, n.inputs[0])
        n.inputs[1].default_value = k
        return n.outputs[0]

    def sep(s, v):
        return s.node("ShaderNodeSeparateXYZ", {0: v}).outputs

    def attr(s, name, ty="GEOMETRY"):
        return s.node("ShaderNodeAttribute", attribute_name=name, attribute_type=ty).outputs["Fac"]

    def scale(s, c, k):
        return s.mix(1.0, c, s.rgb(k), "MULTIPLY")

    def rgb(s, k):
        return s.node("ShaderNodeCombineColor", {0: k, 1: k, 2: k}).outputs[0]


def wet_group():
    g = bpy.data.node_groups.get("WET")
    if g:
        return g
    g = bpy.data.node_groups.new("WET", "ShaderNodeTree")
    I = g.interface
    for n, ty, d in (
        ("Color", "NodeSocketColor", (0.3, 0.3, 0.3, 1)),
        ("Roughness", "NodeSocketFloat", 0.5),
        ("Height", "NodeSocketFloat", 0.0),
        ("Bump", "NodeSocketFloat", 0.001),
        ("Porosity", "NodeSocketFloat", 0.3),
        ("Puddles", "NodeSocketFloat", 1.0),
    ):
        q = I.new_socket(n, in_out="INPUT", socket_type=ty)
        q.default_value = d
    for n, ty in (
        ("Color", "NodeSocketColor"),
        ("Roughness", "NodeSocketFloat"),
        ("Coat", "NodeSocketFloat"),
        ("Coat Roughness", "NodeSocketFloat"),
        ("Normal", "NodeSocketVector"),
        ("Coat Normal", "NodeSocketVector"),
        ("Wetness", "NodeSocketFloat"),
        ("Spec", "NodeSocketFloat"),
    ):
        I.new_socket(n, in_out="OUTPUT", socket_type=ty)
    b = NT(g)
    i = b.node("NodeGroupInput").outputs
    o = b.node("NodeGroupOutput")
    tc = b.node("ShaderNodeTexCoord")
    P = tc.outputs["Object"]
    up = b.sep(tc.outputs["Normal"])[2]
    w = b.m("ADD", b.attr("wet", "VIEW_LAYER"), b.attr("flood"), clamp=True)
    flat = b.step(up, 0.72, 0.97)
    flat = b.mul(flat, i["Puddles"])
    pn = b.add(b.mul(b.noise(P, 1.15, 5.0, 0.55, 0.4), 0.8), b.mul(b.noise(P, 5.5, 3.0, 0.5, 0.3, seed=2), 0.22))
    thr = b.step(w, 0.0, 1.0, 0.92, 0.405)
    pud = b.mul(b.step(b.sub(pn, thr), -0.035, 0.045), b.mul(flat, b.step(w, 0.02, 0.15)))
    st = b.noise(P, 1.0, 4.0, 0.6, 0.3, seed=5, stretch=(16.0, 16.0, 1.3))
    steep = b.sub(1.0, flat)
    run = b.step(st, 0.42, 0.62)
    film = b.mul(w, b.add(0.45, b.add(b.mul(b.noise(P, 3.1, 4.0, seed=3), 0.35), b.mul(b.mul(steep, run), 0.30))))
    film = b.m("MINIMUM", film, 1.0)
    wetc = b.m("MAXIMUM", film, pud)
    pp = b.m("MINIMUM", b.mul(i["Porosity"], 0.55), 0.80)
    one = b.node("ShaderNodeVectorMath", {0: i["Color"], 1: b.rgb(pp)}, operation="MULTIPLY").outputs[0]
    den = b.node("ShaderNodeVectorMath", {0: (1.0, 1.0, 1.0), 1: one}, operation="SUBTRACT").outputs[0]
    num = b.scale(i["Color"], b.sub(1.0, pp))
    dk = b.node("ShaderNodeVectorMath", {0: num, 1: den}, operation="DIVIDE").outputs[
        0
    ]  # soaked colour c (1 - p) / (1 - p c): light paint loses less than dark, colours get deeper
    b.l.new(b.mix(wetc, i["Color"], dk), o.inputs["Color"])
    b.l.new(b.sub(1.0, b.mul(wetc, 0.85)), o.inputs["Spec"])
    b.l.new(b.add(b.mul(i["Roughness"], b.sub(1.0, b.mul(wetc, 0.45))), 0.0), o.inputs["Roughness"])
    b.l.new(b.m("MINIMUM", b.add(b.mul(film, 0.62), pud), 1.0), o.inputs["Coat"])
    b.l.new(b.add(0.16, b.mul(b.sub(1.0, pud), b.add(0.02, b.mul(i["Roughness"], 0.22)))), o.inputs["Coat Roughness"])
    bp = b.node("ShaderNodeBump", {"Strength": b.sub(1.0, b.mul(pud, 0.55)), "Distance": i["Bump"], "Height": i["Height"]})
    b.l.new(bp.outputs[0], o.inputs["Normal"])
    rip = b.add(b.mul(b.noise(P, 9.0, 3.0, 0.5, 0.6, seed=9), 0.5), b.mul(b.step(pud, 0.0, 0.9), 0.55))
    hc = b.add(rip, b.mul(b.mul(i["Height"], b.sub(1.0, pud)), 1.5))
    cb = b.node("ShaderNodeBump", {"Strength": 0.80, "Distance": 0.0040, "Height": hc})
    b.l.new(cb.outputs[0], o.inputs["Coat Normal"])
    b.l.new(wetc, o.inputs["Wetness"])
    return g


def new(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, NT(m.node_tree)


def close(m, b, col, rough, height=0.0, bump=0.001, porosity=0.3, puddles=1.0, spec=0.5, metal=0.0, sheen=0.0, extra=None):
    g = b.n.new("ShaderNodeGroup")
    g.node_tree = wet_group()
    for k, v in (("Color", col), ("Roughness", rough), ("Height", height), ("Bump", bump), ("Porosity", porosity), ("Puddles", puddles)):
        if isinstance(v, bpy.types.NodeSocket):
            b.l.new(v, g.inputs[k])
        else:
            g.inputs[k].default_value = v if not isinstance(v, tuple) or len(v) == 4 else (*v, 1)
    p = b.node(
        "ShaderNodeBsdfPrincipled",
        {
            "Base Color": g.outputs["Color"],
            "Roughness": g.outputs["Roughness"],
            "Normal": g.outputs["Normal"],
            "Coat Weight": g.outputs["Coat"],
            "Coat Roughness": g.outputs["Coat Roughness"],
            "Coat Normal": g.outputs["Coat Normal"],
            "Coat IOR": 1.33,
            "Metallic": metal,
            "Specular IOR Level": b.mul(g.outputs["Spec"], spec),
            "Sheen Weight": sheen,
        },
    )
    o = b.node("ShaderNodeOutputMaterial")
    b.l.new(p.outputs[0], o.inputs[0])
    m.diffuse_color = (0.3, 0.3, 0.3, 1)
    return m


def base(b):
    tc = b.node("ShaderNodeTexCoord")
    P = tc.outputs["Object"]
    N = b.sep(tc.outputs["Normal"])
    return P, b.sep(P), N[2]


RUST, RUST2 = (0.115, 0.042, 0.018, 1), (0.21, 0.095, 0.042, 1)


def ageing(b, P, up, col, amount=1.0, chips=1.0):  # patchy paint, salt streaks, dirt, chips and short rust runs; `wear` drives the damage
    w = b.attr("wear")
    big = b.noise(P, 0.85, 4.0, 0.55, 0.5)
    fine = b.noise(P, 17.0, 4.0, 0.6, seed=1)
    col = b.scale(col, b.add(1.0 - 0.16 * amount, b.add(b.mul(big, 0.22 * amount), b.mul(fine, 0.10 * amount))))
    side = b.sub(1.0, b.step(up, 0.55, 0.9))
    sn = b.noise(P, 1.0, 5.0, 0.62, 0.25, seed=4, stretch=(11.0, 11.0, 0.75))
    col = b.mix(b.mul(b.mul(b.step(sn, 0.54, 0.74), side), 0.34 * amount), col, (0.50, 0.52, 0.54, 1))
    col = b.mix(b.mul(b.mul(b.step(sn, 0.47, 0.28), side), 0.30 * amount), col, (0.115, 0.115, 0.112, 1))  # pale salt runs, dark dirt runs
    cn = b.add(b.mul(b.noise(P, 26.0, 5.0, 0.7, seed=6), 0.7), b.mul(b.noise(P, 6.0, 3.0, seed=7), 0.3))
    th = b.sub(0.735, b.mul(w, 0.15 * chips))
    chip = b.step(cn, th, b.add(th, 0.018))
    halo = b.step(cn, b.sub(th, 0.045), th)
    rn = b.noise(P, 1.0, 4.0, 0.55, 0.15, seed=8, stretch=(23.0, 23.0, 0.9))
    run = b.mul(b.mul(b.step(rn, 0.66, 0.82), side), b.mul(w, 0.55 * chips))
    col = b.mix(run, col, RUST2)
    col = b.mix(b.mul(halo, 0.35), col, RUST2)
    col = b.mix(b.mul(chip, 0.85), col, RUST)
    return col, chip, fine, big


def paint(name, c, rough=0.42, amount=1.0, chips=1.0, seams=None, bump=0.0007, puddles=0.55, low=None, soak=0.70, tone=None):
    m, b = new(name)
    P, X, up = base(b)
    col, chip, fine, big = ageing(b, P, up, (*c, 1), amount, chips)
    col = b.scale(col, b.step(X[2], *low, 1.0)) if low else col
    col = b.scale(col, tone(b, P, X)) if tone else col
    h = b.add(b.mul(b.noise(P, 75.0, 2.0, seed=11), 0.55), b.mul(fine, 0.9))
    h = b.sub(h, b.mul(chip, 0.8))
    if seams:
        s = seams(b, P, X)
        h = b.add(h, b.mul(s, 2.2))
        col = b.mix(b.mul(s, 0.16), col, (0.16, 0.16, 0.155, 1))
    r = b.add(rough - 0.06, b.add(b.mul(fine, 0.10), b.mul(chip, 0.35)))
    return close(m, b, col, r, h, bump, soak, puddles)


def line(b, x, at, w):
    return b.sub(1.0, b.step(b.m("ABSOLUTE", b.sub(x, at)), w * 0.35, w))


def every(b, x, step, w, off=0.0):
    f = b.m("ABSOLUTE", b.sub(b.m("FRACT", b.m("DIVIDE", b.add(x, off), step)), 0.5))
    return b.sub(1.0, b.step(b.mul(b.sub(0.5, f), step), w * 0.35, w))


def hull_paint():
    m, b = new("HULL_PAINT")
    P, X, up = base(b)
    col, chip, fine, big = ageing(b, P, up, (0.330, 0.350, 0.372, 1), 1.1, 0.7)
    wl = b.add(X[2], b.mul(b.sub(b.noise(P, 0.8, 3.0), 0.5), 0.02))
    col = b.mix(b.step(wl, -5.79, -5.81), col, b.mix(b.noise(P, 2.2, 5.0), (0.012, 0.013, 0.015, 1), (0.045, 0.047, 0.046, 1)))
    foul = b.mul(b.step(wl, -4.9, -5.8), b.step(b.noise(P, 1.0, 5.0, 0.6, seed=14, stretch=(6.0, 6.0, 0.8)), 0.42, 0.7))
    col = b.mix(b.mul(foul, 0.35), col, (0.17, 0.165, 0.14, 1))
    s = b.m(
        "MAXIMUM",
        every(b, X[0], 2.42, 0.014, 0.4),
        b.m("MAXIMUM", line(b, X[2], -1.55, 0.014), b.m("MAXIMUM", line(b, X[2], -3.35, 0.014), line(b, X[2], -5.1, 0.014))),
    )
    dent = b.mul(b.noise(P, 1.1, 2.0, 0.5, seed=16), 9.0)
    h = b.add(b.add(b.mul(s, 2.5), dent), fine)
    return close(m, b, b.mix(b.mul(s, 0.14), col, (0.15, 0.15, 0.15, 1)), b.add(0.36, b.mul(fine, 0.14)), h, 0.0012, 0.70, 0.3)


def deck_paint():
    m, b = new("DECK_PAINT")
    P, X, up = base(b)
    x, y = X[0], X[1]
    big = b.noise(P, 0.55, 4.0, 0.55, 0.6)
    mid = b.noise(P, 2.6, 5.0, 0.6, 0.4, seed=1)
    fine = b.noise(P, 38.0, 3.0, 0.7, seed=2)
    grit = b.noise(P, 330.0, 2.0, 0.8, seed=3)
    c = b.mix(b.step(big, 0.30, 0.72), (0.124, 0.131, 0.147, 1), (0.143, 0.150, 0.167, 1))
    c = b.scale(c, b.add(0.88, b.add(b.mul(mid, 0.13), b.mul(fine, 0.11))))
    c = b.scale(c, b.add(0.80, b.mul(grit, 0.40)))
    ln = lambda x0, y0, x1, y1: b.m(
        "ABSOLUTE",
        b.add(b.mul(b.sub(x, x0), (y1 - y0) / math.hypot(x1 - x0, y1 - y0)), b.mul(b.sub(y, y0), -(x1 - x0) / math.hypot(x1 - x0, y1 - y0))),
    )
    trk = b.m(
        "MAXIMUM",
        b.mul(b.step(ln(8.0, 4.55, 13.2, 3.1), 0.75, 0.10), b.step(x, 14.8, 12.8)),
        b.m(
            "MAXIMUM",
            b.mul(b.step(ln(13.2, 3.1, 19.8, 0.55), 0.70, 0.10), b.mul(b.step(x, 12.6, 13.6), b.step(x, 21.0, 19.0))),
            b.mul(b.step(ln(12.6, 3.2, 12.6, -3.2), 0.5, 0.05), 0.7),
        ),
    )
    c = b.mix(b.mul(trk, b.mul(b.step(mid, 0.32, 0.66), 0.42)), c, (0.205, 0.212, 0.222, 1))  # walked lighter
    smooth = b.mul(trk, 0.35)
    stain = b.step(b.noise(P, 1.9, 4.0, 0.65, 0.8, seed=5), 0.63, 0.74)
    c = b.mix(b.mul(stain, 0.30), c, (0.070, 0.072, 0.078, 1))
    salt = b.step(b.noise(P, 3.4, 5.0, 0.7, 1.0, seed=6), 0.62, 0.80)
    c = b.mix(b.mul(salt, 0.22), c, (0.34, 0.35, 0.36, 1))
    e = b.m("ABSOLUTE", y)
    gut = b.step(b.sub(b.sub(4.05, b.mul(b.sub(x, 13.8), 0.30)), e), 0.55, 0.05)
    c = b.mix(b.mul(b.mul(gut, b.step(x, 13.0, 14.5)), 0.35), c, (0.080, 0.078, 0.076, 1))  # dirt along the bulwark foot
    rs = b.mul(b.step(b.noise(P, 8.5, 4.0, 0.6, 0.4, seed=8), 0.70, 0.78), b.step(b.noise(P, 0.9, 2.0, seed=9), 0.50, 0.62))
    c = b.mix(b.mul(rs, 0.55), c, RUST2)
    seam = b.m(
        "MAXIMUM",
        every(b, x, 2.36, 0.012, 0.62),
        b.m("MAXIMUM", b.m("MAXIMUM", line(b, e, 0.02, 0.012), line(b, e, 1.52, 0.012)), line(b, e, 3.05, 0.012)),
    )
    c = b.mix(b.mul(seam, 0.22), c, (0.075, 0.077, 0.082, 1))
    cx, cy, R = 14.335, 2.3135, 0.395
    dx, dy = b.sub(x, cx), b.sub(y, cy)
    rr = b.m("SQRT", b.add(b.mul(dx, dx), b.mul(dy, dy)))
    er = b.mul(b.sub(b.noise(P, 60.0, 3.0, seed=12), 0.5), 0.010)
    disc = b.step(b.add(rr, er), R, R - 0.008)
    u, v = b.m("ABSOLUTE", b.mul(b.add(dx, dy), 0.70711)), b.m("ABSOLUTE", b.mul(b.sub(dx, dy), 0.70711))
    hole = b.mul(b.mul(b.step(u, 0.054, 0.062), b.step(v, 0.054, 0.062)), b.step(rr, 0.278, 0.270))
    mark = b.mul(disc, b.sub(1.0, hole))
    wr = b.step(b.add(b.mul(b.noise(P, 24.0, 5.0, 0.7, seed=13), 0.65), b.mul(b.noise(P, 5.0, 3.0, seed=15), 0.35)), 0.66, 0.60)
    c = b.mix(b.mul(mark, b.add(0.55, b.mul(wr, 0.43))), c, (0.74, 0.75, 0.75, 1))
    fl = b.mul(b.mul(b.step(ln(13.73, 2.35, 12.78, 2.64), 0.042, 0.030), b.step(x, 12.74, 12.80)), b.step(x, 13.76, 13.70))
    c = b.mix(b.mul(b.mul(fl, wr), 0.12), c, (0.40, 0.41, 0.42, 1))
    paintm = b.m("MAXIMUM", mark, 0.0)
    h = b.add(b.mul(grit, 1.0), b.add(b.mul(fine, 0.5), b.mul(seam, 1.4)))
    h = b.mul(h, b.sub(1.0, b.mul(b.m("MAXIMUM", smooth, paintm), 0.45)))
    return close(m, b, c, b.sub(0.80, b.mul(b.m("MAXIMUM", trk, paintm), 0.16)), h, 0.0011, 0.75, 1.0, 0.40)


def gundeck_paint():
    m, b = new("GUNDECK_PAINT")
    P, X, up = base(b)
    x, y = X[0], X[1]
    big = b.noise(P, 0.7, 4.0, 0.55, 0.6, seed=1)
    mid = b.noise(P, 3.1, 5.0, 0.6, 0.4, seed=2)
    fine = b.noise(P, 44.0, 3.0, 0.7, seed=3)
    grit = b.noise(P, 360.0, 2.0, 0.8, seed=4)
    c = b.mix(b.step(big, 0.3, 0.72), (0.103, 0.123, 0.108, 1), (0.133, 0.154, 0.137, 1))
    c = b.scale(c, b.add(0.84, b.add(b.mul(mid, 0.20), b.mul(fine, 0.14))))
    c = b.scale(c, b.add(0.80, b.mul(grit, 0.40)))
    c = b.mix(
        b.mul(b.step(b.add(x, b.mul(b.sub(mid, 0.5), 0.9)), 6.25, 7.35), 0.62), c, (0.215, 0.228, 0.222, 1)
    )  # the forward end is worn and salted lighter
    st = b.step(b.noise(P, 1.6, 4.0, 0.65, 0.9, seed=5), 0.60, 0.74)
    c = b.mix(b.mul(st, 0.28), c, (0.062, 0.070, 0.064, 1))
    d0x, d0y = b.sub(x, 5.33), b.sub(y, 2.18)
    rust = b.step(b.m("SQRT", b.add(b.mul(d0x, d0x), b.mul(b.mul(d0y, d0y), 1.6))), 0.62, 0.05)
    c = b.mix(
        b.mul(b.mul(rust, b.step(b.noise(P, 4.2, 5.0, 0.65, 0.6, seed=6), 0.36, 0.70)), 0.24), c, (0.200, 0.150, 0.090, 1)
    )  # the brownish stain beside the hatch
    seam = b.m("MAXIMUM", every(b, x, 1.95, 0.010, 0.35), line(b, b.m("ABSOLUTE", y), 1.62, 0.010))
    c = b.mix(b.mul(seam, 0.07), c, (0.06, 0.068, 0.06, 1))
    dx, dy = b.sub(x, G.GUN_AXIS[0]), b.sub(b.m("ABSOLUTE", b.sub(y, G.GUN_AXIS[1])), 0.0)
    r = b.m("SQRT", b.add(b.mul(dx, dx), b.mul(dy, dy)))
    an = b.mul(b.m("ARCTAN2", dy, dx), 180 / math.pi)
    er = b.mul(b.sub(b.noise(P, 55.0, 3.0, seed=7), 0.5), 0.008)
    end = math.degrees(G.ARC_END)
    arc = b.mul(b.mul(b.step(b.add(b.m("ABSOLUTE", b.sub(r, G.ARC_R)), er), 0.051, 0.045), b.step(an, end + 1.6, end + 1.2)), b.step(y, -0.30, -0.28))
    ea = G.ARC_END
    off = b.m("ABSOLUTE", b.sub(b.mul(dx, math.sin(ea)), b.mul(dy, math.cos(ea))))
    leg = b.mul(
        b.step(b.add(off, er), 0.051, 0.045), b.mul(b.step(r, G.ARC_R + 0.06, G.ARC_R + 0.055), b.mul(b.step(r, 0.70, 0.705), b.step(dx, 0.0, -0.01)))
    )
    band = b.m("MAXIMUM", arc, leg)
    ph = lambda t, w: b.step(b.m("ABSOLUTE", b.sub(b.m("FRACT", t), 0.5)), 0.262 + w, 0.238 + w)
    an2 = b.sub(an, b.add(0.25, b.sub(b.step(an, 80.0, 97.0, 0.0, 0.5), b.step(an, 104.0, 119.0, 0.0, 0.75))))
    ya = ph(b.m("DIVIDE", b.sub(an2, 49.2 - 9.35 / 2), 9.35), 0.0)
    yl = ph(b.m("DIVIDE", b.sub(r, 0.12), 0.364), 0.0)
    isy = b.mix(b.step(leg, 0.4, 0.6), b.rgb(ya), b.rgb(yl))
    wr = b.step(b.add(b.mul(b.noise(P, 21.0, 5.0, 0.7, seed=8), 0.6), b.mul(b.noise(P, 4.0, 3.0, seed=9), 0.4)), 0.66, 0.57)
    yc = b.mix(b.noise(P, 12.0, 4.0, seed=10), (0.70, 0.52, 0.075, 1), (0.86, 0.72, 0.22, 1))
    yc = b.mix(b.mul(b.step(b.sub(an, b.mul(b.sub(mid, 0.5), 40.0)), 112.0, 60.0), 0.42), yc, (0.70, 0.69, 0.50, 1))
    yc = b.mix(b.step(an, 53.5, 51.5), yc, (0.74, 0.73, 0.60, 1))
    mk = b.mix(b.sep(isy)[0] if False else b.node("ShaderNodeSeparateColor", {0: isy}).outputs[0], (0.022, 0.021, 0.018, 1), yc)
    c = b.mix(b.mul(band, b.add(0.45, b.mul(wr, 0.55))), c, mk)
    di = b.sub(b.add(4.33, b.mul(b.sub(5.85, x), 0.1352)), y)
    c = b.mix(b.mul(b.mul(b.step(di, 0.075, 0.022), b.step(x, 4.75, 5.75)), 0.78), c, (0.018, 0.022, 0.021, 1))  # wet dirt along the port coaming
    h = b.mul(b.add(grit, b.add(b.mul(fine, 0.5), b.mul(seam, 0.45))), b.sub(1.0, b.mul(band, 0.5)))
    return close(m, b, c, b.sub(0.78, b.mul(band, 0.18)), h, 0.0011, 0.75, 1.0, 0.40)


def simple(name, c, rough=0.6, metal=0.0, bump=0.0008, scale=60.0, porosity=0.3, var=0.25, spec=0.5, puddles=0.4):
    m, b = new(name)
    P, X, up = base(b)
    n = b.noise(P, scale, 4.0)
    col = b.scale((*c, 1), b.add(1 - var / 2, b.mul(n, var)))
    return close(m, b, col, b.add(rough - 0.08, b.mul(n, 0.16)), n, bump, porosity, puddles, spec, metal)


def steel():
    m, b = new("STEEL_WORN")
    P, X, up = base(b)
    n = b.noise(P, 34.0, 5.0, 0.65)
    r = b.step(b.add(n, b.mul(b.noise(P, 5.0, 3.0, seed=2), 0.5)), 0.80, 1.02)
    return close(
        m,
        b,
        b.mix(r, (0.21, 0.213, 0.22, 1), (0.115, 0.078, 0.058, 1)),
        b.add(0.34, b.mul(n, 0.3)),
        n,
        0.0009,
        0.15,
        0.3,
        0.5,
        b.sub(0.85, b.mul(r, 0.75)),
    )


def rope_mat(name, c, turns=3.0, pitch=0.075, dirt=0.35, low=None):  # uv: x = around, y = metres along: laid strands from a slanted wave
    m, b = new(name)
    uv = b.node("ShaderNodeUVMap", uv_map="UVMap").outputs[0]
    U = b.sep(uv)
    P = b.node("ShaderNodeTexCoord").outputs["Object"]
    ph = b.m("FRACT", b.add(b.mul(U[0], turns), b.m("DIVIDE", U[1], pitch)))
    s = b.m("SINE", b.mul(ph, math.pi))
    fib = b.noise(uv, 1.0, 3.0, 0.7, stretch=(40.0, 220.0, 1.0))
    dn = b.noise(P, 3.5, 4.0, 0.6)
    col = b.mix(b.mul(b.step(dn, 0.42, 0.7), dirt), (*c, 1), (0.10, 0.095, 0.085, 1))
    col = b.scale(col, b.add(0.42, b.add(b.mul(s, 0.52), b.mul(fib, 0.18))))
    col = b.scale(col, b.step(b.sep(P)[2], *low, 1.0)) if low else col
    return close(m, b, col, 0.85, b.add(b.mul(s, 1.0), b.mul(fib, 0.18)), 0.006, 0.85, 0.2, 0.3)


def canvas(name, c, lo=0.60, hi=1.10):
    m, b = new(name)
    P, X, up = base(b)
    big = b.noise(P, 1.3, 5.0, 0.6, 0.6)
    mid = b.noise(P, 6.5, 5.0, 0.62, 0.3, seed=1)
    wv = b.noise(P, 420.0, 1.0, 0.5, seed=2)
    wv2 = b.noise(P, 55.0, 4.0, 0.65, seed=3)
    w = b.attr("wear")
    col = b.scale((*c, 1), b.add(0.80, b.add(b.mul(big, 0.20), b.mul(mid, 0.20))))
    col = b.scale(col, b.add(0.93, b.mul(wv, 0.14)))
    st = b.noise(P, 1.0, 5.0, 0.62, 0.3, seed=5, stretch=(6.0, 6.0, 0.8))
    col = b.mix(b.mul(b.step(st, 0.50, 0.72), 0.22), col, b.scale((*c, 1), 0.55))
    col = b.mix(b.mul(b.step(b.noise(P, 4.4, 4.0, 0.7, 0.7, seed=6), 0.64, 0.80), 0.28), col, (0.50, 0.50, 0.49, 1))
    col = b.mix(b.mul(w, 0.45), col, b.scale((*c, 1), 0.42))
    col = b.scale(col, b.step(b.add(up, b.mul(b.sub(mid, 0.5), 0.35)), -0.75, 0.85, lo, hi))
    return close(m, b, col, 0.88, b.add(b.mul(wv, 0.5), b.mul(wv2, 1.0)), 0.0016, 0.52, 0.15, 0.25, sheen=0.12)


def plate_tone(b, P, X):  # measured in every bay: dirty and damp under the lower stringer, lightest just above the upper one
    x, y, z = X
    port = b.step(y, -0.6, 0.6)
    bay = b.mul(b.mul(b.step(x, 18.75, 19.05), b.step(x, 21.2, 20.9)), b.sub(1.0, port))
    n = b.noise(P, 1.7, 4.0, 0.6, 0.4, seed=21)
    k = b.mul(b.sub(1.0, b.mul(bay, 0.9)), b.sub(0.36, b.mul(port, 0.17)))
    low = b.mul(b.step(z, 0.345, 0.315), b.mul(k, b.add(0.70, b.mul(n, 0.6))))
    aft = b.mul(b.mul(b.step(z, 0.62, 0.30), b.step(x, 17.0, 16.2)), b.mul(b.sub(1.0, port), b.step(z, 0.30, 0.345)))
    low = b.add(low, b.mul(aft, 0.40))
    top = b.mul(b.step(z, 0.64, 0.67), b.sub(0.20, b.mul(b.step(z, 0.68, 1.0), 0.22)))
    f = b.mul(b.sub(1.02, low), b.add(1.0, top))
    ins = b.step(b.sep(b.node("ShaderNodeTexCoord").outputs["Normal"])[2], -0.02, 0.08)
    return b.add(1.0, b.mul(ins, b.sub(f, 1.0)))  # inside only (the inner face leans up)


def make():
    hs = lambda b, P, X: b.m("MAXIMUM", every(b, X[0], 2.42, 0.012, 0.4), line(b, X[2], 0.02, 0.016))
    k = {}
    k["PAINT"] = paint("PAINT_GREY", (0.335, 0.354, 0.374), 0.40, seams=None)
    k["PLATE"] = paint("PAINT_PLATE", (0.335, 0.354, 0.374), 0.40, seams=hs, tone=plate_tone)
    k["CLEAN"] = paint("PAINT_LID", (0.345, 0.360, 0.375), 0.36, 0.7, 0.6)
    k["EDGE"] = paint("PAINT_EDGE", (0.385, 0.402, 0.418), 0.36, 0.7, 1.6)
    k["DARK"] = simple("BLACK", (0.007, 0.007, 0.008), 0.85, var=0.4, spec=0.10)
    k["BLACKP"] = simple("BLACK_PAINT", (0.011, 0.0115, 0.013), 0.80, var=0.6, spec=0.08)
    k["STEEL"] = steel()
    k["GREASE"] = simple("GREASE", (0.018, 0.016, 0.014), 0.32, bump=0.003, scale=90.0)
    k["RUBBER"] = simple("RUBBER", (0.022, 0.023, 0.024), 0.62)
    k["HULL"] = hull_paint()
    k["DECK"] = deck_paint()
    k["GDECK"] = gundeck_paint()
    k["ROPE"] = rope_mat("ROPE_LIGHT", (0.80, 0.80, 0.78), dirt=0.08)
    k["GUNMETAL"] = paint("PAINT_BARREL", (0.410, 0.480, 0.535), 0.36, 0.7, 0.8)
    k["ROPEG"] = rope_mat("ROPE_GREY", (0.47, 0.48, 0.50), pitch=0.055, dirt=0.15, low=(0.36, 0.74, 0.40))
    k["LASH"] = rope_mat("LASHING_DARK", (0.075, 0.078, 0.080), pitch=0.03, dirt=0.1)
    k["WIRE"] = simple("WIRE_DARK", (0.060, 0.064, 0.066), 0.5, var=0.3)
    k["CANVAS"] = canvas("CANVAS_GREY", (0.312, 0.298, 0.294), 0.74, 1.04)
    k["SLABP"] = paint("PAINT_SLAB", (0.150, 0.176, 0.180), 0.55, 1.0, 0.7, seams=lambda b, P, X: b.mul(every(b, X[0], 0.046, 0.007), 0.35))
    k["CANVASH"] = canvas("CANVAS_HOOD", (0.520, 0.478, 0.458), 0.70, 1.02)
    k["CANVASM"] = canvas("CANVAS_MID", (0.430, 0.436, 0.446))
    k["CANVASL"] = canvas("CANVAS_LIGHT", (0.62, 0.62, 0.625))
    k["MUFF"] = canvas("CANVAS_MUFF", (0.340, 0.362, 0.382))
    k["DRAPE"] = canvas("CANVAS_DRAPE", (0.510, 0.512, 0.520), 0.66, 1.10)
    k["MACH"] = paint("PAINT_WINCH", (0.335, 0.354, 0.374), 0.40, low=(0.36, 0.78, 0.34))
    k["VENTP"] = paint("PAINT_VENT", (0.268, 0.284, 0.300), 0.40)
    k["RAILP"] = paint("PAINT_RAIL", (0.690, 0.710, 0.735), 0.36, 0.7, 0.9)
    k["CAPP"] = paint("PAINT_CAP_SALT", (0.690, 0.710, 0.735), 0.36, 0.7, 0.9, soak=1.35)
    k["CAP2"] = None
    k["COVER"] = paint("PAINT_COVER", (0.530, 0.550, 0.575), 0.36, 0.8, 0.9)
    k["GUARD"] = paint("PAINT_GUARD", (0.034, 0.037, 0.038), 0.50, 0.9, 0.5)
    k["SHADE"] = paint("PAINT_SHADE", (0.205, 0.230, 0.245), 0.42, 0.8, 0.6)
    k["TOE"] = paint("PAINT_TOE", (0.110, 0.124, 0.134), 0.50, 0.8, 0.7)
    k["HBOX"] = paint("PAINT_HATCH", (0.335, 0.354, 0.374), 0.40, 0.35, 0.8)
    k["HAFT"] = paint("PAINT_HATCH_AFT", (0.205, 0.230, 0.245), 0.42, 0.25, 0.5)
    k["POST"] = paint("PAINT_POST", (0.300, 0.324, 0.346), 0.42, 0.9, 0.8)
    k["CAP"] = paint("PAINT_CAP", (0.480, 0.500, 0.525), 0.36, 0.8, 1.2, soak=1.25)
    k["TOEU"] = paint("PAINT_TOE_MID", (0.150, 0.165, 0.176), 0.48, 0.8, 0.7)
    k["TOEL"] = paint("PAINT_TOE_LIGHT", (0.215, 0.232, 0.246), 0.46, 0.8, 0.7)
    k.pop("CAP2")
    return k
