"""Camera of the clip in ship axes (metres, real scale). x forward, y to port, z up, foredeck plane z = 0, origin under the eye on the deck plane.
uv are pixels of 'key 0' (626 x 360 picture, pixel centres at whole numbers); the stacked reference picture ref/ship_sr.png has uv = (X / 3 - 160, Y / 3 - 60) approximately ((X - 1) / 3 - 160 exactly).
"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import json, numpy as np
from scipy.spatial.transform import Rotation as Ro

R = PROJ
m = np.load(R + "ref/motion.npz")
M0, E0, F, C = m["M0"], m["E0"], float(m["f"]), np.array([312.5, 179.5])


def pose(frame=None):  # rows of M: right, down, forward of the camera in ship axes; E = eye
    if frame is None:
        return M0, E0
    c = m["cam"][frame + 60]
    return Ro.from_rotvec(c[:3]).as_matrix() @ M0, E0 + c[3:]


def project(P, frame=None):
    M, E = pose(frame)
    X = (np.atleast_2d(P) - E) @ M.T
    return X[:, :2] / X[:, 2:] * F + C


def ray(uv, frame=None):
    M, E = pose(frame)
    return E, np.r_[(np.array(uv, float) - C) / F, 1] @ M


def onplane(uv, z=0.0, frame=None):
    E, d = ray(uv, frame)
    return E + d * ((z - E[2]) / d[2])  # point of the ray at height z


def atx(uv, x, frame=None):
    E, d = ray(uv, frame)
    return E + d * ((x - E[0]) / d[0])  # point of the ray at distance x forward


def blender_matrix(frame=None):
    M, E = pose(frame)
    a = np.eye(4)
    a[:3, 0], a[:3, 1], a[:3, 2], a[:3, 3] = M[0], -M[1], -M[2], E
    return a  # camera.matrix_world; lens = 29.134 mm on a 36 mm sensor (horizontal fit), 626:360, no shift


if __name__ == "__main__":
    c = np.load(R + "ref/cam0.npz")
    s = 0.78
    T, B, P = c["tops"] * s, c["feet"] * s, c["plates"] * s
    pr = lambda q: [round(float(x), 3) for x in q]
    d = {
        "frames_top_on_rail_port": [pr(q) for q in T],
        "frames_foot_on_deck_port": [pr(q) for q in B],
        "end_plate_feet_port_outer_inner": [pr(q) for q in P],
        "note": "starboard = mirrored y",
    }
    d["platform_front_left_corner_top"] = pr(onplane((390, 312.5), 0.7))
    d["platform_45deg_end"] = pr(onplane((317.5, 380), 0.7))
    d["platform_front_right_where_gun_hides_it"] = pr(onplane((560, 321.5), 0.7))
    d["white_circle_centre"] = pr(onplane((345.5, 288)))
    d["hatch_lid_corners_z1.5"] = [pr(onplane(q, 1.5)) for q in ((499, 349), (549, 350), (581, 384), (526, 382))]
    d["yellow_black_arc_points"] = [pr(onplane(q, 0.7)) for q in ((463, 322), (453, 345), (463, 366), (490, 400), (527, 427), (560, 427), (588, 400))]
    d["bollards_aft_tops"] = [pr(onplane(q, 0.45)) for q in ((313, 328.5), (332, 321))]
    d["bollards_front_port_tops"] = [pr(onplane(q, 0.45)) for q in ((350, 229), (361.5, 233))]
    d["bollards_front_centre_tops"] = [pr(onplane(q, 0.45)) for q in ((376, 215), (380.5, 221))]
    d["bollards_front_starboard_tops"] = [pr(onplane(q, 0.45)) for q in ((414, 236.5), (420, 233.5))]
    d["windlass_feet"] = [pr(onplane(q)) for q in ((398, 297), (432, 303), (452, 300))]
    d["rail_posts_on_platform_foot"] = [pr(onplane(q, 0.7)) for q in ((401.5, 403), (470.5, 336), (528, 338))]
    d["gun_canvas_bag_outline_at_x9"] = [
        pr(atx(q, 9.0)) for q in ((560, 330), (583, 270), (610, 244), (650, 252), (672, 275), (680, 340), (600, 372))
    ]
    d["gun_barrel_tip_at_x12.1"] = pr(atx((547, 229), 12.1))
    d["gun_barrel_root_at_x9.6"] = pr(atx((590, 248), 9.6))
    d["port_railing_top"] = [pr(atx(q, x)) for q, x in (((290, 273), 13.7), ((250, 355), 9.0), ((232, 418), 7.2))]
    json.dump(d, open(R + "ref/ship_points.json", "w"), indent=1)
    print(json.dumps(d)[:3000])
    print(
        np.abs(
            project(T)
            - np.array([(285, 240), (296, 231), (303.5, 221.5), (310.5, 211.5), (317.5, 203), (324, 196), (329, 190), (337, 185.5), (355, 183)])
        ).max()
    )
