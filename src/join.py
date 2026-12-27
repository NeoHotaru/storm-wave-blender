"""Finished parts -> films with sound.
python src/join.py partsdir [out=deliver/1_sea.mp4] [sound=ref/orig.mp4 (sound of the clip, for comparing) | sound/mix6.wav (my own mix)] [rate=620] [only=film]
  1_sea.mp4            main film: same size, frame rate and bit rate as the original file (soft.py)
  2_side_by_side.mp4   original above, mine below, both enlarged the same way, sound of the original
  3_sea_1080p.mp4      the same film straight out of the render, 1920 wide
only=film: main film and 1080p version under the name given with out=
only=mux: main film and comparison again from the soft picture that is already there
only=big fine=heavy/parts_fine: only the 1080p version, with the parts that have the fine white water"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, os, glob, subprocess

R = PROJ
ar = [q for q in sys.argv[1:] if "=" not in q]
op = dict(q.split("=", 1) for q in sys.argv[1:] if "=" in q)
PD = ar[0]
SND = op.get("sound", R + "ref/orig.mp4")
OUT = op.get("out", R + "deliver/1_sea.mp4")
OUT = OUT if ":" in OUT else R + OUT
os.makedirs(os.path.dirname(OUT), exist_ok=True)
L = sorted(glob.glob(PD + "/[0-9][0-9][0-9][0-9].mkv"))
open(PD + "/list.txt", "w").write("".join(f"file '{p}'\n".replace("\\", "/") for p in L))
FONT = "C\\:/Windows/Fonts/msyh.ttc"
TAG = ["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart"]
N = "1301"


def go(*a):  # writes beside the target and swaps at the end: a film that is open in a player is never half written
    t = os.path.splitext(a[-1])[0] + ".part" + os.path.splitext(a[-1])[1]
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", *a[:-1], t], capture_output=True, text=True, errors="replace")
    print(r.stderr[-800:] if r.returncode else "ok " + a[-1], flush=True)
    if r.returncode:
        sys.exit(1)
    os.replace(t, a[-1])


soft = f"{HEAVY}soft/{os.path.splitext(os.path.basename(OUT))[0]}_626.mkv"
os.makedirs(os.path.dirname(soft), exist_ok=True)
if op.get("only") not in ("big", "mux", "film_mux"):
    subprocess.run([sys.executable, R + "src/soft.py", soft, *L, "rate=" + op.get("rate", "620")], check=True)
D = str(1301 * 1000 / 29921)
if op.get("only") != "big":
    go("-i", soft, "-map", "0:v", "-c", "copy", "-f", "h264", soft[:-4] + ".h264")
    go(
        "-framerate",
        "29921/1000",
        "-f",
        "h264",
        "-i",
        soft[:-4] + ".h264",
        "-i",
        SND,
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "copy",
        "-video_track_timescale",
        "29921",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-t",
        D,
        *TAG[-2:],
        OUT,
    )  # exact time of every frame (mkv only knows milliseconds)
big = OUT.replace("1_sea.mp4", "3_sea.mp4") if OUT.endswith("1_sea.mp4") else OUT
big = big[:-4] + "_1080p.mp4"
FD = op.get("fine", PD)
LB = PD + "/list_big.txt"
open(LB, "w").write(
    "".join(f"file '{FD + '/' + os.path.basename(p) if os.path.exists(FD + '/' + os.path.basename(p)) else p}'\n".replace("\\", "/") for p in L)
)
print(open(LB).read())
if op.get("only") not in ("mux", "film_mux"):
    go(
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        LB,
        "-i",
        SND,
        "-filter_complex",
        "[0:v]settb=1/29921,setpts=N*1000[v]",
        "-map",
        "[v]",
        "-map",
        "1:a",
        "-fps_mode",
        "passthrough",
        "-video_track_timescale",
        "29921",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        *TAG,
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-t",
        D,
        big,
    )
if op.get("only") not in ("film", "big", "film_mux"):
    lab = lambda t: f"drawtext=fontfile='{FONT}':text='{t}':x=30:y=26:fontsize=36:fontcolor=white:shadowcolor=black@0.7:shadowx=2:shadowy=2"
    up = "settb=1/29921,setpts=N*1000,scale=1252:720:flags=bicubic,setsar=1"  # both halves on the same clock, frame for frame
    go(
        "-i",
        R + "ref/orig.mp4",
        "-i",
        soft,
        "-filter_complex",
        f"[0:v]{up},{lab('原片')}[a];[1:v]{up},{lab('Blender')}[b];[a][b]vstack=inputs=2[v]",
        "-map",
        "[v]",
        "-map",
        "0:a",
        "-fps_mode",
        "passthrough",
        "-video_track_timescale",
        "29921",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        *TAG,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-t",
        D,
        os.path.join(os.path.dirname(OUT), "2_side_by_side.mp4"),
    )
