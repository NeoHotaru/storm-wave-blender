#!/usr/bin/env bash
# One picture of the film from nothing: ship, water, surface, render, window -> out/frame_0498.png
# About five minutes with an RTX 4060 laptop card. 从零做出片子的第 498 帧，大约五分钟。
#   BLENDER=/path/to/blender PYTHON=python bash demo.sh
set -e
cd "$(dirname "$0")"
export PYTHON="${PYTHON:-python}" BLENDER="${BLENDER:-blender}" SEA_HEAVY="${SEA_HEAVY:-$PWD/heavy}" KMP_DUPLICATE_LIB_OK=TRUE
mkdir -p out "$SEA_HEAVY/ship" "$SEA_HEAVY/tex"

echo "1/6  ship";            [ -f "$SEA_HEAVY/ship/ship.blend" ] || "$BLENDER" -b --factory-startup -P ship/build.py > out/ship.log 2>&1
echo "2/6  ship for the water solver"; [ -f "$SEA_HEAVY/ship/sdf.npz" ] || "$PYTHON" src/mksdf.py ship/ref/collision.npz > out/sdf.log 2>&1
echo "3/6  foam textures";   [ -f "$SEA_HEAVY/tex/foamF.npy" ] || { "$PYTHON" src/foamtex.py && "$PYTHON" src/foamtex2.py; } > out/foam.log 2>&1
echo "4/6  water, 63 frames, up to 20 million particles"
"$PYTHON" src/sim.py 435 498 "$SEA_HEAVY/full/d2" .3 498 > out/sim.log 2>&1
echo "5/6  surface and Blender"
rm -f "$SEA_HEAVY/r1920/d2/0498.exr"
"$PYTHON" src/rend.py d2 498 498 > out/render.log 2>&1
echo "6/6  mist, window, phone"
"$PYTHON" src/final.py 498 499 out/frame.mkv "$SEA_HEAVY/r1920" > out/final.log 2>&1
ffmpeg -y -v error -i out/frame.mkv -frames:v 1 -update 1 out/frame_0498.png
echo "done: out/frame_0498.png"
