# one part of the clean 1080p version with the fine structure of the white water (FINE=1) -> ${SEA_HEAVY:-heavy}/parts_fine: bash src/part_fine.sh f0 f1
cd "$(dirname "$0")/.."; n=$(printf %04d $1); O=${SEA_HEAVY:-heavy}/parts_fine; mkdir -p $O; [ -f $O/$n.mkv ] && { echo have $n; exit 0; }
export FINE=1; bash src/gpu.sh ${PYTHON:-python} src/final.py $1 $2 $O/$n.tmp.mkv ${SEA_HEAVY:-heavy}/r1920 1920 > qa/fine_$n.log 2>&1; grep -q DONE qa/fine_$n.log && mv $O/$n.tmp.mkv $O/$n.mkv; tail -1 qa/fine_$n.log
