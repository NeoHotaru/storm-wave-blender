# whole film from the pictures: bash src/film.sh root [width] -> qa/parts/*.mkv (two halves of the frames at a time), then join, sound, comparison
# parts that exist are kept; remove one to make it again
cd "$(dirname "$0")/.."; P=${PYTHON:-python}; export KMP_DUPLICATE_LIB_OK=TRUE; ROOT=${1:-${SEA_HEAVY:-heavy}/r1920}; W=${2:-1920}; O=${SEA_HEAVY:-heavy}/parts_$W; mkdir -p $O deliver
for q in "0 120" "120 240" "240 360" "360 446" "446 480" "480 512" "512 540" "540 572" "572 726" "726 840" "840 960" "960 1080" "1080 1200" "1200 1301"; do set -- $q; n=$(printf %04d $1)
  [ -f $O/$n.mkv ] && continue; $P src/final.py $1 $2 $O/$n.tmp.mkv $ROOT $W > qa/film_$n.log 2>&1 && grep -q DONE qa/film_$n.log && mv $O/$n.tmp.mkv $O/$n.mkv || { echo "PART $1 FAILED"; tail -4 qa/film_$n.log; exit 1; }; echo "part $1-$2 $(tail -1 qa/film_$n.log)"
done; echo ALL PARTS DONE
