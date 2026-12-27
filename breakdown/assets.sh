# pictures for the breakdown film, everything that needs the graphics card (after the final render): bash breakdown/assets.sh
cd "$(dirname "$0")/.."; P=${PYTHON:-python}; BL=${BLENDER:-blender}; B=${SEA_HEAVY:-heavy}/bd; export KMP_DUPLICATE_LIB_OK=TRUE
[ $(ls $B/m_knife/*.npz 2>/dev/null | wc -l) -ge 46 ] || $P breakdown/out_mesh.py d2 498 $B/m_knife cut knife=46 > qa/bd_knife.log 2>&1; echo knife $(ls $B/m_knife | wc -l)
$P breakdown/jobs.py; mkdir -p $B/fly $B/side
$BL -b --factory-startup -P breakdown/out_render.py -- 498 x $B/tmp 1920 1080 48 jobs=$B/jobs_fly.json > qa/bd_fly.log 2>&1; echo fly $(ls $B/fly | wc -l)
$BL -b --factory-startup -P breakdown/out_render.py -- 498 x $B/tmp 1920 1080 48 jobs=$B/jobs_side.json > qa/bd_side.log 2>&1; echo side $(ls $B/side | wc -l)
$P breakdown/topview.py $B/top 300 158 > qa/bd_top.log 2>&1; echo top $(ls $B/top/*.png | wc -l)
$P breakdown/layers.py > qa/bd_layers.log 2>&1; echo layers $(ls $B/layers | wc -l); echo ASSETS DONE
