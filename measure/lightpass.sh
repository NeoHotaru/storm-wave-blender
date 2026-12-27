# light pass: pictures without the light map -> map; lightpass.sh <src folder> <tag> <out>
export KMP_DUPLICATE_LIB_OK=TRUE LOOK=dcsw DOWN=3; P=${PYTHON:-python}
$P $1/live.py 0 571 3 ${2}0; $P $1/live.py 726 1301 3 ${2}1
$P src/seamap.py ${2}0,${2}1 out=$3 | tail -3; echo LIGHT PASS DONE
