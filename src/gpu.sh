# run a picture test beside the final render: waits until the big surface step is over, holds the next one back. bash src/gpu.sh command...   (several at a time are fine: the last one lets the render go on)
n=0; while [ -f ${SEA_HEAVY:-heavy}/WMESH ] && [ $n -lt 300 ]; do sleep 1; n=$((n+1)); done
mkdir -p ${SEA_HEAVY:-heavy}/comp.d; t=${SEA_HEAVY:-heavy}/comp.d/$$; touch $t ${SEA_HEAVY:-heavy}/COMP; export KMP_DUPLICATE_LIB_OK=TRUE; "$@"; r=$?; rm -f $t; [ -z "$(ls ${SEA_HEAVY:-heavy}/comp.d)" ] && rm -f ${SEA_HEAVY:-heavy}/COMP; exit $r
