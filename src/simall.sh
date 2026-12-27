# all simulations of the film: six stretches, each starts from the calm long waves, its first frames are thrown away. About half an hour and 27 GB.
cd "$(dirname "$0")/.."
export KMP_DUPLICATE_LIB_OK=TRUE
P=${PYTHON:-python}
O=${SEA_HEAVY:-heavy}/full
mkdir -p qa

#              from   to  folder  grid  first frame that is kept
$P src/sim.py   435  575  $O/d2   .3    446 > qa/sim_d2.log 2>&1      # the giant wave
$P src/sim.py   -30  340  $O/a    .3    0   > qa/sim_a.log  2>&1
$P src/sim.py   312  400  $O/b    .3    330 > qa/sim_b.log  2>&1
$P src/sim.py   378  456  $O/c    .3    390 > qa/sim_c.log  2>&1
$P src/sim.py   690 1056  $O/e1   .3    726 > qa/sim_e1.log 2>&1
$P src/sim.py   690 1301  $O/e    .3   1044 > qa/sim_e.log  2>&1
echo ALL DONE
