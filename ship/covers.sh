# runs all stages of the gun cover simulation (about 90 s): bash covers.sh
cd "$(dirname "$0")"; Q="${BLENDER:-blender} -b --factory-startup -P cover_quads.py --"; mkdir -p tmp
python cover_sim.py grid && (python cover_sim.py bags & python cover_sim.py core & wait) && ($Q low 2>&1 | grep -E "merge|saved|Error" & $Q hood 2>&1 | grep -E "merge|saved|Error" & wait)
python cover_sim.py low A | tail -2; (python cover_sim.py low B | tail -2 & python cover_sim.py hood A | tail -3 & wait); python cover_sim.py hood B | tail -3
python cover_warp.py
