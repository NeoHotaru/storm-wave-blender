"""Where things are.
PROJ     this folder
HEAVY    simulation, meshes, pictures (about 60 GB for the whole film): environment variable SEA_HEAVY, otherwise ./heavy
PYTHON   python with the packages of requirements.txt, BLENDER   Blender 5.1 or newer: environment variables of the same name"""

import os, sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/") + "/"
HEAVY = (os.environ.get("SEA_HEAVY") or PROJ + "heavy").replace("\\", "/").rstrip("/") + "/"
BLENDER = os.environ.get("BLENDER", "blender")
PYTHON = os.environ.get("PYTHON") or ("python" if "blender" in sys.executable.lower() else sys.executable)
