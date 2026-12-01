"""Regenerate Fable's detailed + assembly scene into piracer_compare/fable_build without touching tools/piracer_model.

Run through run_blender.sh:
    scripts/run_blender.sh scripts/build_fable.py -- --out fable_build --params ../piracer_model/piracer_params.yaml --assembly --detail --no-render
It only executes Fable's own build_piracer.py (unmodified) with sys.dont_write_bytecode set, so no .pyc lands in
tools/piracer_model/__pycache__, and every output goes to --out.
"""
import os
import runpy
import sys

sys.dont_write_bytecode = True
# build_piracer.py finds the user's CAD drawings and the rpi4 mesh under ~ : point ~ back at the real home for that lookup only
if os.environ.get("REAL_HOME"):
    os.environ["HOME"] = os.environ["REAL_HOME"]
FABLE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "piracer_model", "build_piracer.py"))
runpy.run_path(FABLE, run_name="__main__")
