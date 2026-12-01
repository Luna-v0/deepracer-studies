"""Run through workspace ./run_blender.sh; edit CONCEPTS in ../source/build_concepts.py."""
import sys, runpy
from pathlib import Path
source=Path(__file__).resolve().parent.parent/'source/build_concepts.py'
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else ['all']
sys.argv=[str(source),'--','C4',*args]
runpy.run_path(str(source),run_name='__main__')
