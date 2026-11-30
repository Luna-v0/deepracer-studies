"""Import realtrack (sibling tool, read-only) without writing bytecode into its tree."""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True

TOOL_DIR = Path(__file__).resolve().parents[1]           # tools/realtrack_learned
REALTRACK_DIR = TOOL_DIR.parent / "realtrack"             # tools/realtrack
GENESIS_ASSETS = Path("/home/lunav0/.SecretProjects/deepracer-genesis/deepracer_genesis/assets")
DASH_SEQ_RESULTS = Path("/home/lunav0/.cache/claude-agent-scratch/dash-sequence/out/results_all_strict.jsonl")

if str(REALTRACK_DIR) not in sys.path:
    sys.path.insert(0, str(REALTRACK_DIR))
