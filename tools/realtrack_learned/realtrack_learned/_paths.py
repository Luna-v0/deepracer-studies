"""Import realtrack (sibling tool, read-only) without writing bytecode into its tree."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

TOOL_DIR = Path(__file__).resolve().parents[1]           # tools/realtrack_learned
REALTRACK_DIR = TOOL_DIR.parent / "realtrack"             # tools/realtrack
#: genesis asset tree (URDF and meshes). Defaults to the sibling checkout of the
#: documented layout; set REALTRACK_GENESIS_ASSETS for any other one.
GENESIS_ASSETS = Path(os.environ.get("REALTRACK_GENESIS_ASSETS")
                      or TOOL_DIR.parents[1].parent / "deepracer-genesis"
                      / "deepracer_genesis" / "assets")
#: dash-sequence results file — a scratch artifact, in no repository.
DASH_SEQ_RESULTS = Path(
    os.environ.get("REALTRACK_DASH_SEQ_RESULTS")
    or Path.home() / ".cache/claude-agent-scratch/dash-sequence/out/results_all_strict.jsonl"
)

if str(REALTRACK_DIR) not in sys.path:
    sys.path.insert(0, str(REALTRACK_DIR))
