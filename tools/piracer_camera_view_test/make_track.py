"""Build the user's own stadium track (realtrack twin: lara_stadium, the printed lab track) as an OBJ with genesis' own track_builder.

Reads the route from the realtrack twin (read-only), writes only under ./track/.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/lunav0/.SecretProjects/deepracer-genesis")
from deepracer_genesis.tools.track_builder import build_track_mesh  # noqa: E402

HERE = Path(__file__).resolve().parent
ROUTE = Path("/home/lunav0/.SecretProjects/deepracer-studies/tools/realtrack/twin/lara_stadium.npy")

route = np.load(ROUTE)
print("route", route.shape, "x", route[:, 0].min(), route[:, 0].max(), "y", route[:, 1].min(), route[:, 1].max())
out = HERE / "track" / "lara_stadium.obj"
# twin README: dashes 0.193 on / 0.193 off, line 0.04, grass (92,138,92); field quad + no wall (the lab has a floor, not a wall)
build_track_mesh(route, str(out), line_width=0.04, dash_len=0.193, dash_gap=0.193, field=(92, 138, 92))
np.save(HERE / "track" / "lara_stadium_route.npy", route)
print("wrote", out)
