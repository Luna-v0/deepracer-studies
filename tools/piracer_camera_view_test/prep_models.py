"""Convert the car model v3 (glb, Y-up, metres) to a vehicle-frame metres OBJ without the camera's own parts; read-only inputs."""
import sys
from pathlib import Path
import numpy as np, trimesh

HERE = Path(__file__).resolve().parent
BASE = Path("/home/lunav0/.SecretProjects/deepracer-studies/tools/piracer_bodywork_fable/model")
R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)   # glTF Y-up -> vehicle Z-up (x fwd, y left, z up)

def convert(src: Path, dst: Path, drop_prefix=("Camera_lens_", "Camera_Module", "Camera_mount", "Camera_FFC")):
    s = trimesh.load(str(src))
    meshes = []
    kept, dropped = 0, []
    for node in s.graph.nodes_geometry:
        T, gname = s.graph[node]
        g = s.geometry[gname]
        if node.startswith(drop_prefix):
            dropped.append(node); continue
        V = trimesh.transform_points(g.vertices, T) @ R.T          # metres, vehicle frame
        F = g.faces
        # R has det +1 (rotation), winding preserved
        meshes.append(trimesh.Trimesh(V, F, process=False))
        kept += 1
    m = trimesh.util.concatenate(meshes)
    m.export(str(dst))
    print(src.parent.name, "kept", kept, "dropped", dropped, "bounds_mm", (m.bounds * 1000).round(1).tolist())

if __name__ == "__main__":
    (HERE / "models").mkdir(exist_ok=True)
    for name, d in (("astra", "out"), ("fable", "out_fable")):
        convert(BASE / d / "piracer_merged.glb", HERE / "models" / f"car_{name}.obj")
