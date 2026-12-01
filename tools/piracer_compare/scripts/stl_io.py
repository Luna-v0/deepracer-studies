"""Minimal STL reader (binary or ASCII) -> (n, 3, 3) float64 triangle array, plus connected-shell splitting."""
import struct

import numpy as np


def read_stl(path):
    data = open(path, "rb").read()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
            return rec["v"].astype(np.float64)
    tris, cur = [], []
    for line in data.decode("ascii", "replace").splitlines():
        t = line.strip().split()
        if t and t[0] == "vertex":
            cur.append([float(x) for x in t[1:4]])
            if len(cur) == 3:
                tris.append(cur); cur = []
    return np.array(tris, dtype=np.float64)


def shells(tris, decimals=7):
    """Split a triangle soup into connected shells (vertices welded by rounding). Returns a list of index arrays."""
    v = np.round(tris.reshape(-1, 3), decimals)
    _, inv = np.unique(v, axis=0, return_inverse=True)
    inv = inv.reshape(-1, 3)
    parent = np.arange(inv.max() + 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a, b, c in inv:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra; parent[find(rc)] = ra
    roots = np.array([find(a) for a in inv[:, 0]])
    return [np.nonzero(roots == r)[0] for r in np.unique(roots)]
