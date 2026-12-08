"""Wall solids for rendering: convex STL prisms clipped to the domain."""

import numpy as np
import pyvista as pv


def _clip(poly, lo, hi, k):
    """Sutherland-Hodgman clip of a convex polygon to lo <= coord k <= hi."""
    for bound, keep in ((lo, lambda q: q[k] >= lo), (hi, lambda q: q[k] <= hi)):
        out = []
        for i in range(len(poly)):
            a, b = poly[i - 1], poly[i]
            if keep(b):
                if not keep(a):
                    t = (bound - a[k]) / (b[k] - a[k])
                    out.append(a + t * (b - a))
                out.append(b)
            elif keep(a):
                t = (bound - a[k]) / (b[k] - a[k])
                out.append(a + t * (b - a))
        poly = out
        if not poly:
            return poly
    return poly


def solid(m, box):
    """A convex prism STL as a capped solid clipped to the domain: its x-y outline, clipped, extruded in z."""
    v = np.asarray(m.points)
    z0, z1 = max(v[:, 2].min(), box[4]), min(v[:, 2].max(), box[5])
    xy = np.unique(np.round(v[:, :2], 12), axis=0)
    c = xy.mean(axis=0)
    xy = xy[np.argsort(np.arctan2(xy[:, 1] - c[1], xy[:, 0] - c[0]))]
    poly = _clip(_clip(list(xy), box[0], box[1], 0), box[2], box[3], 1)
    if len(poly) < 3 or z1 <= z0:
        return None
    pts = np.array([[q[0], q[1], z0] for q in poly])
    face = pv.PolyData(pts, faces=[len(pts), *range(len(pts))])
    return face.extrude((0, 0, z1 - z0), capping=True).triangulate()
