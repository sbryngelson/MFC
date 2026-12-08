#!/usr/bin/env python3
"""Prepare scramjet frames for Blender: per step an .npz of T, Y_OH, Y_H2 (gas cells only) on the cell-centre grid,
plus a mid-span schlieren PNG; once, the wall solids (STL prisms clipped to the domain) as PLY meshes.
Usage: prep.py CASE_DIR [STEP ...]  (default: every saved step).  Output: CASE_DIR/blend/."""

import glob
import os
import sys

import numpy as np
import pyvista as pv

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "toolchain"))  # MFC toolchain
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mfc.viz.silo_reader import assemble_silo  # noqa: E402
from geom import solid  # noqa: E402  (convex STL prism -> capped solid clipped to the domain)

case = os.path.abspath(sys.argv[1])
out = os.path.join(case, "blend")
os.makedirs(out, exist_ok=True)
steps = [int(s) for s in sys.argv[2:]] or sorted(int(os.path.basename(f)[:-5]) for f in glob.glob(os.path.join(case, "silo_hdf5", "p0", "*.silo")))
names = ("floor_isolator", "floor_combustor", "cavity_floor", "ceiling", "ramp")

dt_save = None
for step in steps:
    d = assemble_silo(case, step)
    box = (d.x_cc[0], d.x_cc[-1], -0.012, 0.036, d.z_cc[0], d.z_cc[-1])
    if not os.path.exists(os.path.join(out, "ramp.ply")):
        for n in names:
            m = solid(pv.read(os.path.join(case, f"{n}.stl")), box)
            if m is not None:
                m.save(os.path.join(out, f"{n}.ply"))
    gas = d.variables["ib_markers"] < 0.5
    fields = {}
    for n in ("T", "Y_OH", "Y_H2"):
        a = np.array(d.variables[n], dtype=np.float32)
        a[~gas] = 900.0 if n == "T" else 0.0
        fields[n] = a
    np.savez(os.path.join(out, f"f_{step:06d}.npz"), x=d.x_cc, y=d.y_cc, z=d.z_cc, **fields)
    # mid-span numerical schlieren, as an 8-bit image (x right, y up) for the far wall
    # MFC writes exp(-alpha |grad rho| / max |grad rho|) with alpha = 40, which saturates; undo it and re-map
    s = np.array(d.variables["schlieren"][:, :, len(d.z_cc) // 2], dtype=np.float64)
    gmag = -np.log(np.clip(s, 1e-30, 1.0)) / 40.0
    gmag[~gas[:, :, len(d.z_cc) // 2]] = 0.0
    ref = np.percentile(gmag[gas[:, :, len(d.z_cc) // 2]], 99.5)
    img = (255 * np.clip(gmag / ref, 0, 1) ** 0.55).astype(np.uint8).T[::-1]  # bright = strong gradient; rows = y from the top
    try:
        from PIL import Image

        Image.fromarray(img).save(os.path.join(out, f"s_{step:06d}.png"))
    except ImportError:
        pv.wrap(img).save(os.path.join(out, f"s_{step:06d}.png"))
    print(step, flush=True)
