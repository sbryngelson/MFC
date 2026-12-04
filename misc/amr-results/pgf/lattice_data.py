#!/usr/bin/env python3
"""Write data/lattice_phases.dat (where MFC's subcycled lattice step loop goes) from the run logs; rerun after new rungs."""
import os

B = "/lustre/orion/cfd154/scratch/sbryngelson/amr-batch-logs/"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RUNS = [(512, "b2/rgs/bcap/np512_sub"), (2048, "b2/rgs/bcap/np2048_sub"), (4096, "b2/rgs/bcap/np4096_sub"),
        (8192, "b2/rgs/bcap/np8192_sub"), (16384, "b3/rung/l16384_sub")]
rows = []
for n, d in RUNS:
    p = B + d + "/out.txt"
    if not os.path.exists(p):
        continue
    ph = {}
    for ln in open(p, errors="replace"):
        f = ln.split()
        if ln.startswith("[phase] step-loop wall"):
            ph["loop"] = float(f[-2])
        elif ln.startswith("[phase] ") and len(f) > 3 and f[1] in ("rhs", "coarse", "regrid"):
            ph[f[1]] = float(f[3])  # max over ranks
    if {"loop", "rhs", "coarse", "regrid"} <= ph.keys():
        rows.append((n, ph["rhs"], ph["coarse"], ph["regrid"], ph["loop"] - ph["rhs"] - ph["coarse"] - ph["regrid"]))
with open(os.path.join(OUT, "lattice_phases.dat"), "w") as f:
    f.write("np rhs coarse regrid other\n" + "".join(" ".join(f"{x:.6g}" for x in r) + "\n" for r in rows))
