#!/usr/bin/env python3
# 3D dual-mode scramjet combustor, laid out after the University of Virginia Supersonic Combustion Facility
# (UVaSCF): a closed rectangular duct carrying Mach 2 vitiated air; a 10-degree compression-ramp fuel injector
# whose base blows H2 downstream; a cavity flame holder (L/D = 4, 22.5-degree aft ramp) with a pilot H2 port in
# its floor; and a combustor whose top wall diverges at 2.9 degrees from the cavity onward.
#
# Every wall is an STL immersed boundary written by this script (convex prisms, so the winding-number inside
# test is exact). The side walls are the domain's z boundaries (no-slip). Each fuel port is its own body
# (one port per body): the ramp, and the block that forms the cavity floor.
#
# Units: SI. Dimensions in mm below, converted with MM.
import argparse
import json
import math
import os
import sys

import cantera as ct

parser = argparse.ArgumentParser(prog="3D_scramjet")
parser.add_argument("--mfc", type=json.loads, default="{}", metavar="DICT", help="MFC toolchain state.")
parser.add_argument("--dx", type=float, default=0.3, help="Cell size [mm]: 0.3 (15M cells; the run in media/), 0.75 for a 1M-cell smoke test, 0.15 (123M).")
parser.add_argument("--tend", type=float, default=600e-6, help="Physical end time [s] (600e-6 is about three flow-throughs).")
parser.add_argument("--tsave", type=float, default=5e-6, help="Output interval [s].")
parser.add_argument("--cfl", type=float, default=0.2, help="Target CFL (adaptive dt).")
parser.add_argument("--noreact", action="store_true", help="Cold flow: reactions off.")
parser.add_argument("--mech", default="h2o2.yaml", help="Cantera mechanism: h2o2.yaml, or mech/burke9.yaml (Burke et al. 2012, pruned to the 9 species present).")
parser.add_argument("--nopilot", action="store_true", help="No hot ignition kernel in the cavity at t = 0.")
args = parser.parse_args()

MM = 1e-3
HERE = os.path.dirname(os.path.abspath(__file__))
ctfile = args.mech if args.mech == "h2o2.yaml" else os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), args.mech))

# geometry [mm]
X0, X1 = 0.0, 231.0  # domain, streamwise
Y0, Y1 = -12.0, 36.0  # domain, wall-normal (floor of the isolator at y = 0)
Z0, Z1 = 0.0, 37.5  # domain = duct width; the side walls are the z boundaries
W = Z1 - Z0
H0 = 25.4  # isolator / combustor entrance height
XR0, HR = 30.0, 6.35  # ramp injector: leading edge, base height
LR = HR / math.tan(math.radians(10.0))  # 10-degree compression ramp
XR1 = XR0 + LR  # ramp base (the injection face)
WR = 2.0 * HR  # ramp width, centred in the span
XC0, DC = 100.0, 9.0  # cavity leading edge and depth
XC1 = XC0 + 4.0 * DC  # cavity floor ends (L/D = 4)
XC2 = XC1 + DC / math.tan(math.radians(22.5))  # aft ramp meets the floor
DIV = math.radians(2.9)  # combustor divergence of the top wall, from XC0
PAD = 5.0  # walls run this far past the domain ends


def ceiling(x):
    return H0 + max(0.0, x - XC0) * math.tan(DIV)


# STL writer
def prism(poly, z0, z1):
    """Triangles of a right prism: convex polygon poly (x, y), counterclockwise, extruded over [z0, z1]."""
    tris = []
    n = len(poly)
    bot = [(x, y, z0) for x, y in poly]
    top = [(x, y, z1) for x, y in poly]
    for i in range(1, n - 1):  # caps (fan): bottom faces -z, top faces +z
        tris.append((bot[0], bot[i + 1], bot[i]))
        tris.append((top[0], top[i], top[i + 1]))
    for i in range(n):  # sides, outward for a counterclockwise polygon
        j = (i + 1) % n
        tris.append((bot[i], bot[j], top[j]))
        tris.append((bot[i], top[j], top[i]))
    return tris


def write_stl(name, tris):
    path = os.path.join(HERE, f"{name}.stl")
    with open(path, "w") as f:
        f.write(f"solid {name}\n")
        for a, b, c in tris:
            u = [b[k] - a[k] for k in range(3)]
            v = [c[k] - a[k] for k in range(3)]
            nrm = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
            ln = math.sqrt(sum(q * q for q in nrm)) or 1.0
            f.write("  facet normal {:.6e} {:.6e} {:.6e}\n    outer loop\n".format(*(q / ln for q in nrm)))
            for p in (a, b, c):
                f.write("      vertex {:.9e} {:.9e} {:.9e}\n".format(*(q * MM for q in p)))
            f.write("    endloop\n  endfacet\n")
        f.write(f"endsolid {name}\n")
    return path


ZW0, ZW1 = Z0 - PAD, Z1 + PAD  # the walls run through the side walls
YB = Y0 - PAD
yc = ceiling(X1 + PAD)
# body: (name, polygon in x-y [mm], z range [mm], centroid [mm] inside the body)
bodies = {
    "floor_isolator": ([(X0 - PAD, YB), (XC0, YB), (XC0, 0.0), (X0 - PAD, 0.0)], (ZW0, ZW1), (0.5 * (X0 + XC0), -6.0, 0.5 * W)),
    "floor_combustor": ([(XC1, YB), (X1 + PAD, YB), (X1 + PAD, 0.0), (XC2, 0.0), (XC1, -DC)], (ZW0, ZW1), (0.5 * (XC2 + X1), -6.0, 0.5 * W)),
    "cavity_floor": ([(XC0, YB), (XC1, YB), (XC1, -DC), (XC0, -DC)], (ZW0, ZW1), (0.5 * (XC0 + XC1), 0.5 * (Y0 - DC), 0.5 * W)),
    "ceiling": ([(X0 - PAD, H0), (XC0, H0), (X1 + PAD, yc), (X1 + PAD, Y1 + PAD), (X0 - PAD, Y1 + PAD)], (ZW0, ZW1), (0.5 * (X0 + X1), 0.5 * (yc + Y1), 0.5 * W)),
    "ramp": ([(XR0, 0.0), (XR1, 0.0), (XR1, HR)], (0.5 * (W - WR), 0.5 * (W + WR)), (XR1 - 2.5, 2.8, 0.5 * W)),
}
paths = {name: write_stl(name, prism(poly, *zr)) for name, (poly, zr, _) in bodies.items()}

# flow
# Vitiated air (a combustion-heated facility's O2-replenished air) at Mach 2: 900 K, 80 kPa static (about
# 1600 K stagnation, a Mach 5-6 flight enthalpy). The freestream carries no fuel.
air = ct.Solution(ctfile)
air.TPX = 900.0, 80.0e3, "O2:0.21,N2:0.69,H2O:0.10"
M_in = 2.0
u_in = M_in * air.sound_speed
mu0 = air.viscosity
# Hot ignition kernel in the cavity at t = 0 (a pilot / spark): the same air at 2000 K, at rest
hot = ct.Solution(ctfile)
hot.TPX = 2000.0, air.P, air.X

dx = args.dx
nx, ny, nz = (round((b - a) / dx) for a, b in ((X0, X1), (Y0, Y1), (Z0, Z1)))
c_max = u_in + 2300.0  # H2 at the port temperature sounds at about 2300 m/s
dt0 = args.cfl * dx * MM / c_max

print(f"air: rho={air.density:.4f} c={air.sound_speed:.1f} u={u_in:.1f} m/s | grid {nx}x{ny}x{nz} = {nx * ny * nz / 1e6:.2f}M cells", file=sys.stderr)

case = {
    "run_time_info": "T",
    "x_domain%beg": X0 * MM,
    "x_domain%end": X1 * MM,
    "y_domain%beg": Y0 * MM,
    "y_domain%end": Y1 * MM,
    "z_domain%beg": Z0 * MM,
    "z_domain%end": Z1 * MM,
    "m": nx - 1,
    "n": ny - 1,
    "p": nz - 1,
    "cyl_coord": "F",
    "dt": dt0,
    "cfl_adap_dt": "T",
    "cfl_target": args.cfl,
    "n_start": 0,
    "t_stop": args.tend,
    "t_save": args.tsave,
    "parallel_io": "T",
    # Algorithm
    "model_eqns": 2,
    "num_fluids": 1,
    "num_patches": 1 if args.nopilot else 2,
    "mpp_lim": "F",
    "mixture_err": "T",
    "time_stepper": 3,
    "weno_order": 5,
    "weno_eps": 1e-16,
    "mapped_weno": "T",
    "mp_weno": "T",
    "weno_avg": "T",
    "weno_Re_flux": "T",
    "null_weights": "F",
    "riemann_solver": "hllc",
    "wave_speeds": "direct",
    "avg_state": "arithmetic",
    "face_bound": 1,
    "fd_order": 2,
    "viscous": "T",
    # BCs: supersonic inflow, extrapolated outflow; the floor and ceiling are inside the wall bodies; no-slip side walls
    "bc_x%beg": -11,
    "bc_x%end": -3,  # extrapolation: the subsonic wall layers leave through it too
    "bc_y%beg": -15,
    "bc_y%end": -15,
    "bc_z%beg": -16,
    "bc_z%end": -16,
    # H2/O2 chemistry (h2o2.yaml, with N2) with mixture-averaged diffusion
    "chemistry": "T",
    "chem_params%diffusion": "T",
    "chem_params%reactions": "F" if args.noreact else "T",
    "chem_params%reaction_substeps": 4,
    "cantera_file": ctfile,
    "chem_wrt_T": "T",
    # Walls and injectors: STL immersed boundaries
    "ib": "T",
    "num_ibs": len(bodies),
    "num_stl_models": len(bodies),
    # Output
    "format": 1,
    "precision": 2,
    "prim_vars_wrt": "T",
    "schlieren_wrt": "T",
    "schlieren_alpha(1)": 40.0,
    # Patch 1: the Mach 2 vitiated air fills the duct
    "patch_icpp(1)%geometry": 9,
    "patch_icpp(1)%x_centroid": 0.5 * (X0 + X1) * MM,
    "patch_icpp(1)%y_centroid": 0.5 * (Y0 + Y1) * MM,
    "patch_icpp(1)%z_centroid": 0.5 * (Z0 + Z1) * MM,
    "patch_icpp(1)%length_x": (X1 - X0) * MM,
    "patch_icpp(1)%length_y": (Y1 - Y0) * MM,
    "patch_icpp(1)%length_z": (Z1 - Z0) * MM,
    "patch_icpp(1)%vel(1)": u_in,
    "patch_icpp(1)%vel(2)": 0.0,
    "patch_icpp(1)%vel(3)": 0.0,
    "patch_icpp(1)%pres": air.P,
    "patch_icpp(1)%alpha_rho(1)": air.density,
    "patch_icpp(1)%alpha(1)": 1.0,
    # Fluid: calorically perfect placeholder; chemistry supplies the thermodynamics
    "fluid_pp(1)%gamma": 1.0 / (1.4 - 1.0),
    "fluid_pp(1)%eos": "stiffened_gas",
    "fluid_pp(1)%pi_inf": 0.0,
    "fluid_pp(1)%Re(1)": 1.0 / mu0,
}
if not args.nopilot:  # patch 2: hot kernel filling the cavity below the isolator floor
    case.update(
        {
            "patch_icpp(2)%geometry": 9,
            "patch_icpp(2)%alter_patch(1)": "T",
            "patch_icpp(2)%x_centroid": 0.5 * (XC0 + XC1) * MM,
            "patch_icpp(2)%y_centroid": -0.5 * DC * MM,
            "patch_icpp(2)%z_centroid": 0.5 * W * MM,
            "patch_icpp(2)%length_x": (XC1 - XC0) * MM,
            "patch_icpp(2)%length_y": DC * MM,
            "patch_icpp(2)%length_z": W * MM,
            "patch_icpp(2)%vel(1)": 0.0,
            "patch_icpp(2)%vel(2)": 0.0,
            "patch_icpp(2)%vel(3)": 0.0,
            "patch_icpp(2)%pres": hot.P,
            "patch_icpp(2)%alpha_rho(1)": hot.density,
            "patch_icpp(2)%alpha(1)": 1.0,
        }
    )
for i in range(len(air.Y)):
    case[f"patch_icpp(1)%Y({i + 1})"] = float(air.Y[i])
    if not args.nopilot:
        case[f"patch_icpp(2)%Y({i + 1})"] = float(hot.Y[i])
    case[f"chem_wrt_Y({i + 1})"] = "T"

# Fuel ports: (inj_center relative to the centroid [mm], port radius [mm], blowing speed [m/s])
ports = {
    # ramp base: H2 blown downstream along the ramp's centreline
    # the centroid sits 2.5 mm upstream of the base on a horizontal axis, so the sloped top stays out of the port
    "ramp": ((2.5, 0.0, 0.0), 1.5, 800.0),
    # cavity floor: a gentle pilot jet up into the recirculation
    "cavity_floor": ((0.0, -DC - 0.5 * (Y0 - DC), 0.0), 3.0, 100.0),
}
for i, (name, (_, _, cen)) in enumerate(bodies.items(), 1):
    case.update(
        {
            f"patch_ib({i})%geometry": 12,
            f"patch_ib({i})%model_id": i,
            f"patch_ib({i})%x_centroid": cen[0] * MM,
            f"patch_ib({i})%y_centroid": cen[1] * MM,
            f"patch_ib({i})%z_centroid": cen[2] * MM,
            f"patch_ib({i})%slip": "F",
            f"stl_models({i})%model_filepath": paths[name],
            f"stl_models({i})%model_threshold": 0.5,
            **{f"stl_models({i})%model_scale({d})": 1.0 for d in (1, 2, 3)},
            # MFC reads a fixed body's STL vertices relative to its centroid; the STLs are in domain coordinates
            **{f"stl_models({i})%model_translate({d + 1})": -cen[d] * MM for d in range(3)},
        }
    )
    if name in ports:
        ic, r, v = ports[name]
        case.update(
            {
                f"patch_ib({i})%v_blow": v,
                f"patch_ib({i})%inj_species": air.species_index("H2") + 1,
                f"patch_ib({i})%inj_radius": r * MM,
                **{f"patch_ib({i})%inj_center({d + 1})": ic[d] * MM for d in range(3)},
            }
        )

if __name__ == "__main__":
    print(json.dumps(case))
