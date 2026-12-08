# 3D scramjet combustor

A hydrogen-fuelled dual-mode scramjet combustor, laid out after the University of Virginia Supersonic Combustion Facility:
- a closed duct carrying Mach 2 vitiated air;
- a 10-degree ramp fuel injector;
- a cavity flame holder with a pilot port;
- a top wall diverging at 2.9 degrees.

Every wall is an STL immersed boundary that `case.py` writes when it runs. Chemistry is finite-rate with mixture-averaged transport. The movies of the default run, and what they show, are in `media/` (see `media/README.md`).

## Run

```shell
./mfc.sh run examples/3D_scramjet_combustor/case.py -N 16 -n 8 --gpu mp --mpi --case-optimization -c frontier
```

- **Defaults:** 0.3 mm cells (15.4M), run to 600 microseconds (about three flow-throughs). On 16 Frontier nodes this took 58 min.
- **Smoke test:** `--dx 0.75 --tend 20e-6` (1M cells, under a minute on one node).
- **Mechanism:** `--mech mech/burke9.yaml` uses the Burke et al. (2012) mechanism instead of `h2o2.yaml`.
  - It's pruned to the 9 species present by `mech/make_burke9.py`.
  - Its ignition delays are 2 to 5 times shorter at 1000 to 1100 K (`mech/ign.py`).

## Render

`render/` turns saved silo output into Blender renders:

| Script | Role |
|---|---|
| `prep.py` | Reads one save and writes the volumes, the schlieren image and the wall meshes |
| `blend.py` | Renders one view of one save |
| `frames_task.sh` | Spreads saves over Slurm tasks |

They need Python with numpy, pyvista and h5py (set `PYTHON`) and Blender 4.2 LTS (set `BLENDER`). For example:

```shell
srun -N 30 -n 30 -c 56 examples/3D_scramjet_combustor/render/frames_task.sh <case dir> 128 side,cavity,top,fly
```

## Limitations

- **Not a matched experiment.** The ramp and the cavity were tested separately in the facility.
- **Simplified injection.** The fuel ports are subsonic inflows, not sonic jets.
- **Walls.** They are adiabatic, and the boundary layers are not resolved.
- **Ignition.** The flame is lit by a hot kernel at t = 0.
