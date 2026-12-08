# Scramjet combustor movies

Four ray-traced movies of one MFC run of `../case.py` at its defaults: a hydrogen-fuelled scramjet combustor from 0 to 595 µs.

| File | View |
|---|---|
| `scramjet_side_4k.mp4` | The whole combustor from the side, with the near side wall cut away like an optical-access window |
| `scramjet_cavity_4k.mp4` | Close up, looking upstream into the cavity flame holder |
| `scramjet_top_4k.mp4` | From above, with the top wall and the schlieren screen removed, showing how far the burning spreads across the span |
| `scramjet_fly_4k.mp4` | A camera that travels downstream as time advances, from the ramp injector to the exit |

Each movie has 120 frames, one every 5 µs of simulated time (0 to 595 µs). They play at 12 frames per second, so each lasts 10 s, and they are 3840 × 2160.

## What is shown

The duct carries Mach 2 vitiated air from left to right: 900 K, 80 kPa, 1196 m/s, with O2, N2 and H2O mole fractions 0.21, 0.69 and 0.10.

- **Ramp injector.** A 10° compression ramp sits on the floor. Its base blows H2 downstream at 800 m/s from a port of 1.5 mm radius.
- **Cavity flame holder.** Downstream of the ramp is a cavity 9 mm deep with L/D = 4 and a 22.5° aft ramp. A pilot H2 port of 3 mm radius is in its floor.
- **Ignition.** A hot kernel at 2000 K, placed in the cavity at t = 0, lights the flame.
- **Combustor wall.** From the cavity onward the top wall diverges at 2.9°.

The cavity lights first. Flame then climbs the cavity's shear layer and burns along the floor to the exit. The shocks from the ramp and the bow shocks of the fuel jets cross the duct throughout.

## Colour key

- **Flame front: orange to white.** Brightness follows √(Y_H2 · Y_OH), which is large where fuel and the OH radical meet, i.e. where H2 is burning. It is normalised by its 99.5th percentile in each frame. The colour is the blackbody colour of the local temperature.
- **Burnt gas: dim red glow.** Emission proportional to the OH left behind the front.
- **Unburnt H2: faint cyan haze.** A scattering volume plus weak emission, proportional to Y_H2.
- **Far wall: pale blue lines.** A numerical schlieren, |∇ρ| on the mid-span plane, shown as a screen on the far side wall. Bright lines are shocks and shear layers.
- **Walls: brushed metal.** The immersed-boundary bodies: isolator floor, ramp, cavity-floor block, combustor floor with the aft ramp, and the diverging top wall.

## How the movies were made

**The simulation**
- Grid: 0.3 mm, 770 × 160 × 125 = 15.4M cells.
- Numerics: WENO5, HLLC, RK3, adaptive dt at CFL 0.2.
- Chemistry and transport: H2/O2 chemistry (Cantera's `h2o2.yaml`) with mixture-averaged diffusion and viscosity.
- Cost: 29,879 steps in 58 min on 16 Frontier nodes (128 MI250X GCDs), with a case-optimized OpenMP-offload build.
- Output: 3D fields saved every 5 µs.

**The rendering**
- Each save is converted by `../render/prep.py`: the temperature, Y_OH and Y_H2 volumes, the schlieren image, and the wall solids clipped from the STLs.
- `../render/blend.py` renders the frame in Blender 4.2 (Cycles, CPU, 128 samples per pixel).
- `../render/frames_task.sh` spreads frames over Slurm tasks. The movies used `frames_task.sh <case> 128 side,cavity,top,fly 200 4k`, one task per node, then ffmpeg (`-framerate 12 -c:v libx264 -crf 20 -pix_fmt yuv420p`).

## What this run is not

- **Not a matched experiment.** The geometry combines the University of Virginia facility's hydrogen ramp and its cavity flame holder, which were tested separately.
- **Simplified injection.** The fuel ports are subsonic inflows at the local pressure, not the facility's underexpanded sonic jets.
- **Walls.** At 0.3 mm the boundary layers are not resolved. There is no wall model, and the walls are adiabatic.
- **Ignition.** The flame was lit by an imposed hot kernel. Three flow-throughs do not show that the cavity holds it without one.
- **No mesh study.** This is one grid.
