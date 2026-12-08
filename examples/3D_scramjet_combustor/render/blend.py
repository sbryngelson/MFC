"""Blender (Cycles) render of one scramjet frame.
blender -b -P blend.py -- BLEND_DIR STEP OUT.png [SAMPLES] [RES_PCT]
BLEND_DIR holds the walls (*.ply), f_STEP.npz (T, Y_OH, Y_H2) and s_STEP.png (mid-span schlieren) from prep.py.

Scene: the simulation is in metres; every object gets the same transform, a 90-degree turn about X (so the
wall-normal y is up and the near side wall, z = W, faces the camera) and a scale of 100 (centimetres).
The near side wall is left open, as a combustor's optical-access window; the far wall carries the schlieren image.
The flame is a volume emitting blackbody light at the simulated temperature with strength from OH; the hydrogen is
a faint blue scattering volume."""

import math
import os
import sys

import bmesh
import bpy
import numpy as np
import pyopenvdb as vdb

argv = sys.argv[sys.argv.index("--") + 1 :]
bdir, step, out = argv[0], int(argv[1]), argv[2]
samples = int(argv[3]) if len(argv) > 3 else 96
res_pct = int(argv[4]) if len(argv) > 4 else 100
view = argv[5] if len(argv) > 5 else "side"  # side | top | cavity | fly
frac = float(argv[6]) if len(argv) > 6 else 0.5  # fly: 0 at the inlet, 1 at the exit
# camera (location, target, lens) in scene centimetres: x downstream, -y toward the open near wall, z up
VIEWS = {
    "side": ((3.0, -19.0, 5.5), (11.8, -1.9, 0.6), 36.0),
    "top": ((11.5, -10.0, 17.0), (11.5, -1.9, -0.2), 30.0),
    "cavity": ((19.0, -11.5, 3.4), (11.4, -1.9, -0.2), 40.0),
    "fly": ((-1.0 + 20.0 * frac, -9.5, 3.4), (5.0 + 19.0 * frac, -1.9, 0.3), 28.0),
}
HIDE = {"top": {"ceiling", "schlieren"}}.get(view, set())
S = 100.0
ROT = (math.radians(90.0), 0.0, 0.0)

bpy.ops.wm.read_factory_settings(use_empty=True)
scn = bpy.context.scene


def place(ob):
    ob.rotation_euler = ROT
    ob.scale = (S, S, S)
    return ob


def node_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    return m, nt


# walls
metal, nt = node_mat("inconel")
bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
bs.inputs["Base Color"].default_value = (0.42, 0.40, 0.38, 1)
bs.inputs["Metallic"].default_value = 1.0
bs.inputs["Roughness"].default_value = 0.32
tex = nt.nodes.new("ShaderNodeTexNoise")  # brushed streaks along x
tex.inputs["Scale"].default_value = 60.0
tex.inputs["Detail"].default_value = 8.0
mapn = nt.nodes.new("ShaderNodeMapping")
mapn.inputs["Scale"].default_value = (0.05, 1.0, 1.0)
tc = nt.nodes.new("ShaderNodeTexCoord")
nt.links.new(tc.outputs["Object"], mapn.inputs["Vector"])
nt.links.new(mapn.outputs["Vector"], tex.inputs["Vector"])
rr = nt.nodes.new("ShaderNodeMapRange")
rr.inputs["To Min"].default_value = 0.24 if view != "top" else 0.55
rr.inputs["To Max"].default_value = 0.42 if view != "top" else 0.7
nt.links.new(tex.outputs["Fac"], rr.inputs["Value"])
nt.links.new(rr.outputs["Result"], bs.inputs["Roughness"])
mo = nt.nodes.new("ShaderNodeOutputMaterial")
nt.links.new(bs.outputs["BSDF"], mo.inputs["Surface"])

for n in ("floor_isolator", "floor_combustor", "cavity_floor", "ceiling", "ramp"):
    if n in HIDE:
        continue
    f = os.path.join(bdir, f"{n}.ply")
    if not os.path.exists(f):
        continue
    bpy.ops.wm.ply_import(filepath=f)
    ob = place(bpy.context.selected_objects[0])
    ob.name = n
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-9)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)  # PLY prisms arrive with some faces wound inward
    bm.to_mesh(ob.data)
    bm.free()
    for poly in ob.data.polygons:
        poly.use_smooth = False  # flat-faced machined walls
    ob.data.materials.append(metal)

# fields
F = np.load(os.path.join(bdir, f"f_{step:06d}.npz"))
x, y, z = F["x"], F["y"], F["z"]
dx = float(x[1] - x[0])
T = F["T"]
# The flame front is where fuel and OH coexist; burnt products keep OH downstream, so OH alone paints a haze
front = np.sqrt(np.clip(F["Y_H2"], 0, None) * np.clip(F["Y_OH"], 0, None))
fref = max(float(np.percentile(front[front > 1e-6], 99.5)) if (front > 1e-6).any() else 1.0, 1e-6)
front = np.clip(front / fref, 0.0, 1.0) ** 1.3
glow = np.clip(F["Y_OH"] / 0.02, 0.0, 1.0)  # hot products, dim
h2 = np.clip(F["Y_H2"] / 0.08, 0.0, 1.0) ** 0.7
xf = [[dx, 0, 0, 0], [0, dx, 0, 0], [0, 0, dx, 0], [float(x[0]), float(y[0]), float(z[0]), 1.0]]
grids = []
for name, a in (("temperature", T), ("front", front), ("glow", glow), ("h2", h2)):
    g = vdb.FloatGrid()
    g.copyFromArray(np.ascontiguousarray(a, dtype=np.float32))
    g.transform = vdb.createLinearTransform(xf)
    g.name = name
    grids.append(g)
vpath = os.path.join(bdir, f"v_{step:06d}.vdb")
vdb.write(vpath, grids=grids)
bpy.ops.object.volume_import(filepath=vpath)
vol = place(bpy.context.selected_objects[0])

vm, nt = node_mat("flame_and_fuel")
pv_ = nt.nodes.new("ShaderNodeVolumePrincipled")
a_t = nt.nodes.new("ShaderNodeAttribute")
a_t.attribute_name = "temperature"
a_f = nt.nodes.new("ShaderNodeAttribute")
a_f.attribute_name = "front"
a_g = nt.nodes.new("ShaderNodeAttribute")
a_g.attribute_name = "glow"
a_h = nt.nodes.new("ShaderNodeAttribute")
a_h.attribute_name = "h2"
bb = nt.nodes.new("ShaderNodeBlackbody")
nt.links.new(a_t.outputs["Fac"], bb.inputs["Temperature"])
nt.links.new(bb.outputs["Color"], pv_.inputs["Emission Color"])
ms = nt.nodes.new("ShaderNodeMath")
ms.operation = "MULTIPLY"
ms.inputs[1].default_value = 60.0
nt.links.new(a_f.outputs["Fac"], ms.inputs[0])
mg = nt.nodes.new("ShaderNodeMath")
mg.operation = "MULTIPLY"
mg.inputs[1].default_value = 1.5
nt.links.new(a_g.outputs["Fac"], mg.inputs[0])
ma = nt.nodes.new("ShaderNodeMath")
ma.operation = "ADD"
nt.links.new(ms.outputs["Value"], ma.inputs[0])
nt.links.new(mg.outputs["Value"], ma.inputs[1])
nt.links.new(ma.outputs["Value"], pv_.inputs["Emission Strength"])
md = nt.nodes.new("ShaderNodeMath")
md.operation = "MULTIPLY"
md.inputs[1].default_value = 1.2
nt.links.new(a_h.outputs["Fac"], md.inputs[0])
nt.links.new(md.outputs["Value"], pv_.inputs["Density"])
pv_.inputs["Color"].default_value = (0.35, 0.65, 1.0, 1)
pv_.inputs["Anisotropy"].default_value = 0.3
# the fuel also glows faintly cyan, so the jets read against the dark walls
fe = nt.nodes.new("ShaderNodeEmission")
fe.inputs["Color"].default_value = (0.25, 0.75, 1.0, 1)
mh = nt.nodes.new("ShaderNodeMath")
mh.operation = "MULTIPLY"
mh.inputs[1].default_value = 2.5
nt.links.new(a_h.outputs["Fac"], mh.inputs[0])
nt.links.new(mh.outputs["Value"], fe.inputs["Strength"])
va = nt.nodes.new("ShaderNodeAddShader")
nt.links.new(pv_.outputs["Volume"], va.inputs[0])
nt.links.new(fe.outputs["Emission"], va.inputs[1])
mo = nt.nodes.new("ShaderNodeOutputMaterial")
nt.links.new(va.outputs["Shader"], mo.inputs["Volume"])
vol.data.materials.append(vm)

# far wall: the schlieren screen
x0, x1, ya, yb = float(x[0]) - dx / 2, float(x[-1]) + dx / 2, float(y[0]) - dx / 2, float(y[-1]) + dx / 2
bpy.ops.mesh.primitive_plane_add(size=1.0)
pl = bpy.context.active_object
me = pl.data
for v, (px, py) in zip(me.vertices, ((x0, ya), (x1, ya), (x0, yb), (x1, yb))):
    v.co = (px, py, -0.0002)  # just behind z = 0
uvl = me.uv_layers.active.data
for loop in me.loops:
    co = me.vertices[loop.vertex_index].co
    uvl[loop.index].uv = ((co.x - x0) / (x1 - x0), (co.y - ya) / (yb - ya))
place(pl)
if "schlieren" in HIDE:
    pl.hide_render = True
sm, nt = node_mat("schlieren_screen")
it = nt.nodes.new("ShaderNodeTexImage")
it.image = bpy.data.images.load(os.path.join(bdir, f"s_{step:06d}.png"))
it.image.colorspace_settings.name = "Non-Color"
# MFC schlieren is 1 where the gradient is small; prep.py stores 1 - it, so shocks are bright
em = nt.nodes.new("ShaderNodeEmission")
em.inputs["Color"].default_value = (0.5, 0.68, 1.0, 1)
mul = nt.nodes.new("ShaderNodeMath")
mul.operation = "MULTIPLY"
mul.inputs[1].default_value = 0.6
nt.links.new(it.outputs["Color"], mul.inputs[0])
nt.links.new(mul.outputs["Value"], em.inputs["Strength"])
dif = nt.nodes.new("ShaderNodeBsdfDiffuse")
dif.inputs["Color"].default_value = (0.004, 0.004, 0.005, 1)
add = nt.nodes.new("ShaderNodeAddShader")
nt.links.new(em.outputs["Emission"], add.inputs[0])
nt.links.new(dif.outputs["BSDF"], add.inputs[1])
mo = nt.nodes.new("ShaderNodeOutputMaterial")
nt.links.new(add.outputs["Shader"], mo.inputs["Surface"])
pl.data.materials.append(sm)

# light, world, camera
w = bpy.data.worlds.new("w")
scn.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.004, 0.005, 0.008, 1)
for loc, en, size, col in (((6.0, -16.0, 14.0), 2200.0, 18.0, (1.0, 0.95, 0.9)), ((32.0, -6.0, 4.0), 500.0, 8.0, (0.75, 0.85, 1.0))):
    ld = bpy.data.lights.new("l", "AREA")
    ld.energy = en
    ld.size = size
    ld.color = col
    lo = bpy.data.objects.new("l", ld)
    lo.location = loc
    scn.collection.objects.link(lo)
    c = lo.constraints.new("TRACK_TO")
    c.target = pl
    c.track_axis = "TRACK_NEGATIVE_Z"
    c.up_axis = "UP_Y"

sb = bpy.data.lights.new("softbox", "AREA")
sb.energy = 900.0 if view != "top" else 2500.0
sb.shape = "RECTANGLE"
sb.size = 26.0
sb.size_y = 8.0
sbo = bpy.data.objects.new("softbox", sb)
sbo.location = (11.5, -1.9, 16.0)
scn.collection.objects.link(sbo)  # points down
loc, aim, lens = VIEWS[view]
cd = bpy.data.cameras.new("cam")
cd.lens = lens
cd.dof.use_dof = True
cd.dof.aperture_fstop = 16.0
cam = bpy.data.objects.new("cam", cd)
scn.collection.objects.link(cam)
scn.camera = cam
cam.location = loc
tgt = bpy.data.objects.new("tgt", None)
tgt.location = aim
scn.collection.objects.link(tgt)
c = cam.constraints.new("TRACK_TO")
c.target = tgt
c.track_axis = "TRACK_NEGATIVE_Z"
c.up_axis = "UP_Y"
cd.dof.focus_object = tgt

# render
scn.render.engine = "CYCLES"
scn.cycles.device = "CPU"
if os.environ.get("BLENDER_GPU"):  # BLENDER_GPU=HIP renders on every AMD GPU Blender finds
    cp = bpy.context.preferences.addons["cycles"].preferences
    cp.compute_device_type = os.environ["BLENDER_GPU"]
    cp.get_devices()
    for dev in cp.devices:
        dev.use = dev.type == os.environ["BLENDER_GPU"]
        print("device:", dev.type, dev.name, "use" if dev.use else "")
    if any(dev.use for dev in cp.devices):
        scn.cycles.device = "GPU"
print("render device:", scn.cycles.device)
scn.cycles.samples = samples
scn.cycles.use_denoising = True
scn.cycles.volume_step_rate = 1.0
scn.cycles.volume_bounces = 1
scn.cycles.max_bounces = 6
scn.render.resolution_x, scn.render.resolution_y = 1920, 1080
scn.render.resolution_percentage = res_pct
scn.view_settings.view_transform = "AgX"
scn.view_settings.look = "AgX - Punchy"
scn.render.threads_mode = "AUTO"
scn.render.filepath = out
bpy.ops.render.render(write_still=True)
os.remove(vpath)
