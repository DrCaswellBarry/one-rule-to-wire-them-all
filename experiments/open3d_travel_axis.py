"""open3d_travel_axis.py: the three-dimensional volume of open3d_travel.py with the directional bias along a symmetry axis of the
initial body-centred cubic lattice.

Serves Methods, Volumes (the volume with the bias along a lattice axis). It runs open3d_travel.py unchanged, except that the bias
points along a symmetry axis of the lattice instead of the generic direction that open3d.py uses. The axes are 100 (four-fold),
111 (three-fold) and 110 (two-fold), in the lattice's own frame (rotated by Euler angles of 17, 29 and 41 degrees).
Inputs: none beyond those of open3d_travel.py. Outputs: those of open3d_travel.py (records in OPEN3D_CACHE and OUT_DIR).
Command: the first argument is the axis and the rest are the arguments of open3d_travel.py, for example
    python experiments/open3d_travel_axis.py 111 --init bcc --beta 1.2 --g0 1.05 --tilt 0.05 ...
The arguments of the two stored runs are in the `args` of their records in data/records/open3d_travel/.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import sys, math, numpy as np
import open3d_travel as OT
AX = {"100": (1, 0, 0), "111": (1, 1, 1), "110": (1, 1, 0)}
axis, argv = sys.argv[1], sys.argv[2:]
_orig = OT.load_open3d
def patched(args):
    o3 = _orig(args)
    al, be, ga = (math.radians(x) for x in (17.0, 29.0, 41.0))                 # the rotation of bcc_start (x, y, z order)
    Rz = lambda t: np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    Ry = lambda t: np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])
    v = (Rz(al) @ Ry(be) @ Rz(ga)) @ (np.array(AX[axis], float) / np.linalg.norm(AX[axis]))
    mag = float(np.linalg.norm(o3.tilt_vec)); tv = (mag * v[2], mag * v[1], mag * v[0])     # (z, y, x), as open3d.py
    print(f"bias along lattice axis [{axis}]: (z,y,x) {np.round(tv, 4).tolist()} (generic was {np.round(o3.tilt_vec, 4).tolist()})", flush=True)
    o3.tilt_vec = tv; o3.Kh = o3.kernel_hat(o3.K, tv)
    return o3
OT.load_open3d = patched
OT.main(argv)
