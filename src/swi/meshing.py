import numpy as np
from mpi4py import MPI
from dolfinx import mesh

# face name -> (axis, side). Side 0 is the plane at 0; side 1 is the plane at the full length.
FACES = {"left": (0, 0), "right": (0, 1), "bottom": (1, 0),
         "top": (1, 1), "front": (2, 0), "back": (2, 1)}


def make_mesh(mcfg, comm=MPI.COMM_WORLD):
    dim, lengths, cells = mcfg["dimension"], mcfg["lengths"], mcfg["cells"]
    if dim == 1:
        return mesh.create_interval(comm, cells[0], [0.0, lengths[0]])
    if dim == 2:
        pts = np.array([[0.0, 0.0], lengths])
        return mesh.create_rectangle(comm, pts, cells, mesh.CellType.triangle)
    pts = np.array([[0.0, 0.0, 0.0], lengths])
    return mesh.create_box(comm, pts, cells, mesh.CellType.tetrahedron)


def face_marker(face, lengths):
    """Return a function that is True for points on the named face."""
    axis, side = FACES[face]
    pos = 0.0 if side == 0 else lengths[axis]
    return lambda x: np.isclose(x[axis], pos)