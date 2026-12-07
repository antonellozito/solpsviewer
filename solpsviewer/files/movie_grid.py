"""b2movies.nc of a structured run (3.0, 3.1): every field on the
structured grid with its guard cells, (time, [species,] ny + 2, nx + 2).
Its fields are placed on the cells and faces of the converted grid as
B2.5 converts the file (b2us): a cell field on the cells (the four corner
guard cells dropped), an x-directed flux on the x-faces and a y-directed
one on the y-faces (zero on the other faces), with the maps of the
converted grid (files.structured_state.StructuredMap). Values as the
file holds them."""

import numpy as np

# the fluxes of b2movies.nc: 0 on the x-faces, 1 on the y-faces
FACES = {"fnax": 0, "fhex": 0, "fhix": 0, "fchx": 0,
         "fnay": 1, "fhey": 1, "fhiy": 1, "fchy": 1}
GRID = ("ny", "nx")


def is_grid(var):
    """True for a field on the structured grid."""
    return tuple(var.dimensions[-2:]) == GRID


def sizes(nx2, ny2):
    """(cells, faces) of the converted grid of a structured grid of
    nx2 x ny2 cells (guard cells included)."""
    return nx2 * ny2 - 4, (nx2 - 1) * (ny2 - 2) + (nx2 - 2) * (ny2 - 1)


def placement(var, unlim, nCv, nFc, ncol_work, grid=None):
    """(loc, n, ncol, dname) of a field: loc 1 cells (n nCv), 2 faces
    (n nFc), 0 not usable; ncol the columns, dname the dimension of the
    columns. grid: (nx + 2, ny + 2) of the run when known; the file must
    be on it, and its sizes give nCv and nFc."""
    dims = var.dimensions
    if not is_grid(var) or dims[0] != unlim or len(dims) not in (3, 4):
        return 0, 0, 1, ""
    ncol, dname = (var.shape[1], dims[1]) if len(dims) == 4 else (1, "")
    ny2, nx2 = var.shape[-2:]
    fits = sizes(nx2, ny2) == (nCv, nFc) and \
        (grid is None or tuple(grid) == (nx2, ny2))
    if not fits or ncol > ncol_work:
        return 0, 0, ncol, dname
    if var.name in FACES:
        return 2, nFc, ncol, dname
    return 1, nCv, ncol, dname


def frame(var, k, ncol, smap):
    """Frame k (from 1) of a field on the converted grid, (n, ncol);
    smap: the StructuredMap of the run."""
    a = np.asarray(var[k - 1], np.float64).reshape(ncol, smap.n2)
    face = FACES.get(var.name)
    if face is None:
        return smap.cell(a).reshape(ncol, smap.nCv).T
    dst, src = (smap.xfaces, smap.yfaces)[face]
    out = np.zeros((ncol, smap.nFc))
    out[:, dst] = a[:, src]
    return out.T
