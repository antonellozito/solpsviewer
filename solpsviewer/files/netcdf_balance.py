"""balance.nc of a structured run (3.0, 3.1) in the layout of 3.2: the
grid of the converted run (cvX, fcCv, cvFcP, ... as 3.2 writes them: the
converted grid of mesh.derive, cvHy, cvHz, fcHz of mesh.metric) in place
of the structured one (crx, cry, bb, hx, hy, hz, vol, gs, the neighbour
indices), and the fields on the cells and faces of the converted grid
(files.structured_state.StructuredMap):
- a cell field (..., ny + 2, nx + 2) on the cells;
- a face field (..., 2, ny + 2, nx + 2: the x-face value poloidal, the
  y-face value radial; 3.1: (..., 2 components, 2 faces, ny + 2, nx + 2))
  on the faces, (..., 2, nFc);
- the static pressures of b2sigp (the x-face values, at the cell) on
  the x-faces;
- the EIRENE fields on the B2.5 grid of EIRENE (..., eirny, eirnx, from
  ix = -1 and iy = -1) on the cells (eirnCv).
Fields 3.2 writes that a structured file has no data for (fna_ecrb,
fna_dia, the parts of fch, respo, ...) are left out (balances.ncfile
takes the optional ones as zero and names them)."""

import os

import numpy as np

from .netcdf_view import Dim, Var, View, same

# the structured grid of the file, replaced by the converted grid
STRUCTURED = {"crx", "cry", "bb", "hx", "hy", "hz", "vol", "gs", "leftix",
              "leftiy", "rightix", "rightiy", "topix", "topiy", "bottomix",
              "bottomiy"}
# the converted grid as 3.2 writes it: name, dimensions
GRID = (("cvX", ("nCv",)), ("cvY", ("nCv",)), ("vxX", ("nVx",)),
        ("vxY", ("nVx",)), ("cvFcP", ("2", "nCv")), ("cvVxP", ("2", "nCv")),
        ("cvFc", ("nCmxFc",)), ("cvVx", ("nCmxVx",)),
        ("fcVx", ("2", "nFc")), ("fcCv", ("2", "nFc")),
        ("cvBb", ("4", "nCv")), ("cvEb", ("3", "nCv")), ("cvHx", ("nCv",)),
        ("cvHy", ("nCv",)), ("cvHz", ("nCv",)), ("cvVol", ("nCv",)),
        ("fcS", ("nFc",)), ("fcHz", ("nFc",)), ("fcQalf", ("2", "nFc")),
        ("fcLbl", ("nFc",)), ("fcBb", ("4", "nFc")), ("vxFpsi", ("nVx",)),
        ("cvReg", ("nCv",)), ("cvFt", ("nCv",)), ("ftCvP", ("2", "nFt")),
        ("ftCv", ("nCv",)))
METRIC = ("cvHy", "cvHz", "fcHz")
INTEGER = {"cvFcP", "cvVxP", "cvFc", "cvVx", "fcVx", "fcCv", "fcLbl",
           "cvReg", "cvFt", "ftCvP", "ftCv"}
PSTAT = {"b2sigp_pstat_bal", "b2sigp_pstati_bal", "b2sigp_pstate_bal"}
CELLS = ("ny_plus2", "nx_plus2")
EIRENE = ("eirny", "eirnx")


def view(ds, path):
    """The Dataset ds of path, or a View of it in the layout of 3.2 when
    it is the balance.nc of a structured run (with the grid of the run in
    the folder of path)."""
    if not set(CELLS) <= set(ds.dimensions) or "nCv" in ds.dimensions:
        return ds
    from ..mesh.metric import metric
    from .geometry import GridError
    from .netcdf_history import _mesh
    from .structured_state import StructuredMap
    try:
        m = _mesh(os.path.dirname(os.path.abspath(path)))
    except (OSError, ValueError, GridError):
        return ds
    nx2, ny2 = (len(ds.dimensions[d]) for d in CELLS[::-1])
    if not m.structured or (m.nx + 2, m.ny + 2) != (nx2, ny2):
        return ds
    smap = StructuredMap(m.imapCv, m.imapFcx, m.imapFcy, m.nCv, m.nFc,
                         len(ds.dimensions["ns"]))
    g = metric(m)
    grid = {n: np.asarray(getattr(g if n in METRIC else m, n)) for n, _ in
            GRID}
    sizes = dict(nCv=m.nCv, nCi=m.nCi, nFc=m.nFc, nVx=m.nVx,
                 nCmxFc=len(grid["cvFc"]), nCmxVx=len(grid["cvVx"]),
                 nFt=len(grid["ftCvP"]), eirnCv=m.nCv)
    dims = [Dim(n, len(d), d.isunlimited()) for n, d in
            ds.dimensions.items() if n not in CELLS + EIRENE]
    dims += [Dim(n, k) for n, k in sizes.items()]
    out = []
    for name, dd in GRID:
        a = grid[name].T.astype(np.int32 if name in INTEGER else
                                np.float64)
        out.append(Var(name, dd, a.shape, {}, lambda a=a: a, a.dtype))
    for name, var in ds.variables.items():
        if name in STRUCTURED:
            continue
        d = var.dimensions
        attrs = {k: var.getncattr(k) for k in var.ncattrs()}
        lead, shape = d[:-2], var.shape[:-2]
        if d[-2:] == EIRENE:
            out.append(Var(name, lead + ("eirnCv",), shape + (m.nCv,), attrs,
                           lambda v=var: _cells(smap, np.asarray(
                               v[:], np.float64)[..., :ny2, :nx2])))
        elif d[-2:] != CELLS:
            out.append(same(var))
        elif name in PSTAT:
            out.append(Var(name, lead + ("nFc",), shape + (m.nFc,),
                           attrs, lambda v=var: _xfaces(smap, v[:])))
        elif lead[-2:] == ("2", "2"):           # 3.1: components, faces
            out.append(Var(name, lead[:-1] + ("nFc",), shape[:-1] +
                           (m.nFc,), attrs, lambda v=var: _faces(
                               smap, v[:], 2)))
        elif lead[-1:] == ("2",):
            out.append(Var(name, lead + ("nFc",), shape[:-1] + (2, m.nFc),
                           attrs, lambda v=var: _faces(smap, v[:], 1)))
        else:
            out.append(Var(name, lead + ("nCv",), shape + (m.nCv,), attrs,
                           lambda v=var: _cells(smap, v[:])))
    return View(ds, dims, out)


def _cells(smap, a):
    a = np.asarray(a, np.float64)
    return smap.cell(a).reshape(a.shape[:-2] + (smap.nCv,))


def _faces(smap, a, components):
    a = np.asarray(a, np.float64)
    lead = a.shape[:-2 - components]
    return smap.face(a, components).reshape(lead + (2, smap.nFc))


def _xfaces(smap, a):
    a = np.asarray(a, np.float64)
    flat = a.reshape(-1, smap.n2)
    out = np.zeros((flat.shape[0], smap.nFc))
    dst, src = smap.xfaces
    out[:, dst] = flat[:, src]
    return out.reshape(a.shape[:-2] + (smap.nFc,))
