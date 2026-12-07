"""The movie files of a run as b2plot lists them for the GUI (mvf_open,
mvf_var, gui_send_movieinfo): b2movies.nc (file 1, B2.5 cells and
faces; that of a structured run on its structured grid: movie_grid),
eirenemovies.nc (file 2, EIRENE triangles) and b2tallies.nc
(file 3, volume regions), each with its frame times and the variables
b2plot can place."""

import os

import numpy as np

from . import movie_grid
from .find import find_file

NAMES = {1: "b2movies.nc", 2: "eirenemovies.nc", 3: "b2tallies.nc"}


def _netcdf4():
    import netCDF4
    return netCDF4


def _text(var, att):
    try:
        v = var.getncattr(att)
    except AttributeError:
        return ""
    return v if isinstance(v, str) else ""


def shape(var, unlim):
    """(nd, n, ncol, dname) of a variable as Fortran sees it (dimensions
    reversed), None unless it has 2 or 3 dimensions with the frames
    last."""
    dims = var.dimensions[::-1]
    nd = len(dims)
    if nd < 2 or nd > 3 or dims[-1] != unlim:
        return None
    sizes = var.shape[::-1]
    if nd == 3:
        return nd, sizes[0], sizes[1], dims[1]
    return nd, sizes[0], 1, ""


def placement(ifile, var, unlim, nCv, nFc, ncol_work, eirene, grid=None):
    """(loc, ncol, dname) of mvf_var: 1 cells, 2 faces, 3 EIRENE
    triangles, 4 volume regions, 0 not usable. eirene: (ntrii, columns
    of the EIRENE stack) when b2plot has the EIRENE triangles, else
    None; grid: (nx + 2, ny + 2) of a structured run when known."""
    if ifile == 1 and movie_grid.is_grid(var):
        loc, _, ncol, dname = movie_grid.placement(var, unlim, nCv, nFc,
                                                   ncol_work, grid)
        return loc, ncol, dname
    sh = shape(var, unlim)
    if sh is None:
        return 0, 1, ""
    _, n, ncol, dname = sh
    d1 = var.dimensions[-1]
    loc = 0
    if ifile == 1 and ncol <= ncol_work:
        if d1 == "ncv" and n == nCv:
            loc = 1
        if d1 == "nfc" and n == nFc:
            loc = 2
    if ifile == 3 and d1 == "vreg" and ncol <= ncol_work:
        loc = 4
    if ifile == 2 and d1 == "ntri" and eirene is not None:
        if eirene[0] > 0 and ncol <= eirene[1]:
            loc = 3
    return loc, ncol, dname


class MovieFiles:
    """The movie files of a run kept open (mvf_open): per file 1-3 the
    dataset, its frame dimension and number of frames; smap: the
    StructuredMap of a structured run (movie_grid), else None."""

    def __init__(self, folder, smap=None):
        self.smap = smap
        self.ds, self.unlim, self.nt, self.console = {}, {}, {}, []
        for ifile in (1, 2, 3):
            rel = find_file(folder, NAMES[ifile])
            if rel is None:
                continue
            try:
                ds = _netcdf4().Dataset(os.path.join(folder, rel))
            except OSError:
                self.console.append(" mvf_open: cannot open %s\n"
                                    % NAMES[ifile])
                continue
            ds.set_auto_maskandscale(False)
            unlim = next((d for d, v in ds.dimensions.items()
                          if v.isunlimited()), None)
            self.ds[ifile], self.unlim[ifile] = ds, unlim
            self.nt[ifile] = len(ds.dimensions[unlim]) if unlim else 0

    def variable(self, ifile, name):
        return self.ds[ifile].variables.get(name.strip())

    def frame(self, var, k, n, ncol, nd):
        """Frame k (from 1) as (n, ncol) values (nf_get_vara_double)."""
        if movie_grid.is_grid(var):
            return movie_grid.frame(var, k, ncol, self.smap)
        if nd == 3:
            return np.asarray(var[k - 1, :ncol, :n], np.float64).T
        return np.asarray(var[k - 1, :n], np.float64)[:, None]


def movie_messages(folder, nCv, nFc, ncol_work, eirene, message):
    """(MOVIEINFO and MOVIEVAR messages, console) of guimvinf; message
    builds a decoded message (mesh.messages.message)."""
    out, console = [], []
    nc4 = None
    for ifile in (1, 2, 3):
        rel = find_file(folder, NAMES[ifile])
        if rel is None:
            continue
        if nc4 is None:
            nc4 = _netcdf4()
        try:
            ds = nc4.Dataset(os.path.join(folder, rel))
        except OSError:
            console.append(" mvf_open: cannot open %s\n" % NAMES[ifile])
            continue
        ds.set_auto_maskandscale(False)     # raw values, as nf_get_vara
        try:
            unlim = next((d for d, v in ds.dimensions.items()
                          if v.isunlimited()), None)
            nt = len(ds.dimensions[unlim]) if unlim else 0
            times = np.zeros(nt)
            if "times" in ds.variables and nt > 0:
                times = np.asarray(ds.variables["times"][:nt], np.float64)
            used = []
            for name, var in ds.variables.items():
                loc, ncol, dname = placement(ifile, var, unlim, nCv, nFc,
                                             ncol_work, eirene)
                if loc:
                    used.append((name, var, loc, ncol, dname))
            out.append(message(79, file=ifile, path=rel, nt=nt,
                               times=times, nvar=len(used)))
            for name, var, loc, ncol, dname in used:
                out.append(message(80, file=ifile, var=name,
                                   long=_text(var, "long_name"),
                                   units=_text(var, "units"),
                                   location=loc, ncol=ncol, dim=dname))
        finally:
            ds.close()
    return out, console
