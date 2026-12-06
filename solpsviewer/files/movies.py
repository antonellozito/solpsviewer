"""The movie files of a run as b2plot lists them for the GUI (mvf_open,
mvf_var, gui_send_movieinfo): b2movies.nc (file 1, B2.5 cells and
faces), eirenemovies.nc (file 2, EIRENE triangles) and b2tallies.nc
(file 3, volume regions), each with its frame times and the variables
b2plot can place."""

import os

import numpy as np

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


def placement(ifile, var, unlim, nCv, nFc, ncol_work, eirene):
    """(loc, ncol, dname) of mvf_var: 1 cells, 2 faces, 3 EIRENE
    triangles, 4 volume regions, 0 not usable. Dimensions as Fortran
    sees them (the reverse of netCDF4's order). eirene: (ntrii, columns
    of the EIRENE stack) when b2plot has the EIRENE triangles, else
    None."""
    dims = var.dimensions[::-1]
    nd = len(dims)
    if nd < 2 or nd > 3 or dims[-1] != unlim:
        return 0, 1, ""
    d1 = dims[0]
    n = len(var.get_dims()[::-1][0])
    ncol, dname = 1, ""
    if nd == 3:
        dname = dims[1]
        ncol = len(var.get_dims()[::-1][1])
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
