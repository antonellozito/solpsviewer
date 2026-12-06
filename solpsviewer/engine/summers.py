"""The spec word of b2plot: the diagnostic line emission of each species
(photons/(m3 sr s)) from B2.5's Summers tables of the year 03, a cubic
spline in log10 T, then in log10 n, of the log10 coefficient of the
charge state."""

import os

import numpy as np

from .. import kernels
from ..files import adf15 as names
from ..files import summers as files
from . import splines
from .adf15 import partition_number
from .atomic import _exp10, _log10, _nint, element_codes
from .run import EV, PI
from .stack import op
from .texts import plot_label

YEAR = "03"


def dhdata(r, iz0, iz1):
    """(table, block, console) of charge state iz1 (1 for the neutral)
    of element iz0, or (None, ifail, console) when there is none."""
    path, console = files.path(r.folder, YEAR, iz0, quiet=iz1 != 1)
    if path is None:
        return None, 1, console
    table = files.summers(path, os.path.getmtime(path))
    if table.error:
        return None, table.error[0], console + table.error[1]
    index = iz1 - table.iz1min + 1
    if index <= 0:
        return None, 1, console + [" DHDATA: indxz1 = %12d  <= 0\n" % index]
    if index > len(table.blocks):
        return None, 1, console + [" DHDATA: indxz1 = %12d  > izmaxd = %12d"
                                   "\n" % (index, len(table.blocks))]
    return table, index - 1, console


def lines(table, block, dtev, ddens, ne, na):
    """ne na 1e-6 10**coefficient / (4 pi) of the cells."""
    k = kernels.load("atomic")
    tab = table.blocks[block]
    if k is not None:
        return k.summers_lines(np.asfortranarray(tab), table.dtev,
                               table.ddens, dtev, ddens, ne, na, PI)
    v = splines.table2d(table.dtev, table.ddens, tab, dtev, ddens, opt=4)
    p = np.asarray(_exp10(v), float)
    return ((((ne * na) * 1.0e-6) * p) / 4.0) / PI


@op("spec")
def _spec(m):
    r = m.run
    te, ne = np.asarray(r.te, float), np.asarray(r.ne, float)
    na = np.asarray(r.na, float)
    dtev = np.asarray(_log10(te / EV), float)
    ddens = np.asarray(_log10(ne), float) - 6.0
    codes = element_codes(r)
    out = np.zeros((r.mesh.nCv, r.ns))
    ifail = 0
    for s in range(r.ns):
        iz0, iz1 = _nint(r.zn[s]), partition_number(r, s) + 1
        if iz1 == iz0 + 1:
            continue
        if ifail == 1 and s > 0 and names.streql(codes[s - 1], codes[s]):
            continue
        if iz0 <= 0:
            ifail = 0
            continue
        table, got, console = dhdata(r, iz0, iz1)
        m.console += console
        if table is None:
            ifail = got
            m.console.append(
                " >>> error in dhdata: ifail =%3d\n  ifail = 1: no datafile "
                "for dhdata available\n        = 2: dimension itdimd too "
                "small\n  for species, nuclear charge, partition =%3d%3d%3d"
                "\n\n" % (ifail, s, iz0, iz1 - 1))
            continue
        ifail = 0
        out[:, s] = lines(table, got, dtev, ddens, ne, na[:, s])
    m.push(out, r.texts.species)
    m.work[-1].label = plot_label("Diagnostic line emission from ADAS "
                                  "(photons.m^{-3}.sr^{-1}.s^{-1})",
                                  r.time, r.run_label)

