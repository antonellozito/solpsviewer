"""The line emission tables of B2.5's Summers database as b2plot reads
them (pls<year><element>.data under data.local/Summers or
modules/B2.5/Database/Summers): log10 densities in cm-3, log10
temperatures in eV and per charge state a block of log10 coefficients
[temperature, density]."""

import functools

import numpy as np

from .amjuel import eread
from .atomic import open_data
from ..engine.texts import ELEMENTS

AREAS = "data.local/Summers|modules/B2.5/Database/Summers"
LOCAL = 40                  # the sizes b2plot's arrays allow


def path(folder, year, iz0, quiet):
    """(path or None, console) of the file of element iz0; quiet: no
    message when it is missing."""
    seq = ELEMENTS[iz0 - 1].lower()
    found, console = open_data(folder, "pls%s%s.data" % (year, seq), AREAS)
    return found, [] if quiet else console


def _ints(line, n):
    """READ (nI5)."""
    line = line.ljust(5 * n)
    return [int(line[5 * i:5 * i + 5].strip() or 0) for i in range(n)]


def _reals(lines, k, n):
    """READ (8F10.5): n values; (values, next line)."""
    out = []
    while len(out) < n:
        line = lines[k] if k < len(lines) else ""
        k += 1
        for j in range(8):
            if len(out) == n:
                break
            v = eread(line[10 * j:10 * j + 10], 5)
            if v is None:
                raise ValueError("faulty number in a Summers file: %r"
                                 % line[10 * j:10 * j + 10])
            out.append(v)
    return np.array(out), k


class Summers:
    """A Summers file: iz1min, iz1max, ddens, dtev, blocks[charge state,
    temperature, density]; error: (ifail, console) when b2plot refuses
    the sizes."""

    def __init__(self, fname):
        with open(fname, errors="replace") as f:
            lines = f.read().splitlines()
        self.error = None
        _, idmax, itmax, self.iz1min, self.iz1max = _ints(lines[0], 5)
        if LOCAL < max(idmax, itmax):
            self.error = (2, ["%80s\n" % "LOCALS ARRAYS TOO SMALL",
                              "%80s\n" % "IDMAXD_LOC MUST BE LARGER THAN "
                              "ITMAXD AND IDMAXD",
                              "IDMAXD_LOC = %4d ITMAXD = %4d IDMAXD = %4d\n"
                              % (LOCAL, idmax, itmax)])
            return
        nz = self.iz1max - self.iz1min + 1
        if LOCAL < nz:
            self.error = (2, ["%80s\n" % "LOCALS ARRAYS TOO SMALL",
                              "%80s\n" % "ITDIMD MUST BE LARGER THAN "
                              "IZ1MAX-IZ1MIN+1",
                              "ITDIMD = %4d IZ1MAX = %4d IZ1MIN = %4d\n"
                              % (LOCAL, self.iz1max, self.iz1min)])
            return
        self.ddens, k = _reals(lines, 2, idmax)
        self.dtev, k = _reals(lines, k, itmax)
        blocks = []
        for _ in range(max(nz, 0)):
            k += 1
            block = np.empty((itmax, idmax))
            for it in range(itmax):
                block[it], k = _reals(lines, k, idmax)
            blocks.append(block)
        self.blocks = blocks


@functools.lru_cache(maxsize=16)
def summers(fname, mtime):
    """Summers of the file (cached while the file is unchanged)."""
    return Summers(fname)
