"""EIRENE files as b2plot reads them at its start: fort.44 (ngread, found
by find_file) and, when fort.46 is there, the triangles of fort.33 and
fort.34 in the folder itself (ntread opens them by unit number)."""

import os

import numpy as np

from ..balances.fort44 import Fort44
from .find import find_file

DEFAULTS = (6, 3, 3)            # DEF_NATM, DEF_NMOL, DEF_NION of B2.5


def fort44(folder):
    """Fort44 of the run, or None without fort.44."""
    rel = find_file(folder, "fort.44")
    return None if rel is None else Fort44(os.path.join(folder, rel))


def dimensions(folder, f44):
    """(natm, nmol, nion) of the EIRENE species: those of fort.44 (EIRENE
    writes the ones of its input, which b2plot takes from fort.1), the
    B2.5 defaults without it."""
    if f44 is None:
        return DEFAULTS
    return f44.natm, f44.nmol, f44.nion


class Triangles:
    """Nodes (r, z in m) and corners (from 1) of the EIRENE triangles."""

    def __init__(self, r, z, corners):
        self.r, self.z, self.corners = r, z, corners


def _first_int(path):
    try:
        with open(path) as f:
            return int(f.readline().split()[0])
    except (OSError, ValueError, IndexError):
        return 0


def triangles(folder):
    """The triangles b2plot reads (ntread), None when it reads none (no
    fort.46, or no triangles in fort.34)."""
    if find_file(folder, "fort.46") is None:
        return None
    p33, p34, p35 = (os.path.join(folder, "fort.%d" % k)
                     for k in (33, 34, 35))
    ntrii = _first_int(p34)
    if _first_int(p35) != ntrii:
        raise ValueError("Mismatch between fort.34 and fort.35 files!")
    nrknot = _first_int(p33)
    if ntrii <= 0:
        return None
    with open(p33) as f:
        f.readline()
        first = f.readline()
        words = first.split() + f.read().split()
    if len(first.split()) == 3:             # "i x y" lines
        a = np.array([w.replace("D", "E") for w in words[:3 * nrknot]],
                     float).reshape(nrknot, 3)
        x, y = a[:, 1], a[:, 2]
    else:                                   # all x, then all y
        a = np.array([w.replace("D", "E") for w in words[:2 * nrknot]],
                     float)
        x, y = a[:nrknot], a[nrknot:]
    with open(p34) as f:
        f.readline()
        c = np.array(f.read().split()[:4 * ntrii], np.int64).reshape(
            ntrii, 4)
    return Triangles(x / 100.0, y / 100.0, c[:, 1:4])
