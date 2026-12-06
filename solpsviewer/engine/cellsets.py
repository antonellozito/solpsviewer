"""The data labels given by the input files of the run: the guard cells
of the boundary and recycling conditions, the neutral pressure and
midplane cells, the guard cells of the wall elements, the species
sequence indices; and the external species (none in a plot run)."""

import numpy as np

from ..files.inputs import namelist
from ..mesh.wall import init_wall_elements
from ..tools.cellfiles import midplane_points
from .matrix import formula

_NEUTRALS = "b2.neutrals.parameters"


def _guard_cells(r, ranges):
    """Per condition in order the guard cells of the faces whose label
    lies in its range, numbered from 1; the first condition of a cell
    counts (b2plot writes a console line for the others)."""
    me = r.mesh
    out = np.zeros(me.nCv)
    for k, (lo, hi) in enumerate(ranges, 1):
        fc = np.nonzero((me.fcLbl >= lo) & (me.fcLbl <= hi))[0]
        cells = np.maximum(me.fcCv[fc, 0], me.fcCv[fc, 1]) - 1
        for c in cells:
            if out[c] == 0:
                out[c] = float(k)
    return out


def _uses_neutrals(r):
    return (r.b2mn.get_int("b2stbr_neutrals_namelist", 0) == 1
            or r.b2mn.get_int("b2mndr_eirene", 0) != 0)


def _neutrals(r, names, lower=None):
    if not _uses_neutrals(r):
        return {}
    return namelist(r.folder, _NEUTRALS, "neutrals", names, lower) or {}


@formula("bc", 1, "blank", "Boundary conditions",
         needs=lambda r: "" if r.b2mn.get_int(
             "b2stbc_boundary_namelist", 0) == 1 else
         "boundary conditions without b2.boundary.parameters")
def _bc(r):
    from ..files.inputs import boundary_ranges
    return _guard_cells(r, boundary_ranges(r.folder) or [])


@formula("rc", 1, "blank", "Recycling conditions",
         needs=lambda r: "" if _uses_neutrals(r) else
         "recycling conditions without b2.neutrals.parameters")
def _rc(r):
    nl = _neutrals(r, ("nstrai", "crcstra", "rcstart", "rcend"))
    n = nl.get("nstrai", {}).get(1, 0)
    kind, lo, hi = (nl.get(k, {}) for k in ("crcstra", "rcstart", "rcend"))
    ranges = [(lo.get(i, 0), hi.get(i, 0))
              if str(kind.get(i, "")).strip().upper() == "A" else (1, 0)
              for i in range(1, n + 1)]
    return _guard_cells(r, ranges)


def _species_index(r, name):
    """The default: consecutive species of one element and mass share
    a number, from 1; the neutrals namelist may set them."""
    out = np.zeros(r.ns)
    k, s0 = 0, 0
    zn = np.rint(r.zn)
    while s0 < r.ns:
        k += 1
        s = s0
        while s < r.ns and zn[s] == zn[s0] and abs(r.am[s] - r.am[s0]) < 1e-3:
            s += 1
        out[s0:s] = k
        s0 = s
    for i, v in _neutrals(r, (name,), {name: 0}).get(name, {}).items():
        if 0 <= i < r.ns:
            out[i] = float(v)
    return np.tile(out, (r.mesh.nCv, 1))


formula("b2espcr", -1, "species", "Nuclear sequence index")(
    lambda r: _species_index(r, "b2espcr"))
formula("b2eatcr", -1, "species", "Eirene atomic species index")(
    lambda r: _species_index(r, "b2eatcr"))


@formula("npcl", 1, "blank", "Neutral pressure cells")
def _npcl(r):
    out = np.zeros(r.mesh.nCv)
    nl = namelist(r.folder, "b2.user.parameters", "user",
                  ("npfr_cvs", "pfr_cvs")) or {}
    n = nl.get("npfr_cvs", {}).get(1, 0)
    cells = nl.get("pfr_cvs", {})
    for i in range(1, n + 1):
        out[cells.get(i, 0) - 1] = 1.0
    return out


def _segment_cells(r, side):
    """The cells of the faces crossing the midplane segment of
    b2.user.parameters (the faces no longer than 1.1 times their height,
    crossings decided by the orientations of the end points, collinear
    counted as one side)."""
    me = r.mesh
    out = np.zeros(me.nCv)
    seg = midplane_points(r.folder).get(side)
    if seg is None:
        return out
    (px, py), (qx, qy) = seg
    ax, ay = me.vxX[me.fcVx[:, 0] - 1], me.vxY[me.fcVx[:, 0] - 1]
    bx, by = me.vxX[me.fcVx[:, 1] - 1], me.vxY[me.fcVx[:, 1] - 1]

    def side_of(p, q, s):
        return ((q[1] - p[1]) * (s[0] - q[0]) -
                (q[0] - p[0]) * (s[1] - q[1])) > 0.0

    a, b = (ax, ay), (bx, by)
    p, q = (px, py), (qx, qy)
    cross = (side_of(p, q, a) != side_of(p, q, b)) & \
        (side_of(a, b, p) != side_of(a, b, q))
    short = np.sqrt((ax - bx) ** 2 + (ay - by) ** 2) <= me.fcHt * 1.1
    fc = np.nonzero(cross & short)[0]
    cells = me.fcCv[fc].ravel()
    out[cells[cells > 0] - 1] = 1.0
    return out


formula("iimp", 1, "blank", "Inner midplane cells")(
    lambda r: _segment_cells(r, "inner"))
formula("iomp", 1, "blank", "Outer midplane cells")(
    lambda r: _segment_cells(r, "outer"))


@formula("xymap", 1, "blank", "xymap")
def _xymap(r):
    me = r.mesh
    out = np.zeros(me.nCv)
    w = init_wall_elements(me)
    for i in range(w.nbnd):
        f = w.imapfc[i] - 1
        out[max(me.fcCv[f, 0], me.fcCv[f, 1]) - 1] = i + 1.0
    return out


# the external species: none in a plot run (nothing is pushed)
for _name, _desc in (
        ("zn_ext", "External species nuclear charge (e)"),
        ("za_ext", "External species charge (e)"),
        ("za2_ext", "Squared external species charge (e^{2})"),
        ("na_ext", "External species density (m^{-3})"),
        ("mi_ext", "External species mass (kg)"),
        ("ua_ext", "External species parallel velocity (m.s^{-1})"),
        ("ta_ext", "External species temperature (eV)"),
        ("fax_ext", "External species poloidal flux (#.s^{-1})"),
        ("fay_ext", "External species radial flux (#.s^{-1})")):
    formula(_name, 1, "blank", _desc)(lambda r: None)
