"""The words that push a constant: physical constants on the real
stack, sizes and indices of the run on the integer stack (b2plot's
select_constants; the words it reads from EIRENE or the wall input stay
with b2plot)."""

from . import run as _c
from .stack import StackError, op


def _real(name, value):
    @op(name)
    def f(m):
        m.reals.append(value)
        m.console.append(" Copied constant %s to real stack.\n" % name)


def _integer(name, value, classical=False):
    @op(name)
    def f(m):
        r = m.run
        if classical and r.mesh.isClassicalGrid != 1:
            raise StackError("Option only available if the base grid is "
                             "classical! Skipping...")
        m.ints.append(int(value(r)))
        m.console.append(" Copied constant %s to integer stack.\n" % name)


for _n, _v in (("me", _c.ME), ("mp", _c.MP), ("ev", _c.EV), ("qe", _c.QE),
               ("mu0", _c.MU0), ("eps0", _c.EPS0), ("pi", _c.PI),
               ("c", _c.C), ("avogr", _c.AVOGR), ("kbolt", _c.KBOLT)):
    _real(_n, _v)


def _midplane(r, side):
    from .cellsets import _segment_cells
    return _segment_cells(r, side).sum()


def _wall_elements(r):
    from ..mesh.wall import init_wall_elements
    return init_wall_elements(r.mesh).nbnd


_integer("nimp", lambda r: _midplane(r, "inner"))
_integer("nomp", lambda r: _midplane(r, "outer"))
_integer("ifsep", lambda r: r.mesh.iFssep)
_integer("ifsep2", lambda r: r.mesh.iFssep2)
_integer("nx", lambda r: r.mesh.nx, classical=True)
_integer("ny", lambda r: r.mesh.ny, classical=True)
_integer("ns", lambda r: r.ns)
_integer("ncv", lambda r: r.mesh.nCv)
_integer("nci", lambda r: r.mesh.nCi)
_integer("nbnd", _wall_elements)
_integer("ismain", lambda r: r.ismain())
_integer("ismain0", lambda r: r.ismain0())
_integer("ns_ext", lambda r: 0)
