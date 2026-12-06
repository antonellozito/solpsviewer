"""The words that change the field on top of the matrix stack the way
the calculator asks for: sums and integrals along the flux tubes, values
per area, volume or electron density, gradients, the positive mask, the
balance of each element; and itom (an integer as a field)."""

import numpy as np

from ..mesh.metric import intcell, intvertex
from .stack import Field, StackError, op
from .texts import plot_label

_CLASSICAL = "Option only available if the base grid is classical! Skipping..."


def _top(m):
    m.need(fields=1)
    return m.work[-1]


def _tubes(me):
    for t in range(me.nFt):
        a, n = me.ftCvP[t]
        yield me.ftCv[a - 1:a - 1 + n] - 1


@op("sumft")
def _sumft(m):
    """The sum along each flux tube, given to all its cells."""
    t = _top(m)
    for cells in _tubes(m.run.mesh):
        part = np.cumsum(t.values[cells], axis=0)
        t.values[cells] = part[-1]
    t.label = t.label.rstrip() + " SUMFT "


@op("intx")
def _intx(m):
    """The running sum along each flux tube."""
    t = _top(m)
    for cells in _tubes(m.run.mesh):
        t.values[cells] = np.cumsum(t.values[cells], axis=0)
    t.label = t.label.rstrip() + " INTX "


def _per(m, divisor, suffix, classical=False):
    if classical and m.run.mesh.isClassicalGrid != 1:
        raise StackError(_CLASSICAL)
    t = _top(m)
    with np.errstate(divide="ignore", invalid="ignore"):
        t.values = t.values / divisor(m.run)[:, None]
    t.label = plot_label(t.label.rstrip() + suffix)


def _sx(r):
    """Twice the poloidal width of the cell (the sum of the heights of
    its faces inside its flux tube; once for guard cells), times hz."""
    me = r.mesh
    a, b = me.cvFt[me.fcCv[:, 0] - 1], me.cvFt[me.fcCv[:, 1] - 1]
    inside = (a == b) & (a != 0)
    sx = np.zeros(me.nCv)
    for c in range(me.nCv):
        s = 0.0
        st, n = me.cvFcP[c]
        for f in me.cvFc[st - 1:st - 1 + n] - 1:
            if inside[f]:
                s += me.fcHt[f]
        sx[c] = 0.5 * s if c < me.nCi else s
    return sx * r.geo.cvHz


op("psx")(lambda m: _per(m, _sx, "/(m^{2})", classical=True))
op("psxperp")(lambda m: _per(m, lambda r: r.geo.cvHy * r.geo.cvHz,
                             "/(m^{2})", classical=True))
op("psy")(lambda m: _per(m, lambda r: r.mesh.cvHx * r.geo.cvHz,
                         "/(m^{2})", classical=True))
op("pvol")(lambda m: _per(m, lambda r: r.mesh.cvVol, "/(m^{3})"))
op("pne")(lambda m: _per(m, lambda r: r.ne, "/(m^{-3}) (FRACTIONAL)"))


def _gradient(m, direction):
    """gradc_p (0) or gradc_r: the face gradient (cell difference by
    fcQalf over the cell widths, vertex difference by fcQbet over the
    face length, both over fcQgam) brought to the cells."""
    t = _top(m)
    me = m.run.mesh
    a, b = me.fcCv[:, 0] - 1, me.fcCv[:, 1] - 1
    va, vb = me.fcVx[:, 0] - 1, me.fcVx[:, 1] - 1
    g = me.fcQgam[:, 0]
    weights = me.intcellP if direction == 0 else me.intcellR
    out = np.empty_like(t.values)
    for k in range(t.nz):
        c = t.values[:, k]
        v = intvertex(me, c)
        face = (c[b] - c[a]) * me.fcQalf[:, direction] / \
            (g * (me.fcHc[:, 0] + me.fcHc[:, 1])) + \
            (v[vb] - v[va]) * me.fcQbet[:, 1 - direction] / (g * me.fcHt)
        out[:, k] = intcell(me, weights, face)
    t.values = out
    t.label = t.label.rstrip() + ("/(m) (d/dx)" if direction == 0 else
                                  "/(m) (d/dy)")


op("ddx")(lambda m: _gradient(m, 0))
op("ddy")(lambda m: _gradient(m, 1))


@op("pos")
def _pos(m):
    t = _top(m)
    t.values = np.where(t.values > 0.0, 1.0, 0.0)
    t.label = "Special"


@op("itom")
def _itom(m):
    m.need(ints=1)
    i = m.ints.pop()
    m.work.append(Field(np.full(m.run.mesh.nCv, float(i)), [" "], str(i)))


@op("bala")
def _bala(m):
    """Each component times the inverse of the sum over the cells and
    the species of its element (consecutive species of one charge and
    mass); one component stands for all species."""
    t = _top(m)
    r = m.run
    ns = r.ns
    if t.nz not in (1, ns):
        m.console.append(" Balancing only works for dimensions 1 or ns\n"
                         " Setting dimension to 1\n")
        t.values, t.texts = t.values[:, :1], t.texts[:1]
    full = np.repeat(t.values, ns, axis=1) if t.nz == 1 else t.values
    zn, am = np.rint(r.zn), np.rint(r.am)
    group = np.zeros(ns, int)
    for s in range(1, ns):
        group[s] = group[s - 1] + (zn[s] != zn[s - 1] or am[s] != am[s - 1])
    total = np.zeros(group[-1] + 1)
    for s in range(ns):
        total[group[s]] = np.cumsum(np.concatenate(([total[group[s]]],
                                                    full[:, s])))[-1]
    with np.errstate(divide="ignore"):
        inv = 1.0 / total
    t.values = t.values * inv[group[:t.nz]][None, :]
