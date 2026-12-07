"""The EIRENE stack of the request language: fields on the EIRENE
triangles (fort.46 and the triangle grid), the words that change them,
etos (their mean per cell onto the matrix stack) and the answers
guiefld, guievect and guieclv. The data of a run (Neutrals) are read on
first use: fort.46 extended from its cells and void triangles to all
triangles, the triangle areas, volumes and centroids; the derived fields
run in the eirene kernels when they are built (solpsviewer.kernels),
with the same results."""

import numpy as np

from .. import kernels
from ..files import eirene as files
from ..mesh import messages
from .arith import fma
from .stack import OPS, WORD, Field, clip4, proportional_levels
from .texts import e15_8, plot_label

AMU = 1.66053906892e-27
QE = 1.602176634e-19
PI = 3.141592653589793238462643383280
KIND = dict(a=0, m=1, i=2)              # atoms, molecules, test ions
BLANK = [" "]


class EField:
    """An EIRENE stack entry: values (ntrii, nz), component names, label."""

    def __init__(self, values, texts, label=""):
        self.values = np.asarray(values, float)
        if self.values.ndim == 1:
            self.values = self.values[:, None]
        self.texts = list(texts)[:self.values.shape[1]]
        while len(self.texts) < self.values.shape[1]:
            self.texts.append(" ")
        self.label = label

    @property
    def nz(self):
        return self.values.shape[1]

    def copy(self):
        return EField(self.values.copy(), list(self.texts), self.label)


# ------------------------------------------------------------- the data
class Neutrals:
    """The EIRENE data of a run as b2plot keeps them after ntread."""

    def __init__(self, r):
        me = r.mesh
        tri = files.triangles(r.folder)
        f46 = files.fort46(r.folder, tri, me.nCv)
        if f46 is None:
            raise ValueError("no EIRENE triangles")
        self.ntrii = len(tri.corners)
        self.ixtri = tri.ixtri
        # the void triangles numbered after the cells
        ncltal = tri.ixtri.copy()
        void = ncltal <= 0
        ncltal[void] = ncltal.max() + np.arange(1, void.sum() + 1)
        if ncltal.max() != f46.ncvtot:
            raise ValueError("Mismatch between fort.35 and fort.46 files!")
        self.ncltal = ncltal
        self.n = (f46.natmi, f46.nmoli, f46.nioni)
        self.names = f46.names
        self.fields = {k: v[:, ncltal - 1] for k, v in f46.fields.items()}
        isymm = me._file.scalar("isymm") or 0
        width = r.b2mn.get_real("b2agmt_1d_width", 1.0)
        self.area, vol, self.cr, self.cz = triangle_geometry(
            tri.r, tri.z, tri.corners, isymm, width)
        self.vol = vol if f46.volumes is None else f46.volumes
        # a structured run: the weights of its per-triangle values in
        # the cell means (files.eirene_structured)
        self.weights = getattr(f46, "weights", None)
        self.coarse = {} if f46.pux is None else dict(
            pux=f46.pux, puy=f46.puy, pvx=f46.pvx, pvy=f46.pvy)
        masses = files.species_masses(r.folder)
        self.mass = None
        if masses is not None and all(len(m) >= n for m, n in
                                      zip(masses, self.n)):
            self.mass = [np.array([float(k) for k in m[:n]]) * AMU
                         for m, n in zip(masses, self.n)]

    def texts(self, kind):
        k = KIND[kind]
        return self.names[k] if self.n[k] > 0 else BLANK

    def moments(self, what, kind, other):
        """neutral_moments of the species of a kind ((n, ntrii), zeros
        (1, ntrii) without species): what 0 velocity, 1 temperature, 2
        pressure, 3 particle flux density."""
        k = KIND[kind]
        if self.n[k] <= 0:
            return np.zeros((1, self.ntrii))
        n = self.n[k]
        pden = self.fields["pden" + kind][:n]
        other = self.fields[other][:n]
        return neutral_moments(what, pden, other, self.mass[k])


def neutrals(r):
    """The Neutrals of run r, None when b2plot reads no EIRENE data."""
    if "_neutrals" not in r.__dict__:
        nt = None
        if r.b2mn.get_int("b2mndr_eirene", 0) != 0:
            try:
                nt = Neutrals(r)
            except (OSError, ValueError, IndexError):
                nt = None
        r.__dict__["_neutrals"] = nt
    return r.__dict__["_neutrals"]


def triangle_geometry(x, y, corners, isymm, width):
    """(area, volume, centroid r, centroid z) of the triangles."""
    k = kernels.load("eirene")
    if k is not None:
        return k.triangle_geometry(x, y, corners, isymm, width)
    c = np.asarray(corners) - 1
    xa, xb, xc = x[c[:, 0]], x[c[:, 1]], x[c[:, 2]]
    ya, yb, yc = y[c[:, 0]], y[c[:, 1]], y[c[:, 2]]
    area = 0.5 * np.abs(fma(xb - xa, yc - ya, -((yb - ya) * (xc - xa))))
    cr = (xa + xb + xc) / 3.0
    cz = (ya + yb + yc) / 3.0
    if isymm == 0:
        vol = area * width
    elif isymm in (1, 2):
        vol = area * 2.0 * PI * (xa + xb + xc) / 3.0
    else:
        vol = area * 2.0 * PI * (ya + yb + yc) / 3.0
    return area, vol, cr, cz


def neutral_moments(what, pden, other, mass):
    k = kernels.load("eirene")
    if k is not None:
        return k.neutral_moments(what, pden, other, mass)
    m = np.asarray(mass, float)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        if what == 0:
            v = other / pden / (m * 1000.0) / 100.0
        elif what == 1:
            v = 2.0 / 3.0 * other / pden
        elif what == 2:
            return 2.0 / 3.0 * other * 1.0e6 * QE
        else:
            return other * 10.0 / m
    return np.where(pden > 0.0, v, 0.0)


def cell_average(nt, ncv, values):
    """The mean of the triangles of each cell (0 without triangles), the
    triangles added in their order."""
    ix = nt.ixtri
    inside = np.flatnonzero(ix > 0)
    order = inside[np.argsort(ix[inside], kind="stable")]
    counts = np.bincount(ix[inside], minlength=ncv + 1)[1:ncv + 1]
    first = np.concatenate(([1], 1 + np.cumsum(counts)))
    k = kernels.load("eirene")
    if k is not None:
        return k.cell_average(first, order + 1, values, ncv=ncv)
    out = np.zeros((ncv, values.shape[1]))
    np.add.at(out, ix[order] - 1, values[order])
    return np.where(counts[:, None] > 0, out / np.maximum(counts, 1)[:, None],
                    out)


# ------------------------------------------------------------- labels
def _available(r):
    return "" if neutrals(r) is not None else "no EIRENE data"


def _with_mass(r):
    nt = neutrals(r)
    if nt is None:
        return "no EIRENE data"
    return "" if nt.mass is not None else "no EIRENE species masses"


def eword(*names, needs=_available):
    """An EIRENE word, answered here when the run has the data."""
    def deco(f):
        f.needs = needs
        for n in names:
            key = n[:WORD]
            if key in OPS:
                raise RuntimeError("EIRENE word %s taken" % key)
            OPS[key] = f
        return f
    return deco


def _push(m, values, texts, desc):
    """values (nz, ntrii) on the EIRENE stack, labelled as b2plot does."""
    r = m.run
    m.ework.append(EField(np.asarray(values, float).T, texts,
                          plot_label(desc, r.time, r.run_label)))


_NAMES = dict(a="Atoms", m="Molecules", i="Test ions")


def _copy_label(name, kind, scale, desc):
    def push(m):
        nt = neutrals(m.run)
        n = nt.n[KIND[kind]]
        _push(m, nt.fields[name] * (scale if n > 0 else 1.0),
              nt.texts(kind), desc)
    eword(name)(push)


for _k in "ami":
    _who = _NAMES[_k]
    _copy_label("pden" + _k, _k, 1.0e6, _who + " particle density (m^{-3})")
    _copy_label("eden" + _k, _k, 1.0e6, _who + " energy density (eV.m^{-3})")
    for _d in "xyz":
        _copy_label("v%sden%s" % (_d, _k), _k, 10.0,
                    "%s Cartesian %s-momentum density (kg.m^{-2}.s^{-1})"
                    % (_who, _d.upper()))


def _mass_label(kind, desc):
    def push(m):
        nt = neutrals(m.run)
        k = KIND[kind]
        v = np.repeat(nt.mass[k][:, None], nt.ntrii, axis=1) \
            if nt.n[k] > 0 else np.zeros((1, nt.ntrii))
        _push(m, v, nt.texts(kind), desc)
    eword("mass" + kind, needs=_with_mass)(push)


_mass_label("a", "Atom mass (kg)")
_mass_label("m", "Molecule mass (kg)")
_mass_label("i", "Molecular ion mass (kg)")


def _moment_label(name, what, kind, other, desc):
    def push(m):
        nt = neutrals(m.run)
        _push(m, nt.moments(what, kind, other), nt.texts(kind), desc)
    eword(name, needs=_with_mass)(push)


for _k in "ami":
    _who = _NAMES[_k]
    for _d in "xyz":
        _moment_label("v%s%s" % (_d, _k), 0, _k, "v%sden%s" % (_d, _k),
                      "%s Cartesian %s-directed velocity (m.s^{-1})"
                      % (_who, _d.upper()))
        _moment_label("f%sden%s" % (_d, _k), 3, _k, "v%sden%s" % (_d, _k),
                      "%s Cartesian %s-particle flux density "
                      "(m^{-2}.s^{-1})" % (_who, _d.upper()))
    _moment_label("temp" + _k, 1, _k, "eden" + _k,
                  _who + " temperature (eV)")
    _moment_label("pres" + _k, 2, _k, "eden" + _k, _who + " pressure (Pa)")


def _grid_label(name, desc, values):
    def push(m):
        nt = neutrals(m.run)
        _push(m, values(nt)[None, :], BLANK, desc)
    eword(name)(push)


_grid_label("triarea", "Triangle area (m^{2})", lambda nt: nt.area)
_grid_label("triavol", "Triangle volume (m^{3})", lambda nt: nt.vol)
_grid_label("tr", "Triangle centroid R coordinate (m)", lambda nt: nt.cr)
_grid_label("tz", "Triangle centroid Z coordinate (m)", lambda nt: nt.cz)
_grid_label("tindex", "Triangle index",
            lambda nt: np.arange(1, nt.ntrii + 1, dtype=float))


def _with_coarse(r):
    nt = neutrals(r)
    if nt is None:
        return "no EIRENE data"
    return "" if nt.coarse else "fort.46 without pux, puy, pvx, pvy"


def _coarse_label(name):
    def push(m):
        nt = neutrals(m.run)
        ix = nt.ixtri
        v = np.where(ix > 0, nt.coarse[name][np.maximum(ix, 1) - 1], 0.0)
        _push(m, v[None, :], BLANK, name.upper())
    eword(name, needs=_with_coarse)(push)


for _n in ("pux", "puy", "pvx", "pvy"):
    _coarse_label(_n)


# ------------------------------------------------------------- words
def _top(m):
    m.need(efields=1)
    return m.ework[-1]


@eword("rtoe")
def _rtoe(m):
    m.need(reals=1)
    r = m.reals.pop()
    m.ework.append(EField(np.full(neutrals(m.run).ntrii, r), BLANK,
                          e15_8(r)))


@eword("itoe")
def _itoe(m):
    m.need(ints=1)
    i = m.ints.pop()
    m.ework.append(EField(np.full(neutrals(m.run).ntrii, float(i)), BLANK,
                          str(i)))


def _ebinary(m, f):
    """em+ em- em* em/ emmin emmax: on the top two fields, a single
    component broadcast; the names of the field with more components
    (the top one when equal)."""
    m.need(efields=2)
    a, b = m.ework[-2], m.ework[-1]
    if a.nz != b.nz and a.nz != 1 and b.nz != 1:
        m.console.append(" Mismatch in nedim(2)'s in operands\n")
        return
    nz = max(a.nz, b.nz)
    va = a.values[:, [min(i, a.nz - 1) for i in range(nz)]]
    vb = b.values[:, [min(i, b.nz - 1) for i in range(nz)]]
    texts = a.texts if a.nz > b.nz else b.texts
    m.ework[-2:] = [EField(f(va, vb), texts, "Special")]


def _ediv(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b != 0.0, a / np.where(b != 0.0, b, 1.0), 0.0)


for _n, _f in (("em+", np.add), ("em-", np.subtract), ("em*", np.multiply),
               ("em/", _ediv), ("emmin", np.minimum),
               ("emmax", np.maximum)):
    eword(_n)(lambda m, f=_f: _ebinary(m, f))


def _ereal(m, f):
    m.need(reals=1, efields=1)
    t = m.ework[-1]
    t.values = f(t.values, m.reals.pop())
    t.label = "Special"


def _epow(v, r):
    if r == 0.0:
        return np.ones_like(v)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return v ** r


for _n, _f in (("rem+", np.add), ("rem-", np.subtract),
               ("rem*", np.multiply), ("rem**", _epow),
               ("remmi", np.minimum), ("remma", np.maximum),
               ("emlt", lambda v, r: np.where(v < r, 1.0, 0.0)),
               ("emle", lambda v, r: np.where(v <= r, 1.0, 0.0)),
               ("emeq", lambda v, r: np.where(v == r, 1.0, 0.0)),
               ("emne", lambda v, r: np.where(v != r, 1.0, 0.0)),
               ("emgt", lambda v, r: np.where(v > r, 1.0, 0.0)),
               ("emge", lambda v, r: np.where(v >= r, 1.0, 0.0))):
    eword(_n)(lambda m, f=_f: _ereal(m, f))


@eword("rem/")
def _rem_div(m):
    m.need(reals=1, efields=1)
    if m.reals[-1] == 0.0:
        m.console.append(" Divide by zero, You lose\n")
        return
    _ereal(m, np.divide)


def _eguarded(name, f, ok, note):
    """elog, eln, esqrt: where the value is not allowed, a line each and
    the value kept."""
    def run(m):
        t = _top(m)
        v = t.values
        good = ok(v)
        depth = len(m.ework)
        for i, s in zip(*np.nonzero(~good)):
            m.console.append(" Negative argument for %12d%12d%12d%s\n"
                             % (i + 1, s, depth, note))
        with np.errstate(invalid="ignore", divide="ignore"):
            t.values = np.where(good, f(np.where(good, v, 1.0)), v)
        t.label = "Special"
    eword(name)(run)


_eguarded("elog", np.log10, lambda v: v > 0.0, " : Nothing done.")
_eguarded("eln", np.log, lambda v: v > 0.0, ". Nothing done.")
_eguarded("esqrt", np.sqrt, lambda v: v >= 0.0, " : Nothing done.")


@eword("eexp")
def _eexp(m):
    t = _top(m)
    with np.errstate(over="ignore"):
        t.values = np.exp(t.values)
    t.label = "Special"


@eword("epos")
def _epos(m):
    t = _top(m)
    t.values = np.where(t.values > 0.0, 1.0, 0.0)
    t.label = "Special"


@eword("eabs")
def _eabs(m):
    t = _top(m)
    t.values = np.abs(t.values)
    t.label = t.label.rstrip() + " (ABS)"


@eword("echs")
def _echs(m):
    t = _top(m)
    t.values = -t.values
    t.label = t.label.rstrip() + " (CHS)"


@eword("edrop", "earox", "earoy")
def _edrop(m):
    """edrop; earox and earoy set the arrow fields of b2plot's own plots
    from the top field and drop it."""
    _top(m)
    m.ework.pop()


@eword("edup")
def _edup(m):
    m.ework.append(_top(m).copy())


@eword("eswap")
def _eswap(m):
    m.need(efields=2)
    m.ework[-2], m.ework[-1] = m.ework[-1], m.ework[-2]


@eword("eover")
def _eover(m):
    m.need(efields=2)
    m.ework.append(m.ework[-2].copy())


@eword("esel")
def _esel(m):
    m.need(ints=1, efields=1)
    t, i1 = m.ework[-1], m.ints[-1]
    if not 1 <= i1 <= len(t.values):
        m.console.append(" Faulty parameter i1 = %12d  for esel!\n" % i1)
        return
    t.values = np.repeat(t.values[i1 - 1:i1], len(t.values), axis=0)
    m.ints.pop()


@eword("ezsel")
def _ezsel(m):
    m.need(ints=1, efields=1)
    t, k = m.ework[-1], m.ints[-1]
    if k < 0 or k >= t.nz:
        m.console.append(" Faulty parameter is = %12d  for ezsel!\n" % k)
        return
    t.values = t.values[:, k:k + 1].copy()
    t.texts = [t.texts[k]]
    m.ints.pop()


@eword("ezrng")
def _ezrng(m):
    m.need(ints=2, efields=1)
    t = m.ework[-1]
    lo, hi = m.ints[-2], m.ints[-1]
    if lo > hi:
        m.console.append(" Parameters for ezrng must be given in ascending"
                         " order!\n")
        return
    for which, k in (("first", lo), ("second", hi)):
        if k < 0 or k >= t.nz:
            m.console.append(" Faulty %s parameter is = %12d  for ezrng!\n"
                             % (which, k))
            return
    t.values = t.values[:, lo:hi + 1].copy()
    t.texts = t.texts[lo:hi + 1]
    del m.ints[-2:]


@eword("esumz")
def _esumz(m):
    """The sum of components lo to hi (0 0: all, hi -1: to the last); its
    label gets the component names (one name when lo = hi, which b2plot
    writes to the wall stack's label instead)."""
    m.need(ints=2, efields=1)
    t = m.ework[-1]
    lo, hi = m.ints[-2], m.ints[-1]
    if lo == 0 and hi == 0:
        lo, hi = 0, t.nz - 1
    if hi == -1:
        hi = t.nz - 1
    if lo < 0 or hi > t.nz - 1 or lo > hi:
        m.console.append(" Parameters supplied to esumz were invalid - "
                         "valid parameters are:\n  0 <= %12d  <= %12d  <= "
                         "%12d\n" % (lo, hi, t.nz - 1))
        return
    s = t.values[:, lo].copy()
    for k in range(lo + 1, hi + 1):
        s = s + t.values[:, k]
    if lo != hi:
        t.label = t.label.rstrip() + " SUM" + t.texts[lo].rstrip() + \
            " to" + t.texts[hi].rstrip()
    else:
        t.label = t.label.rstrip() + t.texts[lo].rstrip()
    t.values = s[:, None]
    t.texts = list(BLANK)
    del m.ints[-2:]


@eword("sumt")
def _sumt(m):
    t = _top(m)
    s = t.values[0].copy()
    for i in range(1, len(t.values)):
        s = s + t.values[i]
    t.values = np.repeat(s[None, :], len(t.values), axis=0)
    t.label = t.label.rstrip() + " SUM "


def _per_triangle(m, divisor, suffix):
    t = _top(m)
    with np.errstate(divide="ignore", invalid="ignore"):
        t.values = t.values / divisor(neutrals(m.run))[:, None]
    t.label = plot_label(t.label.rstrip() + suffix)


eword("psta")(lambda m: _per_triangle(m, lambda nt: nt.area, "/(m^{2})"))
eword("pstv")(lambda m: _per_triangle(m, lambda nt: nt.vol, "/(m^{3})"))


@eword("evac")
def _evac(m):
    """The value on the real stack in the triangles outside the cells."""
    m.need(reals=1, efields=1)
    t = m.ework[-1]
    void = neutrals(m.run).ixtri <= 0
    t.values[void, :] = m.reals.pop()


@eword("etos")
def _etos(m):
    """The mean of the triangles of each cell onto the matrix stack (the
    guard cells take the value of their inner neighbour), the top EIRENE
    field dropped."""
    t = _top(m)
    me = m.run.mesh
    w = cell_average(neutrals(m.run), me.nCv, t.values)
    for iCv in range(me.nCi, me.nCv):
        iFc = me.cvFc[me.cvFcP[iCv, 0] - 1] - 1
        w[iCv] = w[min(me.fcCv[iFc, 0], me.fcCv[iFc, 1]) - 1]
    f = Field(w, t.texts)
    f.label = t.label
    m.work.append(f)
    m.ework.pop()


@eword("stoe")
def _stoe(m):
    """The top matrix field onto the EIRENE stack: each triangle takes
    the value of its cell, the triangles outside the cells 0; the matrix
    field stays."""
    m.need(fields=1)
    t = m.work[-1]
    ix = neutrals(m.run).ixtri
    k = kernels.load("eirene")
    if k is not None:
        v = k.cells_to_triangles(ix, t.values)
    else:
        v = np.zeros((len(ix), t.nz))
        v[ix > 0] = t.values[ix[ix > 0] - 1]
    m.ework.append(EField(v, t.texts, t.label))


# ------------------------------------------------------------- levels
@eword("eclvs")
def _eclvs(m):
    m.need(ints=1)
    n = m.ints[-1]
    m.need(ints=1, reals=n)
    m.elevels = [float(np.float32(r)) for r in m.reals[len(m.reals) - n:]] \
        if n else []
    del m.reals[len(m.reals) - n:]
    m.ints.pop()


@eword("eclvp")
def _eclvp(m):
    m.need(ints=2, efields=1)
    ix = m.ints.pop()
    iy = m.ints.pop()
    t = m.ework[-1]
    lv = None
    if t.nz != 1:
        m.console.append(" eclvp: ns must be 1 - is %d\n" % t.nz)
    else:
        lv = proportional_levels(t.values[:, 0], neutrals(m.run).vol, ix,
                                 iy)
        if lv is None:
            m.console.append(" eclvp: no nonzero data found\n")
    if lv is not None:
        m.elevels = [float(np.float32(v)) for v in lv]
    t.label = "%s  {%4d%4d }" % (t.label.rstrip(), ix, iy)


@eword("guieclv")
def _guieclv(m):
    lv = np.array(m.elevels, float)
    m.out.append(messages.message(78, kind=2, n=len(lv), lev=lv))


# ------------------------------------------------------------- answers
@eword("guiefld")
def _guiefld(m):
    t = _top(m)
    m.ework.pop()
    m.out.append(messages.message(
        74, label=t.label.rstrip(), location=2, n=len(t.values), ncol=t.nz,
        columns=[s.rstrip() for s in t.texts],
        values=clip4(t.values.T.ravel()), nvx=0, vertex=np.zeros(0)))


@eword("guievect")
def _guievect(m):
    m.need(efields=2)
    p, r = m.ework[-2], m.ework[-1]
    del m.ework[-2:]
    nz = min(p.nz, r.nz)
    m.out.append(messages.message(
        75, label=p.label.rstrip(), label2=r.label.rstrip(), location=2,
        n=len(p.values), ncol=nz, columns=[x.rstrip() for x in p.texts[:nz]],
        vr=clip4(p.values[:, :nz].T.ravel()),
        vz=clip4(r.values[:, :nz].T.ravel()), nvx=0, vxr=np.zeros(0),
        vxz=np.zeros(0)))
