"""Movie frames on the stacks (mvframe, mvfrstd, mvfrstep, mvframev): the
mean or standard deviation of a movie variable over frames k1 to k2,
placed as b2plot places it: cells (b2movies.nc), face fluxes to cells
(weighted by the mean density of the same frames where b2plot has one),
volume regions to their cells (b2tallies.nc), EIRENE cells and void
triangles to all triangles (eirenemovies.nc). Means over consecutive
frames come from running sums kept per variable, as b2plot keeps them
(4 variables, the least recently used replaced; frames added and
removed when the range moves, a full sum after 200 updates), so that an
answer equals b2plot's after the same requests. The sums run in the
movies kernels when they are built (solpsviewer.kernels)."""

import numpy as np

from .. import kernels
from ..files import eirene as eirene_files
from ..files import eirene_structured
from ..files import movie_grid
from ..files import movies as movie_files
from ..mesh.metric import intcell
from .arith import fma
from .eirene import EField, neutrals
from .stack import Field, op
from .state import _intflux

NSLOT, MAXUPD = 4, 200
FILES = "mvframe: file must be 1 (b2movies.nc), 2 (eirenemovies.nc) or 3 " \
    "(b2tallies.nc)"


class Slot:
    def __init__(self):
        self.name, self.ifile = " ", 0
        self.lo, self.hi, self.nupd, self.used = 1, 0, 0, 0
        self.s = self.s2 = None


class Movies:
    """The open movie files of a run and b2plot's running sums."""

    def __init__(self, r):
        smap = r.plasma.mapper if r.mesh.structured else None
        self.files = movie_files.MovieFiles(r.folder, smap)
        self.grid = None if smap is None else (smap.nx + 2, smap.ny + 2)
        self.slots = [Slot() for _ in range(NSLOT)]
        self.clock = 0
        ns = r.ns
        self.ncol_work = max(ns + 3, (ns + 1) * (ns + 1) - 1) + 1
        nt = neutrals(r)
        f44 = eirene_files.fort44(r.folder) if nt is not None else None
        self.eirene = None
        if nt is not None:
            self.eirene = (nt.ntrii, max(1, *eirene_files.dimensions(
                r.folder, f44)))
        self.names = dict(ns=r.texts.species)
        if f44 is not None and r.b2mn.get_int("b2mndr_eirene", 0) != 0:
            raw = [line.rstrip() for line in f44.lines[2:2 + f44.natm +
                                                        f44.nmol + f44.nion]]
            a, b = f44.natm, f44.natm + f44.nmol
            self.names.update(natm=raw[:a], nmol=raw[a:b], nion=raw[b:])
        else:
            self.names.update(natm=[" ZERO"], nmol=[" ZERO"],
                              nion=[" ZERO"])

    def variable(self, r, ifile, name):
        """(var, loc, n, ncol, dname, nd) of mvf_var, loc 0 when unusable."""
        var = self.files.variable(ifile, name)
        if var is None:
            return None, 0, 0, 1, "", 0
        unlim = self.files.unlim[ifile]
        loc, ncol, dname = movie_files.placement(
            ifile, var, unlim, r.mesh.nCv, r.mesh.nFc, self.ncol_work,
            self.eirene, self.grid)
        if loc == 0:
            return var, 0, 0, 1, "", 0
        if movie_grid.is_grid(var):         # structured grid
            return var, loc, (r.mesh.nCv, r.mesh.nFc)[loc - 1], ncol, \
                dname, 0
        nd, n, _, _ = movie_files.shape(var, unlim)
        return var, loc, n, ncol, dname, nd

    def _read(self, m, var, name, k, n, ncol, nd):
        try:
            return self.files.frame(var, k, n, ncol, nd)
        except (IndexError, RuntimeError, ValueError):
            m.console.append(" mvf_mean: cannot read %s frame %12d\n"
                             % (name.strip(), k))
            return None

    def mean(self, m, ifile, var, name, k1, k2, step, n, ncol, nd, std):
        """mvf_mean: (n, ncol) mean or standard deviation, None when a
        frame cannot be read."""
        name = name.strip()
        if step > 1:
            total = np.zeros((n, ncol))
            count = 0
            for k in range(k1, k2 + 1, step):
                f = self._read(m, var, name, k, n, ncol, nd)
                if f is None:
                    return None
                total = add_frame(total, f)
                count += 1
            return total / count
        slot = None
        for c in self.slots:
            if c.ifile == ifile and c.name == name:
                slot = c
        if slot is not None and slot.s.shape != (n, ncol):
            slot = None
        if slot is None:
            used = [c.used for c in self.slots]
            slot = self.slots[used.index(min(used))]
            slot.s, slot.s2 = np.zeros((n, ncol)), np.zeros((n, ncol))
            slot.name, slot.ifile = name, ifile
            slot.lo, slot.hi, slot.nupd = 1, 0, 0
        self.clock += 1
        slot.used = self.clock
        lo, hi = slot.lo, slot.hi
        nmean = k2 - k1 + 1
        nover = max(0, min(k2, hi) - max(k1, lo) + 1)
        nadd = nmean - nover
        nrem = max(0, hi - lo + 1) - nover
        if hi < lo or nadd + nrem >= nmean or slot.nupd >= MAXUPD:
            slot.s, slot.s2 = np.zeros((n, ncol)), np.zeros((n, ncol))
            slot.nupd = 0
            lo, hi = 1, 0
        else:
            slot.nupd += nadd + nrem
        for k in range(min(k1, lo), max(k2, hi) + 1):
            if k1 <= k <= k2 and (k < lo or k > hi):
                sign = 1.0
            elif lo <= k <= hi and (k < k1 or k > k2):
                sign = -1.0
            else:
                continue
            f = self._read(m, var, name, k, n, ncol, nd)
            if f is None:
                slot.lo, slot.hi = 1, 0
                return None
            slot.s, slot.s2 = accumulate(slot.s, slot.s2, f, sign)
        slot.lo, slot.hi = k1, k2
        return finish(slot.s, slot.s2, nmean, std)


def movies(r):
    if "_movies" not in r.__dict__:
        r.__dict__["_movies"] = Movies(r)
    return r.__dict__["_movies"]


# ------------------------------------------------------------- sums
def accumulate(s, s2, frame, sign):
    """s + sign frame, s2 + sign frame^2."""
    k = kernels.load("movies")
    if k is not None:
        return k.accumulate(s, s2, frame, sign)
    return s + sign * frame, s2 + sign * (frame * frame)


def add_frame(s, frame):
    k = kernels.load("movies")
    if k is not None:
        return k.add_frame(s, frame)
    return s + frame


def finish(s, s2, n, std):
    """s / n, or sqrt(max(0, s2 / n - mean^2)) (the square subtracted in
    one rounding, as b2pl.exe computes it) for the standard deviation."""
    k = kernels.load("movies")
    if k is not None:
        return k.finish(s, s2, n, 1 if std else 0)
    mean = s / n
    if not std:
        return mean
    v = fma(-mean, mean, s2 / n)
    return np.sqrt(np.maximum(0.0, v))


# ------------------------------------------------------------- placing
def _weight(m, mv, ifile, name, k1, k2, step, ncol):
    """mvf_weight: the cell density that weights a face flux (na for fna,
    ne te + sum(na) ti for fhe and fhi, ne for fch), None without it."""
    def cellmean(vname):
        var, loc, n, nc, _, nd = mv.variable(m.run, ifile, vname)
        if var is None or loc != 1 or nc > mv.ncol_work:
            return None
        return mv.mean(m, ifile, var, vname, k1, k2, step, n, nc, nd, False)

    kind = name[:3]
    if kind == "fna":
        na = cellmean("na")
        return na if na is not None and na.shape[1] == ncol else None
    if kind in ("fhe", "fhi"):
        na = cellmean("na")
        ne = cellmean("ne") if na is not None else None
        te = cellmean("te") if ne is not None else None
        ti = cellmean("ti") if te is not None else None
        if ti is None:
            return None
        total = na[:, 0].copy()
        for s in range(1, na.shape[1]):
            total = total + na[:, s]
        d = fma(ne[:, 0], te[:, 0], total * ti[:, 0])
        return np.repeat(d[:, None], ncol, axis=1)
    if kind == "fch":
        ne = cellmean("ne")
        return None if ne is None else np.repeat(ne[:, :1], ncol, axis=1)
    return None


def _faces_to_cells(m, mv, ifile, name, mean, k1, k2, step, std):
    r = m.run
    me, g = r.mesh, r.geo
    ncol = mean.shape[1]
    idir = 1 if name.strip().endswith("y") else 0
    dens = None if std else _weight(m, mv, ifile, name.strip(), k1, k2,
                                    step, ncol)
    cell = np.zeros((me.nCv, ncol))
    area = me.fcS * me.fcQalf[:, idir]
    if std:
        area = np.abs(area)
    for s in range(ncol):
        if dens is not None:
            ff = np.zeros((me.nFc, 2))
            ff[:, idir] = mean[:me.nFc, s]
            cell[:, s] = _intflux(r, ff, dens[:, s])[idir]
            continue
        face = np.zeros(me.nFc)
        ok = area != 0.0
        face[ok] = mean[:me.nFc, s][ok] / area[ok]
        if idir == 1:
            cell[:, s] = intcell(me, me.intcellR, face) * me.cvHx * g.cvHz
        else:
            cell[:, s] = intcell(me, me.intcellP, face) * g.cvHy * g.cvHz
    return cell


def _label(var, name, k1, k2, step, std):
    long = movie_files._text(var, "long_name").strip() or name.strip()
    units = movie_files._text(var, "units").strip()
    if k1 == k2:
        return "%s, frame %d (%s)" % (long, k1, units)
    what = ", std of frames" if std else ", frames"
    if step > 1:
        return "%s%s %d to %d every %d (%s)" % (long, what, k1, k2, step,
                                               units)
    return "%s%s %d to %d (%s)" % (long, what, k1, k2, units)


def push(m, ifile, names, k1, k2, step, std):
    """mvf_push: the variables names (one, or the two components of a
    vector) on the stacks."""
    r = m.run
    if not 1 <= ifile <= 3:
        m.console.append(" %s\n" % FILES)
        return
    mv = movies(r)
    if ifile not in mv.files.ds:
        m.console.append(" mvframe: movie file %12d  not found\n" % ifile)
        return
    nt = mv.files.nt[ifile]
    if k1 < 1 or k2 < k1 or k2 > nt:
        m.console.append(" mvframe: frames must be 1 <= %12d <= %12d <= "
                         "%12d\n" % (k1, k2, nt))
        return
    if step < 1:
        m.console.append(" mvfrstep: the step must be at least 1, not "
                         "%12d\n" % step)
        return
    found = []
    for name in names:
        v = mv.variable(r, ifile, name)
        if v[1] == 0:
            m.console.append(" mvframe: no usable variable %s\n"
                             % name.strip())
            return
        found.append(v)
    if len(found) == 2 and (found[1][1] != found[0][1] or
                            found[1][3] != found[0][3]):
        m.console.append(" mvframev: %s and %s differ in location or "
                         "columns\n" % (names[0].strip(), names[1].strip()))
        return
    _, loc, n, ncol, dname, _ = found[0]
    means = []
    for name, (var, _, _, _, _, nd) in zip(names, found):
        mean = mv.mean(m, ifile, var, name, k1, k2, step, n, ncol, nd, std)
        if mean is None:
            return
        means.append(mean)
    known = mv.names.get(dname, [])
    clab = [known[s] if s < len(known) else " " for s in range(ncol)]
    for name, (var, *_), mean in zip(names, found, means):
        label = _label(var, name, k1, k2, step, std)
        if loc == 1:
            m.work.append(Field(mean, clab, label))
        elif loc == 2:
            cell = _faces_to_cells(m, mv, ifile, name, mean, k1, k2, step,
                                   std)
            m.work.append(Field(cell, clab, label))
        elif loc == 4:
            ir = r.mesh.cvReg + 1
            ok = (ir >= 2) & (ir <= n)
            cell = np.zeros((r.mesh.nCv, ncol))
            cell[ok] = mean[ir[ok] - 1]
            m.work.append(Field(cell, clab, label))
        else:
            m.ework.append(EField(_triangles(r, mean, n, ncol), clab,
                                  label))


def _triangles(r, mean, n, ncol):
    """An eirenemovies.nc field (n, ncol) on all the EIRENE triangles:
    the values of the cells and void triangles (ncltal); that of a
    structured run, one value per triangle, first made cell means as
    fort.46 (files.eirene_structured.cell_means)."""
    nt = neutrals(r)
    if r.mesh.structured and n == nt.ntrii:
        mean = eirene_structured.cell_means(mean.T, nt.ixtri,
                                            nt.weights).T
        n = len(mean)
    ic = nt.ncltal
    ok = (ic >= 1) & (ic <= n)
    ext = np.zeros((len(ic), ncol))
    ext[ok] = mean[ic[ok] - 1]
    return ext


# ------------------------------------------------------------- words
@op("mvframe")
def _mvframe(m):
    m.need(ints=3, strings=1)
    k2, k1, ifile = m.ints.pop(), m.ints.pop(), m.ints.pop()
    push(m, ifile, [m.strings.pop()], k1, k2, 1, False)


@op("mvfrstd")
def _mvfrstd(m):
    m.need(ints=3, strings=1)
    k2, k1, ifile = m.ints.pop(), m.ints.pop(), m.ints.pop()
    push(m, ifile, [m.strings.pop()], k1, k2, 1, True)


@op("mvfrstep")
def _mvfrstep(m):
    m.need(ints=4, strings=1)
    step, k2, k1 = m.ints.pop(), m.ints.pop(), m.ints.pop()
    ifile = m.ints.pop()
    push(m, ifile, [m.strings.pop()], k1, k2, step, False)


@op("mvframev")
def _mvframev(m):
    m.need(ints=3, strings=2)
    k2, k1, ifile = m.ints.pop(), m.ints.pop(), m.ints.pop()
    y, x = m.strings.pop(), m.strings.pop()
    push(m, ifile, [x, y], k1, k2, 1, False)
