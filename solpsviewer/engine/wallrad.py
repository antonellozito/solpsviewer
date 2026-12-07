"""The radiation load on the B2.5 wall elements (W/m^2): the power the
cells radiate (line radiation and bremsstrahlung of the B2.5 species,
less the radiation losses of the EIRENE atoms, molecules, test ions and
bulk ions) and the additional sources of param.dg, each a ring around
the symmetry axis, over the wall seen from it (engine.rad3d), per area
of the element; the labels wallrad, its parts wradel (by element),
wradsrc (by source), wradreg (by emitting region), wrad3d (of the
radiation density on the matrix stack) and walldep (the net deposited
energy flux)."""

import math

import numpy as np

from ..files.find import find_file
from ..files.paramdg import extra_sources
from . import matrix  # noqa: F401  (before neutralcells: the labels of
#                                   neutralcells are in matrix only when
#                                   matrix imports it first)
from .neoart import list_real
from .neutralcells import cells, fluids_list
from .rad3d import shares
from .recycling import Recycling
from .texts import ELEMENTS
from .wall import model_values, push, wall, wword

AMTOL = 1.0e-2
# fort.44 versions from which the radiation losses of the EIRENE species
# are written
LOSSES = {"eneutrad": 20071209, "emolrad": 20180323, "eionrad": 20180323,
          "erecrad": 20261122}


class Sources:
    """The radiation of the cells of run r (W) and its settings."""

    def __init__(self, r):
        self.r = r
        self.nci = r.mesh.nCi
        self.cells = None
        if r.b2mn.get_int("b2mndr_eirene", 0) != 0 and \
                find_file(r.folder, "fort.44") is not None:
            self.cells = cells(r)
        c = self.cells.count if self.cells else dict(atm=0, mol=0, ion=0,
                                                     pls=0)
        self.count = c
        self.rc = Recycling(r, 1, c["atm"], c["mol"], c["ion"])
        self.fluids = fluids_list(r)

    def loss(self, name, kind):
        """The radiation loss field of the EIRENE species of a kind
        (nCi, n), zeros where fort.44 does not write it."""
        n = self.count[kind]
        if self.cells is None or self.cells.version < LOSSES[name]:
            return np.zeros((self.nci, n))
        return self.cells.field(name, kind, False)[:self.nci]

    def _recombines(self, s):
        """The EIRENE bulk ion (from 0) whose recombination radiation
        counts for species s, -1 for none."""
        r = self.r
        k = self.fluids[s]
        if not 1 <= k <= self.count["pls"]:
            return -1
        rates = r.rates
        if rates.fix_recomb != 0 and \
                int(round(r.zn[s])) <= rates.zmax_recomb:
            return -1
        return k - 1

    def total(self, j=0):
        """The power radiated by the species of all sequences (j = 0) or
        of sequence j."""
        r, rc = self.r, self.rc
        if j == 0:
            s0, s1 = 0, r.ns - 1
        else:
            s0 = rc.eb2spcr[j]
            s1 = s0 + rc.nfluids[j]
        src = np.zeros(self.nci)
        for s in range(s0, s1 + 1):
            src = src + r.rqrad[:self.nci, s] + r.rqbrm[:self.nci, s]
        for name, kind, scale in (("eneutrad", "atm", None),
                                  ("emolrad", "mol", rc.lmolscl),
                                  ("eionrad", "ion", rc.lionscl)):
            v = self.loss(name, kind)
            for i in range(v.shape[1]):
                if j > 0:
                    ia = i + 1 if scale is None else scale[i + 1]
                    if ia == 0 or rc.latmscl[ia] != j:
                        continue
                src = src - v[:, i]
        rec = self.loss("erecrad", "pls")
        for s in range(s0, s1 + 1):
            k = self._recombines(s)
            if k >= 0:
                src = src - rec[:, k]
        return src

    def by_source(self):
        """The six sources: B2.5 line radiation, bremsstrahlung, EIRENE
        atoms, molecules, test ions, recombination."""
        r, n = self.r, self.nci
        out = np.zeros((n, 6))
        for s in range(r.ns):
            out[:, 0] = out[:, 0] + r.rqrad[:n, s]
            out[:, 1] = out[:, 1] + r.rqbrm[:n, s]
        for c, (name, kind) in enumerate((("eneutrad", "atm"),
                                          ("emolrad", "mol"),
                                          ("eionrad", "ion")), 2):
            v = self.loss(name, kind)
            for i in range(v.shape[1]):
                out[:, c] = out[:, c] - v[:, i]
        rec = self.loss("erecrad", "pls")
        for s in range(r.ns):
            k = self._recombines(s)
            if k >= 0:
                out[:, 5] = out[:, 5] - rec[:, k]
        return out


class Load:
    """The shares of the cells and of the additional sources of run r
    reaching the B2.5 wall elements, computed once."""

    def __init__(self, r):
        w = wall(r)
        n = w.nbnd
        self.r1, self.z1, self.r2, self.z2 = (a[:n] for a in (
            w.r1, w.z1, w.r2, w.z2))
        self.es = np.column_stack((self.r1, self.z1, self.r2, self.z2))
        me = r.mesh
        self.xy = np.column_stack((me.cvX[:me.nCi], me.cvY[:me.nCi]))
        self._cells = None
        self.extra = extra_sources(r.folder)
        self.xe = np.zeros((0, 2))
        self.pe = 0.0
        if self.extra is not None:
            power, pts = self.extra
            self.xe = np.array(pts, float)
            self.pe = 1.0e6 * power / len(pts)
        self._fx = None
        self.area = math.pi * (self.r1 + self.r2) * np.sqrt(
            (self.r2 - self.r1) ** 2 + (self.z2 - self.z1) ** 2)

    @property
    def f(self):
        if self._cells is None:
            self._cells = shares(self.xy, self.es, np.arange(len(self.es)),
                                 1)
        return self._cells

    @property
    def fx(self):
        if self._fx is None:
            self._fx = shares(self.xe, self.es, np.arange(len(self.es)), 4)
        return self._fx

    def power(self, ps, pe=None):
        """The power (W) reaching the elements from the cells radiating
        ps (nCi, nc) and the additional sources each radiating pe (nc)."""
        pw = self.f.T @ ps
        if pe is not None:
            fx = self.fx
            for i in range(len(self.xe)):
                j = fx[i] != 0.0
                pw[j] = pw[j] + pe[None, :] * fx[i, j][:, None]
        return pw

    def per_area(self, pw):
        a = self.area[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(a > 0.0, pw / np.where(a > 0.0, a, 1.0), 0.0)


def load(r):
    if "_radload" not in r.__dict__:
        r.__dict__["_radload"] = Load(r)
    return r.__dict__["_radload"]


def sources(r):
    if "_radsources" not in r.__dict__:
        r.__dict__["_radsources"] = Sources(r)
    return r.__dict__["_radsources"]


def wallrad(m):
    """b2pwrdwl: the load of all sources, with its console lines the
    first time."""
    r = m.run
    if "_wallrad" in r.__dict__:
        return r.__dict__["_wallrad"]
    ld, src = load(r), sources(r)
    ps = src.total()[:, None]
    pe = np.array([ld.pe]) if ld.extra is not None else None
    pw = ld.power(ps, pe)[:, 0]
    total = np.concatenate((ps[:, 0], np.full(len(ld.xe), ld.pe)))
    m.console.append(" " + "  Total radiation         : " +
                     list_real(float(np.cumsum(total)[-1])) + "\n")
    if ld.extra is not None:
        m.console.append(" " + "(of which add. core rad.) : " +
                         list_real(ld.extra[0] * 1.0e6) + "\n")
    m.console.append(" " + "  Reaching the wall       : " +
                     list_real(float(np.cumsum(pw)[-1]) if len(pw) else 0.0)
                     + "\n")
    q = ld.per_area(pw[:, None])[:, 0]
    r.__dict__["_wallrad"] = q
    return q


wword("wallrad")(lambda m: push(m, wallrad(m), m.run.texts.blank,
                                "Wall radiation load (W.m^{-2})"))


_PARTS = {"wradel": (1, "Wall radiation load by element (W.m^{-2})"),
          "wradsrc": (2, "Wall radiation load by source (W.m^{-2})"),
          "wradreg": (3, "Wall radiation load by emitting region "
                         "(W.m^{-2})")}


def _element(r, s):
    if int(round(r.zn[s])) <= 1:
        name = " H"
        if int(math.floor(r.am[s] + 0.5)) == 2:
            name = " D"
        if int(math.floor(r.am[s] + 0.5)) == 3:
            name = " T"
        if abs(r.am[s] - 2.5) < AMTOL:
            name = " DT"
        return name
    return " " + ELEMENTS[int(round(r.zn[s])) - 1]


def parts(r, kind):
    """(q (nbnd, nz), names) of the parts of a kind not zero everywhere,
    computed once."""
    key = "_wradparts%d" % kind
    if key in r.__dict__:
        return r.__dict__[key]
    ld, src = load(r), sources(r)
    me = r.mesh
    n = me.nCi
    total = src.total()
    cols, names = [], []
    if kind == 1:
        rest = total.copy()
        for j in range(1, src.rc.nspecies + 1):
            cols.append(src.total(j))
            names.append(_element(r, src.rc.eb2spcr[j]))
        for c in cols:
            rest = rest - c
        cols.append(rest)
        names.append(" Eirene species of no element")
    elif kind == 2:
        v = src.by_source()
        cols = [v[:, k] for k in range(6)]
        names = [" B2.5 line radiation", " B2.5 bremsstrahlung",
                 " Eirene atoms", " Eirene molecules", " Eirene test ions",
                 " Eirene recombination"]
    else:
        nreg = int(me.cvReg[:n].max())
        ir = me.cvReg[:n].astype(int)
        ft = me.cvFt[:n]
        pfr = np.zeros(n, bool)
        ok = ft >= 1
        pfr[ok] = me.ftReg[ft[ok] - 1] == 3
        ir = np.where(pfr, nreg + 1, ir)
        for k in range(1, nreg + 2):
            cols.append(np.where(ir == k, total, 0.0))
        names = [" volume region%2d" % k for k in range(1, nreg + 1)] + \
            [" private flux region"]
    ps = np.column_stack([total] + cols)
    pe = None
    if ld.extra is not None:
        ps = np.column_stack((ps, np.zeros(n)))
        names.append(" core (param.dg)")
        pe = np.zeros(ps.shape[1])
        pe[0] = pe[-1] = ld.pe
    pw = ld.power(ps, pe)
    thr = 1.0e-12 * max(np.abs(ps[:, 0]).max(initial=0.0),
                        abs(ld.pe) if pe is not None else 0.0)
    keep = [k for k in range(1, ps.shape[1])
            if np.any(np.abs(ps[:, k]) > thr) or
            (pe is not None and abs(pe[k]) > thr)]
    q = ld.per_area(pw[:, keep])
    out = (q, [names[k - 1] for k in keep])
    r.__dict__[key] = out
    return out


def _parts(name):
    kind, desc = _PARTS[name]

    def f(m):
        q, names = parts(m.run, kind)
        if names:
            push(m, q, names, desc)
    return f


for _k in _PARTS:
    wword(_k)(_parts(_k))


@wword("wrad3d")
def _wrad3d(m):
    """The load of the radiation density (W/m^3) on the matrix stack,
    each component apart."""
    m.need(fields=1)
    t = m.work.pop()
    r = m.run
    ld = load(r)
    n = r.mesh.nCi
    ps = t.values[:n] * r.mesh.cvVol[:n, None]
    push(m, ld.per_area(ld.power(ps)), t.texts,
         "Wall load of the radiation density (W.m^{-2})")


@wword("walldep")
def _walldep(m):
    """wallrad plus the plasma heat flux and the net neutral energy load
    less the energy released by the ions the wall sends back, both of
    the stratum wstrat chose (all strata without)."""
    from .ewall import ewall
    from .wall import _stratum
    r = m.run
    data = wallrad(m) + model_values(r)["wall_heatflux"]
    nb = len(data)
    ew = ewall(r)
    if ew is not None:
        kk = _stratum(m)
        for key, sign in (("ewldt", 1.0), ("ewldrp", -1.0)):
            v, console = ew.field(key, kk)
            m.console.extend(console)
            col = np.zeros(nb)
            k = min(nb, v.shape[0])
            if v.shape[1] > 0:
                col[:k] = v[:k, 0]
            data = data + col if sign > 0 else data - col
    else:
        m.console.append(" No EIRENE wall data: neutral terms left out\n")
    push(m, data, r.texts.blank, "Net deposited energy flux (W.m^{-2})")
