"""Atomic data words of b2plot on the cells: adas (ADAS adf11 rate
coefficients of every species at the plasma's ne and Te), cora and coni
(coronal equilibrium radiation and ion densities from the B2.5 rate
tables at ne = 1e16 m-3). The element of
each species as B2.5 names it (H, D, T, DT for Z = 1, else the chemical
symbol) and the ionisation chains of the species as B2.5 links them."""

import math
import os

import numpy as np

from .. import kernels
from ..files import atomic as files
from .arith import fma
from .run import QE
from .stack import StackError, op
from .texts import ELEMENTS, NUCLEAR_MASS, plot_label

AMTOL = 1.0e-2
# adf11 type: (xxdata_11 class, first stage present, last stage present)
ADF11 = (("acd", 1, False, True), ("scd", 2, True, False),
         ("ccd", 3, False, True), ("prb", 4, False, True),
         ("prc", 5, False, True), ("plt", 8, True, False),
         ("zcd", 10, True, True), ("ycd", 11, True, True),
         ("ecd", 12, True, True))


def element_codes(r):
    """is_codes of B2.5: the element of each species."""
    out = []
    for z, a in zip(r.zn, r.am):
        iz = _nint(z)
        if iz <= 1:
            code = {1: "H", 2: "D", 3: "T"}.get(_nint(a), "")
            if abs(a - 2.5) < AMTOL:
                code = "DT"
        else:
            code = ELEMENTS[iz - 1]
        out.append(code)
    return out


def lnext(r, i, j):
    """Species j is a higher ionisation stage of the element of i."""
    return bool(r.zamax[i] < r.zamin[j] and _nint(r.zn[i]) ==
                _nint(r.zn[j]) and abs(r.am[i] - r.am[j]) < AMTOL and
                i != j)


def _nint(x):
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


# ----------------------------------------------------------------- int2d
def _ipos(vals, x):
    """ipos of B2.5 (1-based) for every value of x: 0 below the table,
    n+1 above it, else the binary search's lower index."""
    n = len(vals)
    out = np.zeros(x.shape, int)
    out[x > vals[-1]] = n + 1
    todo = ~((x < vals[0]) | (x > vals[-1]))
    lo = np.ones(x.shape, int)
    hi = np.full(x.shape, n)
    while todo.any():
        mid = (lo + hi) // 2
        v = vals[mid - 1]
        lt, gt = x < v, x > v
        hit = todo & ~lt & ~gt
        out[hit] = mid[hit]
        todo &= ~hit
        hi = np.where(todo & lt, mid, hi)
        lo = np.where(todo & gt, mid, lo)
        done = todo & (hi - lo <= 1)
        out[done] = lo[done]
        todo &= ~done
    return out


def _bilinear(vals, it, i_n, ft, fd):
    """The four-corner sum of int2d in its order of operations."""
    gt, gd = 1.0 - ft, 1.0 - fd
    s = fma(gt * gd, vals[it - 1, i_n - 1], ft * gd * vals[it, i_n - 1])
    s = fma(ft * fd, vals[it, i_n], s)
    return fma(gt * fd, vals[it - 1, i_n], s)


def int2d(vals, mode, temp, dens, rtemp, rdens):
    """Bilinear interpolation in the table vals (temperature, density) at
    (rtemp, rdens), linear extrapolation outside; mode 1 caps the growth
    outside at 1.5 per table step beyond the edge, mode 2 takes the edge
    value."""
    it = np.clip(_ipos(temp, rtemp), 1, len(temp) - 1)
    i_n = np.clip(_ipos(dens, rdens), 1, len(dens) - 1)
    ft = (rtemp - temp[it - 1]) / (temp[it] - temp[it - 1])
    fd = (rdens - dens[i_n - 1]) / (dens[i_n] - dens[i_n - 1])
    rval = _bilinear(vals, it, i_n, ft, fd)
    if mode <= 0:
        return rval
    out = (ft < 0.0) | (ft > 1.0) | (fd < 0.0) | (fd > 1.0)
    fratio = np.zeros(rval.shape)
    fratio = np.where(ft < 0.0, fratio - ft, fratio)
    fratio = np.where(ft > 1.0, fratio + (ft - 1.0), fratio)
    fratio = np.where(fd < 0.0, fratio - fd, fratio)
    fratio = np.where(fd > 1.0, fratio + (fd - 1.0), fratio)
    edge = _bilinear(vals, it, i_n, np.clip(ft, 0.0, 1.0),
                     np.clip(fd, 0.0, 1.0))
    if mode == 1:
        new = np.minimum(rval, fma(1.5, fratio, edge))
    elif mode == 2:
        new = edge
    else:
        return rval
    return np.where(out, new, rval)


_log10 = np.frompyfunc(math.log10, 1, 1)
_exp10 = np.frompyfunc(lambda x: math.pow(10.0, x), 1, 1)


def table_rates(table, mode, dtev, ddens, te, ne, coefficient):
    """int2d of the log10 table at log10(Te/eV) and log10(ne/cm-3) of
    every cell; coefficient: 10**(value-6) (cm3/s to m3/s), else the
    value."""
    k = kernels.load("atomic")
    if k is not None:
        return k.table_rates(tab=np.asfortranarray(table), mode=mode,
                             dtev=dtev, ddens=ddens, te=te, ne=ne, qe=QE,
                             coefficient=int(coefficient))
    logt = np.asarray(_log10(te / QE), float)
    logd = np.asarray(_log10(ne / 1.0e6), float)
    ans = int2d(table, mode, dtev, ddens, logt, logd)
    if coefficient:
        return np.asarray(_exp10(ans - 6.0), float)
    return ans


# ------------------------------------------------------------------ adas
def adas_rates(r, reac):
    """(rates (nCv, ns), console) of get_adas_data: the adf11 file of
    type reac of each element (the year of ratadas.filelist when reac has
    no digit), zero for the stages the type has no data for and for
    elements without a file."""
    console = []
    ncv, ns = r.mesh.nCv, r.ns
    out = np.zeros((ncv, ns))
    kind = next((t for t in ADF11 if t[0] in reac), None)
    codes = element_codes(r)
    mode = r.b2mn.get_int("adas_extrap", 1)
    te, ne = np.asarray(r.te, float), np.asarray(r.ne, float)
    s = 0
    while s <= ns - 1:
        el = codes[s].lower()[:2]
        if el.rstrip() in ("d", "t"):
            el = "h"
        year, tail = "", ""
        if not any(c.isdigit() for c in reac):
            year, tail, c = files.adas_year(r.folder, reac, el.rstrip())
            console += c
        name = "%s%s/%s%s_%s%s.dat" % (reac, year, reac, year, el.rstrip(),
                                       tail)
        path, c = files.open_data(r.folder, name,
                                  "data.local/adas/adf11|modules/adas/adf11")
        console += c
        if path is None:
            console.append(" No ADAS file found : setting data to 0\n")
            s0 = s
            s += 1
            while s < ns and codes[s].lower() == codes[s0].lower():
                s += 1
            continue
        if kind is None:
            console.append(" ADAS data type %s not recognized!\n" % reac)
            return out, console
        _, iclass, first, last = kind
        try:
            data = files.adf11(path, iclass, os.path.getmtime(path))
        except files.DataError as err:
            raise StackError(str(err).rstrip("\n"))
        console += data.console
        if data.iz0 != _nint(r.zn[s]):
            raise StackError("ADAS tables: wrong element.\n reading file: "
                             "%s\n Wrong element in ADAS file" % name)
        for ic in range(data.ncnct):
            if s + ic >= ns or (ic > 0 and not lnext(r, s, s + ic)):
                continue
            if (ic == 0 and first) or (ic == data.ncnct - 1 and last) or \
                    0 < ic < data.ncnct - 1:
                table = data.blocks[ic if first else ic - 1]
            else:
                table = np.full(data.blocks.shape[1:],
                                6.0 if iclass < 10 else 0.0)
            missing = iclass < 10 and ((ic == 0 and not first) or
                                       (ic == data.ncnct - 1 and not last))
            if missing:
                out[:, s + ic] = 0.0
            else:
                out[:, s + ic] = table_rates(table, mode, data.dtev,
                                             data.ddens, te, ne,
                                             iclass < 10)
        s += data.ncnct
    return out, console


@op("adas")
def _adas(m):
    m.need(strings=1)
    reac = m.strings.pop().replace(" ", "")[:9]
    rates, console = adas_rates(m.run, reac)
    m.console += console
    m.push(rates, m.run.texts.species)
    m.work[-1].label = "ADAS %s rate" % reac.rstrip()



# ------------------------------------------------------------ coronal
NE_CORONAL = 1.0e16


def element_texts(r):
    """textsp of b2plot: a name per element (a new one where the nuclear
    charge changes), the mass number in front when it is not the usual
    one; the number of groups (nspecies) as B2.5 counts them (a new one
    where lnext does not link two neighbours)."""
    texts, il = [], 0
    for z, a in zip(r.zn, r.am):
        iz, imi = _nint(z), _nint(a)
        if iz == il:
            continue
        il = iz
        if iz == 0:
            texts.append(" n")
        elif iz <= 1:
            texts.append({1: " H", 2: " D", 3: " T"}.get(imi, ""))
        elif imi != NUCLEAR_MASS[iz - 1]:
            texts.append(" %d%s" % (imi, ELEMENTS[iz - 1].rstrip()))
        else:
            texts.append(" " + ELEMENTS[iz - 1])
    n = 1 + sum(not lnext(r, s, s + 1) for s in range(r.ns - 1))
    return (texts + [""] * n)[:n]


@op("cora")
def _cora(m):
    """Coronal radiation (W) per element: line radiation and
    bremsstrahlung at ne = 1e16 times the volume, ne and na."""
    from .cellsets import _species_index
    from .state import electron_rates
    r = m.run
    rt = electron_rates(r, np.full(r.mesh.nCv, NE_CORONAL), ("rd", "br"))
    texts = element_texts(r)
    group = _species_index(r, "b2espcr")[0].astype(int) - 1
    out = np.zeros((r.mesh.nCv, len(texts)))
    ne, na, vol = np.asarray(r.ne), np.asarray(r.na), r.mesh.cvVol
    for s in range(r.ns):
        out[:, group[s]] = out[:, group[s]] + \
            (rt["rrd"][:, s] + rt["rbr"][:, s]) * vol * ne * na[:, s]
    m.push(out, texts)
    m.work[-1].label = "Coronal radiation (W)"


@op("coni")
def _coni(m):
    """Coronal equilibrium ion densities: the density of each element
    shared among its charge states as ionisation and recombination at
    ne = 1e16 balance."""
    from .state import electron_rates
    r = m.run
    rt = electron_rates(r, np.full(r.mesh.nCv, NE_CORONAL), ("sa", "ra"))
    na = np.asarray(r.na)
    out = np.zeros((r.mesh.nCv, r.ns))
    s0 = 0
    while s0 < r.ns:
        s = s0
        while s < r.ns and _nint(r.zn[s]) == _nint(r.zn[s0]) and \
                abs(r.am[s] - r.am[s0]) < 1.0e-3:
            s += 1
        ntot = np.zeros(r.mesh.nCv)
        for j in range(s0, s):
            ntot = ntot + na[:, j]
        part = []
        for c1 in range(s0, s):
            prod = np.ones(r.mesh.nCv)
            for c2 in range(s0, c1):
                prod = prod * rt["rsa"][:, c2] / rt["rra"][:, c2 + 1]
            part.append(prod)
        divid = np.zeros(r.mesh.nCv)
        for p in part:
            divid = divid + p
        first = 1.0 / divid
        for c1 in range(s0, s):
            n = first if c1 == s0 else part[c1 - s0] * first
            out[:, c1] = n * ntot
        s0 = s
    m.push(out, r.texts.species)
    m.work[-1].label = plot_label("Coronal equilibrium ion density "
                                  "(m^{-3})", r.time, r.run_label)
