"""Line emission words of b2plot on the cells from ADAS adf15 photon
emissivity coefficients: nspe (the emissivity of the lines of a species
within a wavelength window, in photons/(m3 sr s)) and npec (the
excitation, recombination or charge exchange coefficients of those
lines, in m3/s, or the same weighted with the photon energy, in W m3).
The coefficients are cubic splines in ln T (at each table density), then
in ln n, of the ln of the table, continued linearly beyond it."""

import math
import os

import numpy as np

from .. import kernels
from ..files import adf15 as files
from . import splines
from .arith import fma
from .atomic import lnext
from .run import C, EV, PI
from .stack import StackError, op
from .texts import plot_label

H_PLANCK = 6.62607015e-34
PHOTON = H_PLANCK * C / 1.0e-10          # h c / (1 Angstrom) in J
NBLOCK = 500 + 1                         # selected blocks and a zero

_log = np.frompyfunc(math.log, 1, 1)
_exp = np.frompyfunc(math.exp, 1, 1)


def flog(x):
    with np.errstate(all="ignore"):
        return np.asarray(_log(np.asarray(x, float)), float)


def fexp(x):
    return np.asarray(_exp(np.asarray(x, float)), float)


def _mlog(x):
    """libm log, -inf at 0 and nan below as compiled code gives them."""
    if x > 0.0:
        return math.log(x)
    return -math.inf if x == 0.0 else math.nan


def pec(table, ib, xt, xd):
    """E3SPLN: the coefficients of block ib at ln T = xt and ln n = xd
    (cm-3, eV) of the cells."""
    ita, ida = table.ita[ib], table.ida[ib]
    lt = [_mlog(v) for v in table.teta[ib]]
    ld = [_mlog(v) for v in table.teda[ib]]
    tab = np.array([[_mlog(v) for v in row] for row in
                    table.pec[ib][:ita, :ida]])
    return fexp(splines.table2d(lt, ld, tab, xt, xd))


# ------------------------------------------------------------ selection
def partition_number(r, s):
    """The position of species s in its chain of charge states."""
    n = 0
    while s > 0 and lnext(r, s - 1, s):
        n, s = n + 1, s - 1
    return n


def selection(r, ic, nc, wl, dwl, ip):
    """(table, excitation, recombination, charge exchange blocks
    (0-based), console, err) as InitADAS and GetIBSEL choose them: the
    blocks within dwl of wl with the metastable index of the file list,
    once more with the file list of modules/adas when none is found;
    err: the file list names no data for the element."""
    st = dict(uid="", grp="", ext="", mie="  ", mir="  ", mic="  ")
    c, err = files.filelist(r.folder, nc, st)
    console = list(c)
    if err == 1:
        return None, [], [], [], console, True
    table, lists, c, err = _select(r, st, ic, nc, wl, dwl)
    console += c
    if err:
        c, _ = files.filelist(r.folder, nc, st, local=False)
        console += c
        table, lists, c, err = _select(r, st, ic, nc, wl, dwl)
        console += c
    if ip == 3 and st["mic"] == "  ":
        st["mic"] = "+T"
        table, lists, c, _ = _select(r, st, ic, nc, wl, dwl)
        console += c
        if not lists[2]:
            st["mic"] = "+1"
            table, lists, c, _ = _select(r, st, ic, nc, wl, dwl)
            console += c
    if ip == 3:
        lists[1] = []
    if table is not None and (table.iz0, table.iz) != (nc, ic):
        lists = [[], [], []]            # SPEC refuses the file
    return (table,) + tuple(lists) + (console, False)


def _select(r, st, ic, nc, wl, dwl):
    """GetIBSEL: (table, [ae, ar, ac], console, err)."""
    console = []
    metas = (st["mie"], st["mir"], st["mic"])
    name = files.file_name(st["uid"], st["grp"], st["ext"], nc, ic)
    path = None if name is None else files.find(r.folder, name)
    if path is None:
        console.append(" GetInfo: ERROR\n")
        table = None
        nbsel = 0
    else:
        try:
            table = files.adf15(path, os.path.getmtime(path))
        except (files.DataError, ValueError, IndexError) as e:
            raise StackError(str(e).strip() or "faulty adf15 file %s"
                             % path)
        nbsel = table.nbsel
    lists = [[], [], []]
    for ib in range(nbsel):
        if abs(wl - table.wavelength(ib)) > dwl:
            continue
        for k, kind in enumerate(("EXCIT", "RECOM", "CHEXC")):
            if files.streql(table.ctype[ib], kind) and \
                    files.streql(metas[k], table.cindm[ib]) and \
                    len(lists[k]) < NBLOCK - 1:
                lists[k].append(ib)
    err = nbsel == 0
    if not any(lists):
        console.append("GetIBSEL: none selected for ion charge: %2d and "
                       "nuclear charge: %2d\n" % (ic, nc))
        err = True
    return table, lists, console, err


# ----------------------------------------------------------- emissivity
def emissivity(table, blocks, ne, ni, ni1, nh, te):
    """GetEmissivity: (e, p) of the cells (cm-3, eV): the photon
    emissivity coefficients weighted with the densities, and the same
    with the photon energy of each line; blocks: the excitation,
    recombination and charge exchange blocks."""
    ae, ar, ac = blocks
    n = len(te)
    order = [(1, b) for b in ae] + [(2, b) for b in ar] + \
        [(3, b) for b in ac]
    k = kernels.load("atomic")
    if k is not None and order:
        nb = len(order)
        teta = np.zeros((files.NTDIM, nb), order="F")
        teda = np.zeros((files.NDDIM, nb), order="F")
        tab = np.ones((files.NTDIM, files.NDDIM, nb), order="F")
        ita, ida = np.zeros(nb, np.int32), np.zeros(nb, np.int32)
        wla, lot = np.zeros(nb), np.zeros(nb)
        for j, (_, b) in enumerate(order):
            ita[j], ida[j] = table.ita[b], table.ida[b]
            teta[:ita[j], j] = table.teta[b]
            teda[:ida[j], j] = table.teda[b]
            tab[:ita[j], :ida[j], j] = table.pec[b]
            wla[j], lot[j] = table.wavelength(b), table.teta[b][0]
        kinds = np.array([kd for kd, _ in order], np.int32)
        return k.adf15_emissivity(kinds, ita, ida, teta, teda, tab, lot,
                                  wla, PHOTON, ne, ni, ni1, nh, te)
    zero = np.zeros(n)
    sums = {1: [zero, zero], 2: [zero, zero], 3: [zero, zero]}
    dens = {1: ne, 2: ne, 3: nh}
    stage = {1: ni, 2: ni1, 3: ni1}
    xd, xte = flog(ne), flog(te)
    for kind, b in order:
        xt = xte
        if kind == 1:
            lo = table.teta[b][0]
            xt = np.where(te < lo, _mlog(lo), xte)
        peca = pec(table, b, xt, xd)
        wla = table.wavelength(b)
        s, p = sums[kind]
        sums[kind] = [s + peca,
                      p + (((peca * dens[kind]) * stage[kind]) * PHOTON)
                      / wla]
    pece, pecr, pecc = sums[1][0], sums[2][0], sums[3][0]
    with np.errstate(all="ignore"):
        e = fma(pecc * nh, ni1, fma(pece * ne, ni, (pecr * ne) * ni1))
    return e, (sums[1][1] + sums[2][1]) + sums[3][1]


TITLES = {1: "Excitation PEC %s in m^{3}/s",
          2: "Recombination PEC %s in m^{3}/s",
          3: "Charge exchange PEC %s in m^{3}/s",
          4: "Excitation power coefficient %s in W m^{3}",
          5: "Recombination power coefficient %s in W m^{3}",
          6: "Charge exchange power coefficient %s in W m^{3}",
          0: "Emissivity %s in photons/(m^{3} sr s)"}


def calculate(m, s, iwl, idwl, mode):
    """CalculateEmissivity: push the field of species s."""
    r = m.run
    ip = 0 if mode <= 0 else (mode - 1) % 3 + 1
    ic, nc = partition_number(r, s), int(np.rint(r.zn[s]))
    table, ae, ar, ac, console, err = selection(r, ic, nc, float(iwl),
                                                float(idwl), ip)
    m.console += console
    n = r.mesh.nCv
    if err:
        out = np.zeros(n)
    else:
        lne = np.asarray(r.ne, float) / 1.0e6
        lte = np.asarray(r.te, float) / EV
        if ip > 0:
            lni = np.full(n, 1.0 if ip == 1 else 0.0)
            lni1 = np.full(n, 1.0 if ip >= 2 else 0.0)
            lnh = np.full(n, 1.0 if ip == 3 else 0.0)
        else:
            from .neutralcells import hydrogenic_atoms
            lni = np.asarray(r.na[:, s], float) / 1.0e6
            lni1 = np.asarray(r.na[:, s + 1], float) / 1.0e6 \
                if s + 1 < r.ns else np.zeros(n)
            lnh = hydrogenic_atoms(r) / 1.0e6
        e, p = emissivity(table, (ae, ar, ac), lne, lni, lni1, lnh, lte)
        if mode > 3:
            e = p
        with np.errstate(all="ignore"):
            if ip == 3:
                out = e * 1.0e-6
            elif ip > 0:
                out = (e / lne) * 1.0e-6
            else:
                out = (e / (4.0 * PI)) * 1.0e6
    m.push(out, r.texts.blank)
    text = TITLES[mode if mode in TITLES else 0] % \
        ("(%d\\mS\\d%d A)" % (iwl, idwl))
    text = text + r.texts.species[s]
    m.work[-1].label = plot_label(text, r.time, r.run_label)


def _needs_nh(r):
    from .matrix import LABELS
    return LABELS["nh"].available(r)


@op("nspe", "nspec")
def _nspe(m):
    m.need(ints=3)
    s = m.ints[-3]
    if not 0 <= s < m.run.ns:
        m.console.append(" Faulty parameter is = %12d  for nspec!\n" % s)
        return
    calculate(m, s, m.ints[-2], m.ints[-1], 0)
    m.pop_ints(3)


_nspe.needs = _needs_nh


@op("npec")
def _npec(m):
    m.need(ints=4)
    s, mode = m.ints[-4], m.ints[-1]
    if not 0 <= s < m.run.ns or not 1 <= mode <= 6:
        m.console.append(" Faulty parameters for npec!\n")
        return
    calculate(m, s, m.ints[-3], m.ints[-2], mode)
    m.pop_ints(4)
