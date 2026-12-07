"""The wall interaction b2plot estimates from the plasma of a run
(wall_estimates), made once per run: for a run without the B2.5 wall
model (b2stbr_sput_dst < 0) the material of each B2.5 wall element
(that of the EIRENE surface on its face in fort.35, else of the first
wall along its normal), its surface temperature (that of the EIRENE
surface) and the physical sputtering, reflection, chemical and
radiation enhanced sputtering yields of the species at their incident
energy; for every run the mean implantation depth of the species in
the wall materials (TRIM ranges). The incident energy is that of
engine.wall.model_values; the B2.5 neutrals of the EIRENE atoms take
the yields and depths of each EIRENE stratum, weighted with its atom
flux, where EIRENE has them (engine.impact)."""

import os

import numpy as np

from .. import kernels
from ..files import eirene as efiles
from ..files import trim
from ..files.atomic import open_data
from ..files.find import find_file
from ..files.walldata import AREAS, _split
from .atomic import element_codes
from .impact import strata
from .run import AVOGR, EV, PI
from .sputter import Tables, chmsput, ressput
from .texts import ELEMENTS
from .wall import model_values, wall
from .wallheat import KBOLT, along_normals


class Estimates:
    """The estimates of a run: ez (Z of the material of each element, 0
    for none), temperature (K), the yields (nbnd, ns) and the console
    lines of the estimate."""

    def __init__(self, r):
        w = wall(r)
        n, ns = w.nbnd, len(r.zn)
        self.console = []
        self.ez = np.zeros(n, int)
        self.temperature = np.zeros(n)
        self.yields = {k: np.zeros((n, ns)) for k in (
            "sput", "sput2", "backscat", "backscae", "sputchem",
            "sputres")}
        if r.b2mn.get_int("b2stbr_sput_dst", -1) < 0:
            self._eirene(r, w)
        self.depth = self._depths(r, w)
        self.console.extend(strata(r, w.nbnd).console)

    def _eirene(self, r, w):
        """wall_yields_eirene."""
        out = self.console
        out.append(" Wall interaction estimated from the plasma of the "
                   "run (no B2.5 wall model), materials from EIRENE\n")
        f = eirene_faces(r)
        if f.std is None:
            out.append(" Wall interaction not estimated: no EIRENE input "
                       "in JSON form (eirene.input.json)\n")
            return
        out.extend(f.console)
        std, add = f.std, f.add
        n = w.nbnd
        ez, ea, et = np.zeros(n, int), np.zeros(n), np.zeros(n)
        nown = 0
        for ib in np.flatnonzero(f.own > 0):
            s = std[f.own[ib] - 1]
            ez[ib], ea[ib], et[ib] = s.z, s.a, s.t
            nown += 1
        adds = [(s.z, s.a, s.t, s.p) for s in add
                if s.iliin > 0 and s.z > 0]
        nray, nnone = along_normals(w.r1[:n], w.z1[:n], w.r2[:n], w.z2[:n],
                                    ez, ea, et, adds)
        out.append(" Wall interaction: %6d elements on their EIRENE wall,"
                   "%6d facing one,%6d without a material\n"
                   % (nown, nray, nnone))
        self.ez, self.temperature = ez, et
        erel = _erel(r.folder) if np.any(ez == 6) else 0.0
        b = r.b2mn
        tab = Tables(r, [int(z) for z in ez if z > 0],
                     b.get_int("b2stbr_sput_phys_col", 3),
                     b.get_int("b2stbr_sput_phys_model", 1),
                     b.get_int("b2stbr_refl_model", 1))
        mv = model_values(r)
        ei, flux = mv["incident_energy"], mv["wall_flux"]
        me = r.mesh
        fc = w.imapfc[:n] - 1
        c1, c2 = me.fcCv[fc, 0] - 1, me.fcCv[fc, 1] - 1
        h1, h2 = me.fcHc[fc, 0], me.fcHc[fc, 1]
        with np.errstate(all="ignore"):
            zf = (r.rza[c1, :] * h2[:, None] + r.rza[c2, :] * h1[:, None]
                  ) / (h1 + h2)[:, None]
        yields(r, tab, ez, ea, et, ei[:n], flux[:n], zf, erel, self.yields)

        def stratum(e):
            y = {k: np.zeros((n, len(r.zn))) for k in self.yields}
            yields(r, tab, ez, ea, et, e, flux[:n], zf, erel, y)
            return y
        self.yields = strata(r, n).average(stratum, self.yields)

    def _depths(self, r, w):
        """wall_depths: the mean implantation depth (m) of each species
        in the material of each element (none without one), of the B2.5
        neutrals of the EIRENE atoms the mean over the strata."""
        n = w.nbnd
        ei = model_values(r)["incident_energy"][:n]
        tables = {}
        out = depths(r, self.ez, ei, tables)
        return strata(r, n).average(
            lambda e: depths(r, self.ez, e, tables), out)


def depths(r, ez, ei, tables):
    """The mean implantation depth (m) of each species at its incident
    energy ei (n, ns) in the material ez of each element, the range
    tables read kept in tables."""
    n, ns = ei.shape
    out = np.zeros((n, ns))
    col = r.b2mn.get_int("b2stbr_sput_phys_col", 3)
    codes = element_codes(r)
    k = kernels.load("wall")
    if k is not None:
        return _depths_kernel(k, r, ez, ei, codes, col, tables)
    for ib in range(n):
        iz = int(ez[ib])
        if iz <= 0 or iz > len(ELEMENTS):
            continue
        for s in range(ns):
            e = ei[ib, s]
            if e <= 0.0:
                continue
            key = (codes[s], iz)
            if key not in tables:
                tables[key] = trim.ranges(
                    r.folder, (codes[s] + ELEMENTS[iz - 1]).lower(), col)
            t = tables[key]
            if len(t) <= 0:
                continue
            if e < t.energy[0]:
                d = 0.0
            elif e >= t.energy[-1]:
                d = t.value[-1]
            else:
                i = 0
                while t.energy[i + 1] <= e:
                    i += 1
                f = (e - t.energy[i]) / (t.energy[i + 1] - t.energy[i])
                d = t.value[i] + f * (t.value[i + 1] - t.value[i])
            out[ib, s] = out[ib, s] + 1.0 * d * 1.0e-10
    return out


def yields(r, tab, ez, ea, et, ei, flux, zf, erel, y):
    """The yields y (sput, sput2, backscat, backscae, sputchem, sputres:
    (n, ns) each) of the species of run r at their incident energies ei
    (eV), fluxes and charges zf on the elements of materials ez, masses
    ea and temperatures et (K), with the TRIM tables tab."""
    k = kernels.load("wall")
    if k is not None:
        got = k.wall_yields(
            ez, [tab.target.get(int(z), 0) for z in ez], ea, et, ei, zf,
            flux, r.zn, r.am, r.zamin, np.asarray(tab.index) + 1, tab.es,
            tab.tgdns, tab.theta, *_flat_tables(tab), erel,
            [EV, KBOLT, AVOGR, PI])
        for key, v in zip(("sput", "sput2", "backscat", "backscae",
                           "sputchem", "sputres"), got):
            y[key][:] = v
        return
    for ib in range(len(ez)):
        iz = int(ez[ib])
        if iz <= 0:
            continue
        itg = tab.target.get(iz, 0)
        if itg <= 0:
            continue
        layer = [(iz, 1.0)]
        for s in range(len(r.zn)):
            e = ei[ib, s]
            if e <= 0.0:
                continue
            z = zf[ib, s]
            y["sput"][ib, s] = tab.sputter(s, z, itg, float(iz), ea[ib],
                                           e * EV)
            y["sput2"][ib, s] = tab.sputter2(s, itg, e * EV)
            if r.zamin[s] != 0.0:
                y["backscat"][ib, s] = tab.reflect(s, e * EV, layer)
                y["backscae"][ib, s] = tab.reflect2(s, e * EV, layer)
            if iz == 6:
                fl = max(0.0, flux[ib, s])
                if int(round(r.zn[s])) == 1:
                    y["sputchem"][ib, s] = chmsput(
                        e, z, r.zn[s], 6.0, r.am[s], ea[ib], et[ib], fl,
                        erel)
                y["sputres"][ib, s] = ressput(
                    e, z, r.zn[s], 6.0, r.am[s], ea[ib], et[ib], fl,
                    tab.es[itg - 1])


def _flat_tables(tab):
    """lt (4, nu, nt) lengths of the tables y, ye, rn, re of each column
    and target (-1 no data, 0 the formula), ot their offsets into the
    energies (J) and values, for the kernel."""
    nu, nt = max(tab.index) + 1, len(tab.tz)
    lt = np.zeros((4, nu, nt), np.int32)
    ot = np.zeros((4, nu, nt), np.int32)
    e, v = [0.0], [0.0]
    for i, (lengths, tables) in enumerate(((tab.ny, tab.y), (tab.nye, tab.ye),
                                           (tab.nrn, tab.rn),
                                           (tab.nre, tab.re))):
        for iu in range(nu):
            for itg in range(nt):
                ln = lengths.get((iu, itg), 0)
                lt[i, iu, itg] = ln
                if ln > 0:
                    t = tables[(iu, itg)]
                    ot[i, iu, itg] = len(e)
                    e += list(t.energy)
                    v += list(t.value)
    return lt, ot, e, v


def _depths_kernel(k, r, ez, ei, codes, col, read):
    """wall_depths with the kernel: the range tables of the materials
    and species met (energy above 0), read as the Python version reads
    them (those read kept in read)."""
    n, ns = ei.shape
    mats = sorted({int(z) for z in ez if 0 < z <= len(ELEMENTS)})
    kz = np.array([mats.index(int(z)) + 1 if int(z) in mats else 0
                   for z in ez], np.int32)
    lt = np.zeros((ns, max(1, len(mats))), np.int32)
    ot = np.zeros_like(lt)
    e, v = [0.0], [0.0]
    for j, iz in enumerate(mats):
        on = ez == iz
        for s in range(ns):
            if not np.any(ei[on, s] > 0.0):
                continue
            key = (codes[s], iz)
            if key not in read:
                read[key] = trim.ranges(
                    r.folder, (codes[s] + ELEMENTS[iz - 1]).lower(), col)
            t = read[key]
            lt[s, j] = len(t)
            if len(t) > 0:
                ot[s, j] = len(e)
                e += list(t.energy)
                v += list(t.value)
    return k.wall_depths(kz, ei, lt, ot, e, v)


class Faces:
    """The EIRENE surfaces of run r: std, add (None without
    eirene.input.json), own (nbnd,) the standard surface (from 1) on the
    face of each B2.5 wall element when it has a material (ILIIN above
    0, Z above 0), else 0; console, the lines of the reading."""

    def __init__(self, r):
        w = wall(r)
        n = w.nbnd
        self.std = self.add = None
        self.own = np.zeros(n, int)
        self.console = []
        surf = efiles.surfaces(r.folder, EV, KBOLT)
        if surf is None:
            return
        std, add = surf
        self.std, self.add = std, add
        fsurf = _face_surfaces(r, std, self.console)
        for ib in range(n):
            k = fsurf.get(int(w.imapfc[ib]), 0)
            if 1 <= k <= len(std) and std[k - 1].iliin > 0 and \
                    std[k - 1].z > 0:
                self.own[ib] = k


def eirene_faces(r):
    """The Faces of run r, read once."""
    if "_eirene_faces" not in r.__dict__:
        r.__dict__["_eirene_faces"] = Faces(r)
    return r.__dict__["_eirene_faces"]


def _face_surfaces(r, std, out):
    """{face: EIRENE surface} of the triangle sides in fort.35 (14
    numbers per triangle: the surface of each side, the faces last; for
    a structured run the same pairs from fort.44), a standard surface of
    a wall kept against one that is not (the mouth of a pump or a duct);
    {} without the file."""
    fs = {}
    pairs = efiles.face_surfaces(r.folder)
    if pairs is None:
        rel = find_file(r.folder, "fort.35")
        if rel is None:
            out.append(" Wall interaction: no fort.35, materials only "
                       "along the outward normals\n")
            return fs
        pairs = _fort35_pairs(os.path.join(r.folder, rel))
    nfc = len(r.mesh.fcCv)
    nstd = len(std)
    for ifc, isf in pairs:
        if ifc < 1 or ifc > nfc or isf < 1:
            continue
        old = fs.get(ifc, 0)
        if 1 <= old <= nstd and std[old - 1].iliin > 0:
            if isf > nstd or std[isf - 1].iliin <= 0:
                continue
        fs[ifc] = isf
    return fs


def _fort35_pairs(path):
    """(face, surface) of each triangle side of a 3.2 fort.35, in the
    order of the file."""
    lines = trim.Lines(path)
    try:
        ntri = int(lines.numbers(1)[0])
    except (EOFError, ValueError):
        return
    for _ in range(ntri):
        try:
            v = [int(x) for x in lines.numbers(14)]
        except (EOFError, ValueError):
            return
        for k in range(3):
            yield abs(v[11 + k]), -v[3 * k + 3]


def _erel(folder):
    """erel of carbon: the fifth line of Surface_properties/C."""
    p, _ = open_data(folder, "Surface_properties/C", AREAS)
    if p is None:
        return 0.0
    with open(p, errors="replace") as f:
        lines = f.read().splitlines()[4:]
    for line in lines:
        words = _split(line)
        if words:
            try:
                return float(words[0].replace("d", "e").replace("D", "E"))
            except ValueError:
                return 0.0
    return 0.0


def estimates(r):
    """The wall estimates of run r, made once."""
    if "_estimates" not in r.__dict__:
        r.__dict__["_estimates"] = Estimates(r)
    return r.__dict__["_estimates"]
