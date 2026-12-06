"""The cell fields of fort.44 as b2plot reads them (ngread: species by
species, the guard cells of the densities, temperatures, fluxes and
emissivities taken from their inner neighbour) and the labels that show
them. Without fort.44 (or with fields its version does not write)
b2plot shows arrays it never set: those labels are left to b2pl.exe."""

import numpy as np

from ..files import eirene as files
from ..files.find import find_file
from .matrix import Out, formula
from .run import EV, QE

ALL = 1000                  # as many components as the field has


class Cells:
    """fort.44 of a run: version, species and their names as written,
    cell fields read when asked."""

    def __init__(self, r):
        self.f44 = f44 = files.fort44(r.folder)
        head = f44.lines[0].split()
        self.ncvp, self.version = int(head[0]), int(head[1])
        second = f44.lines[1].split()
        self.nplsi = int(second[3]) if self.version >= 20260128 and \
            len(second) > 3 else 0
        n = f44.natm + f44.nmol + f44.nion
        raw = [line.rstrip() for line in f44.lines[2:2 + n]]
        a, b = f44.natm, f44.natm + f44.nmol
        self.count = dict(atm=f44.natm, mol=f44.nmol, ion=f44.nion,
                          pls=self.nplsi, one=1)
        self.names = dict(atm=raw[:a], mol=raw[a:b], ion=raw[b:])
        self.mesh = r.mesh
        self.cache = {}

    def field(self, name, kind, extend):
        """(nCv, n) values of the n species of a kind."""
        key = (name, kind)
        if key not in self.cache:
            me = self.mesh
            n = self.count[kind]
            v = self.f44.block(name).reshape(n, self.ncvp).T.copy()
            if extend:
                for iCv in range(me.nCi, me.nCv):
                    iFc = me.cvFc[me.cvFcP[iCv, 0] - 1] - 1
                    v[iCv] = v[min(me.fcCv[iFc, 0], me.fcCv[iFc, 1]) - 1]
            self.cache[key] = v
        return self.cache[key]


def cells(r):
    if "_fort44cells" not in r.__dict__:
        r.__dict__["_fort44cells"] = Cells(r)
    return r.__dict__["_fort44cells"]


def _usable(r):
    if r.b2mn.get_int("b2mndr_eirene", 0) == 0:
        return "EIRENE off (fields never set)"
    if find_file(r.folder, "fort.44") is None:
        return "no fort.44 (fields never set)"
    if cells(r).ncvp != r.mesh.nCv:
        return "fort.44 with fewer cells than the grid"
    return ""


def _needs(name, since=0):
    def needs(r):
        why = _usable(r)
        if why:
            return why
        c = cells(r)
        if c.version < since:
            return "fort.44 older than %d without %s" % (since, name)
        if since and not c.f44.has(name):
            return "fort.44 without %s" % name
        return ""
    return needs


TEXTS = dict(atm="atoms", mol="molecules", ion="ions")


def _species_label(label, name, kind, desc, scale=1.0, extend=True,
                   since=0):
    """b2plot's copy of a per-species field (zeros and a blank name
    without species of the kind)."""
    def f(r):
        c = cells(r)
        if c.count[kind] <= 0:
            return Out(np.zeros((r.mesh.nCv, 1)), [" "])
        return Out(c.field(name, kind, extend) * scale, c.names[kind])
    formula(label, ALL, "blank", desc, needs=_needs(name, since))(f)


_species_label("dab2", "dab2", "atm", "Atomic density (m^{-3})")
_species_label("dmb2", "dmb2", "mol", "Molecular density (m^{-3})")
_species_label("dib2", "dib2", "ion", "Test ion density (m^{-3})")
_species_label("tab2", "tab2", "atm", "Neutral atom temperature (eV)",
               1.0 / EV)
_species_label("tmb2", "tmb2", "mol", "Neutral molecule temperature (eV)",
               1.0 / EV)
_species_label("tib2", "tib2", "ion", "Test ion temperature (eV)", 1.0 / EV)
for _lab, _name, _kind, _desc in (
        ("rfla", "rfluxa", "atm", "Radial atomic flux (s^{-1}.m^{-2})"),
        ("rflm", "rfluxm", "mol", "Radial molecular flux (s^{-1}.m^{-2})"),
        ("refa", "refluxa", "atm", "Radial atomic energy flux (W.m^{-2})"),
        ("refm", "refluxm", "mol",
         "Radial molecular energy flux (W.m^{-2})"),
        ("pfla", "pfluxa", "atm", "Poloidal atomic flux (s^{-1}.m^{-2})"),
        ("pflm", "pfluxm", "mol",
         "Poloidal molecular flux (s^{-1}.m^{-2})"),
        ("pefa", "pefluxa", "atm",
         "Poloidal atomic energy flux (W.m^{-2})"),
        ("pefm", "pefluxm", "mol",
         "Poloidal molecular energy flux (W.m^{-2})")):
    _species_label(_lab, _name, _kind, _desc)
_species_label("neutrad", "eneutrad", "atm",
               "Power loss due to atom radiation (W)", -1.0, False,
               20071209)
_species_label("molrad", "emolrad", "mol",
               "Power loss due to molecule radiation (W)", -1.0, False,
               20180323)
_species_label("ionrad", "eionrad", "ion",
               "Power loss due to molecular ion radiation (W)", -1.0,
               False, 20180323)


def _plain(name):
    """A species name as b2plot matches it: lower case, without ^ { }
    and the blanks after the first character."""
    return "".join(c.lower() for i, c in enumerate(name)
                   if c not in "^{}" and not (c == " " and i > 0))


def _nh_needs(r):
    if r.b2mn.get_int("b2mndr_eirene", 0) == 0 or \
            find_file(r.folder, "fort.44") is None:
        return ""
    return _usable(r)


@formula("nh", 1, "blank", "Hydrogenic atom density (m^{-3})",
         needs=_nh_needs)
def hydrogenic_atoms(r):
    """nh of b2plot: the hydrogenic neutral fluid species and, with
    fort.44, the EIRENE atoms named as the species with charge 0."""
    out = np.zeros(r.mesh.nCv)
    eirene = not _nh_needs(r) and r.b2mn.get_int("b2mndr_eirene", 0) \
        and find_file(r.folder, "fort.44") is not None
    names = cells(r).names["atm"] if eirene else []
    for s in range(r.ns):
        if not (r.neutral[s] and int(np.rint(r.zn[s])) == 1):
            continue
        out = out + r.na[:, s]
        plain = _plain(r.texts.species[s])
        for k, a in enumerate(names):
            if plain == (a.rstrip() + "0").lower():
                out = out + cells(r).field("dab2", "atm", True)[:, k]
    return out


def _emission(label, name, desc):
    def f(r):
        return cells(r).field(name, "one", True)
    formula(label, 1, "blank", desc, needs=_needs(name))(f)


_emission("ahal", "emiss",
          "Atomic H-\\Ga\\R emissivity (photons.m^{-3}.s^{-1})")
_emission("mhal", "emissmol",
          "Molecular H-\\Ga\\R emissivity (photons.m^{-3}.s^{-1})")


def _dissociation(label, name, desc, old_scale):
    """srcml, edissml: per cell volume and in other units before fort.44
    version 20240627; zeros before 960511."""
    def f(r):
        c = cells(r)
        n = c.count["mol"]
        if n <= 0:
            return Out(np.zeros((r.mesh.nCv, 1)), [" "])
        if c.version < 960511:
            v = np.zeros((r.mesh.nCv, n))
        else:
            v = c.field(name, "mol", False)
        if c.version < 20240627:
            return Out((v * r.mesh.cvVol[:, None]) * old_scale,
                       c.names["mol"])
        return Out(v * -1.0, c.names["mol"])
    formula(label, ALL, "blank", desc, needs=_needs(name))(f)


_dissociation("srcml", "srcml", "Molecule dissociation rate (#.s^{-1})",
              -1.0e6 / QE)
_dissociation("edissml", "edissml",
              "Power to atoms due to molecule dissociation (W)", -1.0e6)


def fluids_list(r):
    """The EIRENE bulk ion (from 1, 0 for none) of each B2.5 species: the
    charged ones in order, then with b2mn_spatial_hybrid the hydrogenic
    neutrals."""
    out = np.zeros(r.ns, int)
    i = 0
    for s in range(r.ns):
        if not r.neutral[s]:
            i += 1
            out[s] = i
    if r.b2mn.get_int("b2mn_spatial_hybrid", 0) != 0:
        for s in range(r.ns):
            if r.neutral[s] and int(np.rint(r.zn[s])) == 1:
                i += 1
                out[s] = i
    return out


def _recrad_needs(r):
    why = _usable(r)
    if why or cells(r).version < 20261122:
        return why
    return "" if cells(r).f44.has("erecrad") else "fort.44 without erecrad"


@formula("recrad", -1, "species",
         "Power loss due to recombination radiation (W)",
         needs=_recrad_needs)
def _recrad(r):
    """The recombination radiation of each EIRENE bulk ion on its B2.5
    species (zeros before fort.44 version 20261122)."""
    c = cells(r)
    out = np.zeros((r.mesh.nCv, r.ns))
    if c.version < 20261122:
        return out * -1.0
    v = c.field("erecrad", "pls", False)
    for s, k in enumerate(fluids_list(r)):
        if 1 <= k <= v.shape[1]:
            out[:, s] = v[:, k - 1]
    return out * -1.0
