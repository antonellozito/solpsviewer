"""The plasma state of a run as b2pl.exe reads it: the state file
(open_b2fstate: b2fstate when it holds a plasma state, else b2fstati, as
a run stopped by an error leaves it) and b2fplasma."""

import os

import numpy as np

from ..tools.cellfiles import GeometryFile
from .cf import CfFile
from .find import find_file

# the array layout of every record of b2fplasma and b2fstate (Fortran
# dimensions): c nCv, f nFc, s ns, digits fixed sizes
LAYOUT = {
    "cs": """na ua kinrgy resco resmo rsana rrana rcxna rsamo rramo rcxmo rsahi
        rrahi rcxhi rqahe rqrad rqbrm b2stbc_sna b2stbr_sna b2stbm_sna
        b2stbc_smo b2stbr_smo b2stbm_smo sna0_eir sna0_eir_papl sna0_eir_pmpl
        sna0_eir_pipl sna0_eir_pppl sna0_eir_core smo0_eir smo0_eir_mapl
        smo0_eir_mmpl smo0_eir_mipl smo0_eir_mppl smr0_eir smd0_eir smcf smfr
        smpr smpt cthe cthi hcib dpa0 dna0 vsa0""",
    "c": """ne te ti tn po kt zt reshe reshi reshn resmt respo reskt reszt
        skt_prod skt_diss b2stbc_she b2stbr_she b2stbm_she b2stbc_shi
        b2stbr_shi b2stbm_shi b2stbc_shn b2stbr_shn b2stbc_sch b2stbr_sch
        b2stbc_sne b2stbr_sne b2stbm_sne b2stbc_skt b2stbr_skt b2stbc_szt
        b2stbr_szt she0_eir she0_eir_eael she0_eir_emel she0_eir_eiel
        she0_eir_epel shi0_eir shi0_eir_eapl shi0_eir_empl shi0_eir_eipl
        shi0_eir_eppl b2npht_shei sch0_eir sne0_eir b2sihs_divua b2sihs_divue
        b2sihs_exba b2sihs_exbe b2sihs_fraa b2sihs_joule b2sihs_str
        b2sihs_visa ceqp fllim_al_c sig0 hce0 alf0 hci0 dkt0 dzt0 dna_ExB
        hce_ExB hci_ExB""",
    "f2s": """uadia fna fna_pll fna_pinch fna_ecrb fna_dia fna_ch fna_nanom
        fna_panom fmo fmo_flua fmo_cvsa fmo_hybr fna_mdf fna_fcor fna_nodrift
        fna_he fnaPSch fna_eir fna_32 fna_52 fhm fhp vaecrb vadia wadia cdna
        cdpa cvla cvsa cvsa_cl fllim0fna fllim0fhi""",
    "f2": """fne fni fhe fhe_conv fhe_cond fhe_thermj fhe_dia fhe_strange fhi
        fhi_conv fhi_cond fhi_dia fhi_strange fhi_inert fhi_vispar fhi_visper
        fhi_visq fhi_anml fhi_viskt fhi_vzh fhn fch fch_32 fch_52 fkt fzt
        fch_p fhe_mdf fhi_mdf fhePSch fhiPSch fne_eir fhe_eir fhi_eir fni_32
        fni_52 fne_32 fne_52 fchdia fchin fchvispar fchvisper fchvisq fchviskt
        fchinert fchanml fht fhj veecrb vedia floe_noc floi_noc calf chce chci
        chve chvi cdkt cdzt csig""",
    "c2s": "sna vla0",
    "c4s": "smo smq b2npmo_smaf b2npmo_smag b2npmo_smav",
    "c4": "shi she shn skt szt",
    "f": """chvemx chvimx fllime fllimi f_luc_ke f_luc_ki f_luc_et f_luc_sg
        f_luc_al fllim_ke fllim_ki fllim_al""",
    "f2ss": "csigin",
    "fs": "fllimvisc",
    "1": "time",
}
SHAPE = {name: code for code, names in LAYOUT.items()
         for name in names.split()}


def state_file(folder):
    """Path of the file b2pl.exe reads the species and the state from."""
    path = os.path.join(folder, "b2fstate")
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        with open(path, errors="replace") as f:
            for k, line in enumerate(f):
                if k >= 10000:
                    break
                if line[:4] == "*cf:" and " na " in line[4:]:
                    return path
    rel = find_file(folder, "b2fstati")
    if rel is None:
        raise FileNotFoundError("b2fstate without plasma state, and no "
                                "b2fstati")
    return os.path.normpath(os.path.join(folder, rel))


class StateHeader:
    """Sizes, species charges and masses, label and time of the state
    (nCv and nFc None for a structured state, which has nx, ny, ns)."""

    def __init__(self, folder):
        f = GeometryFile(state_file(folder))
        self.nCv, self.nFc, self.ns = (f.scalar(n) for n in
                                       ("nCv", "nFc", "ns"))
        self.zamin, self.zamax, self.zn, self.am = (
            f.get(n) for n in ("zamin", "zamax", "zn", "am"))
        t = f.get("time")
        self.time = float(t[0]) if t is not None else 0.0


class Plasma:
    """The plasma arrays as b2pl.exe holds them: b2fplasma (when the run
    folder has one) with the records of b2fstate read over it, unless the
    state file is b2fstati (a run stopped by an error). get(label) gives
    the array with its Fortran dimensions, zeros for a record neither file
    holds, None for a label of no known layout. mapper: the
    StructuredMap of a structured run, whose records it maps to the 3.2
    layout."""

    # the records b2fstate holds (read_state); they come from b2fstate
    STATE = set("""na ne ua uadia te ti tn po kt zt fna fhe fhi fhn fch fch_32
        fch_52 kinrgy fhm fkt fzt time fch_p fna_mdf fhe_mdf fhi_mdf fna_fcor
        fna_nodrift fna_he fnaPSch fhePSch fhiPSch fna_eir fne_eir fhe_eir
        fhi_eir fna_32 fna_52 fni_32 fni_52 fne_32 fne_52 fchdia fchin
        fchvispar fchvisper fchvisq fchviskt fchinert vaecrb vadia wadia
        veecrb vedia floe_noc floi_noc""".split())

    def __init__(self, folder, nCv, nFc, ns, mapper=None):
        self.sizes = dict(c=nCv, f=nFc, s=ns)
        self.mapper = mapper
        path = state_file(folder)
        self.initial = os.path.basename(path) == "b2fstati"
        self.state = CfFile(path)
        p = os.path.join(folder, "b2fplasma")
        self.plasma = CfFile(p) if os.path.isfile(p) else None
        # without b2fplasma b2pl.exe keeps the default version and
        # computes the sources from the state
        self.version = self.plasma.version if self.plasma else \
            "00.000.000"
        self._cache = {}

    def dims(self, label):
        code = SHAPE.get(label)
        if code is None:
            return None
        if code == "1":
            return (1,)
        out = []
        for ch in code:
            out.append(self.sizes[ch] if ch in self.sizes else int(ch))
        return tuple(out)

    def raw(self, label):
        """The record as read (1D), from the file b2pl.exe takes it from,
        or None."""
        if self.mapper is not None:
            return self._mapped(label)
        if label in self.STATE and not self.initial and \
                label in self.state:
            return self.state.get(label)
        if self.plasma is not None and label in self.plasma:
            return self.plasma.get(label)
        return None

    def _mapped(self, label):
        """raw for a structured run, in the 3.2 layout."""
        if label in self.STATE and not self.initial:
            a = self.mapper.state(self.state, label)
            if a is not None:
                return a
        if self.plasma is not None:
            return self.mapper.plasma(self.plasma, label)
        return None

    def has(self, label):
        return self.raw(label) is not None

    def why_absent(self, label):
        """Why the record is in neither file ("" when it is)."""
        if self.has(label):
            return ""
        if self.plasma is None:
            return "%s: the run has no b2fplasma" % label
        return "%s is not in the b2fplasma of this run (version %s)" % (
            label, self.version)

    def get(self, label):
        if label in self._cache:
            return self._cache[label]
        dims = self.dims(label)
        if dims is None:
            return None
        a = self.raw(label)
        n = int(np.prod(dims))
        if a is None:
            a = np.zeros(n)
        elif a.size != n:
            raise ValueError("%s: %d values, %d expected" % (label, a.size,
                                                           n))
        a = np.asarray(a, float).reshape(dims[::-1]).T
        self._cache[label] = a
        return a
