"""The data of a run the local engine answers from: mesh and metric, the
plasma state (b2fstate, b2fplasma, the residuals of b2ftrack), the atomic
rates at the plasma state (b2frates) and the quantities b2pl.exe derives
at its start. Everything is computed on first use: Run.<name> is a
plasma record, a start-up quantity (engine.state) or a rate."""

import numpy as np

from ..files.cf import CfFile
from ..files.find import path as find_path
from ..files.plasma import Plasma
from ..mesh.metric import metric
from . import recompute  # noqa: F401  (the sources of old b2fplasma)
from . import state
from .arith import fma
from .texts import Texts

# physical constants (b2mod_constants, CODATA 2022)
PI = 3.141592653589793238462643383280
C = 2.99792458e8
ME = 9.1093837139e-31
MP = 1.67262192595e-27
EV = QE = 1.602176634e-19
MU0 = 1.25663706127e-6
EPS0 = 8.8541878188e-12
AVOGR = 6.02214076e23
KBOLT = 1.380649e-23
TINY = np.finfo(float).tiny
CUTLL = float(np.log(TINY))                  # b2mod_math_init
CUTLO = max(TINY, float(np.exp(CUTLL)))

TRACK = ("resco", "corpa", "resmo", "corua", "resmt", "corut", "reshe",
         "corte", "reshi", "corti", "respo", "corpo")


class Run:
    """One run on the local engine (folder: where b2pl.exe would run)."""

    def __init__(self, folder, mesh, b2mn, header, species, run_label=""):
        self.folder = folder
        self.mesh = mesh
        self.b2mn = b2mn
        self.header = header
        self.ns = header.ns
        self.zn = np.asarray(header.zn, float)
        self.am = np.asarray(header.am, float)
        self.zamin = np.asarray(header.zamin, float)
        self.zamax = np.asarray(header.zamax, float)
        self.neutral = self.zamin == 0.0
        self.time = header.time
        self.run_label = run_label
        self.texts = Texts(species)
        mapper = None
        if mesh.structured:
            from ..files.structured_state import StructuredMap
            mapper = StructuredMap(mesh.imapCv, mesh.imapFcx, mesh.imapFcy,
                                   mesh.nCv, mesh.nFc, self.ns)
        self.plasma = Plasma(folder, mesh.nCv, mesh.nFc, self.ns, mapper)
        self.BoRiS = b2mn.get_real("b2news_BoRiS", 0.0)
        from .matrix import LABELS
        self.labels = LABELS

    @property
    def geo(self):
        return metric(self.mesh)

    def need(self, name):
        """StackError when the run has no record name (in neither file and
        not computed here): said, where b2pl.exe takes it as zero."""
        if name in state.QUANTITIES or self.plasma.has(name):
            return None
        from .stack import StackError
        raise StackError(self.plasma.why_absent(name))

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        f = state.QUANTITIES.get(name)
        if f is not None:
            v = f(self)
        else:
            v = self.plasma.get(name)
            if v is None:
                raise AttributeError(name)
        self.__dict__[name] = v
        return v

    # ------------------------------------------------------- species
    def ismain(self):
        return self.b2mn.get_int("b2mndr_ismain", 1)

    def ismain0(self):
        """The main neutral species: the last neutral of the main ion's
        element and mass at or below ismain (b2mwti_ismain0 wins)."""
        im = self.ismain()
        found, out = False, 0
        zn, am = np.rint(self.zn), np.rint(self.am)
        for s in range(im, -1, -1):
            if self.neutral[s] and zn[s] == zn[im] and am[s] == am[im]:
                out, found = s, True
                break
        if not found and im != 1:
            out = im
        return self.b2mn.get_int("b2mwti_ismain0", out)


# ------------------------------------------------------------ the rates
class Rates:
    """The rate table of b2frates (b2rurc): the log of each coefficient
    on a log(te), log(ne) grid, per species; the switch of the
    recombination fix and the highest charge it applies to."""

    TABLES = ("sa", "ra", "qa", "qr", "rd", "br", "za", "z2", "pt", "pi")

    def __init__(self, path):
        f = CfFile(path)
        self.version = f.version
        nt, nn, ns = (int(v) for v in f.get("rtnt,rtnn,rtns"))
        self.nt, self.nn, self.ns = nt, nn, ns
        self.fix_recomb, self.zmax_recomb = 0, 1
        if self.version >= "03.000.007":
            fz = f.get("fix_recomb,zmax_recomb")
            if fz is not None:
                self.fix_recomb, self.zmax_recomb = (int(v) for v in fz)
        self.lt = f.get("rtlt")
        self.ln = f.get("rtln")
        shape = (ns, nn + 1, nt + 1)
        self.table = {}
        v = self.version
        since = dict(qr="03.002.000", rd="01.001.016", br="01.001.019",
                     za="01.001.024", z2="01.001.024", pt="01.001.024",
                     pi="01.001.024")
        for k in self.TABLES:
            if v < since.get(k, ""):
                if k in ("za", "z2", "pt", "pi"):
                    raise ValueError("b2frates %s: rate tables before "
                                     "01.001.024" % v)
                a = None                     # ln(0): no such rate
            elif k == "qr":
                a = f.get("rtlqa_ra")
                if a is None or not a.any():
                    a = f.get("rtlqr")
            else:
                a = f.get("rtl" + k)
            self.table[k] = np.full((nt + 1, nn + 1, ns), -1.0e30) \
                if a is None else a.reshape(shape).T

    def fit(self, te, ne, names):
        """b2spel: per cell and species the local fit log(rate) = a0 +
        a1*log(te/ev) of each table in names, interpolated bilinearly in
        log(te) and log(ne), a1 trimmed to [-20, 20] (each sum with
        its first product fused, as compiled)."""
        lt, ln = self.lt, self.ln
        rlte = np.maximum(lt[0], np.minimum(lt[self.nt], np.log(te / EV)))
        rlne = np.maximum(ln[0], np.minimum(ln[self.nn], np.log(ne)))
        ite = np.clip(np.searchsorted(lt, rlte, "right") - 1, 0,
                      self.nt - 1)
        ine = np.clip(np.searchsorted(ln, rlne, "right") - 1, 0,
                      self.nn - 1)
        dt = lt[ite + 1] - lt[ite]
        fxte = ((rlte - lt[ite]) / dt)[:, None]
        fxne = ((rlne - ln[ine]) / (ln[ine + 1] - ln[ine]))[:, None]
        out = {}
        for k in names:
            t = self.table[k]
            t0 = fma(1.0 - fxne, t[ite, ine], fxne * t[ite, ine + 1])
            t1 = fma(1.0 - fxne, t[ite + 1, ine], fxne * t[ite + 1, ine + 1])
            a1 = np.maximum(-20.0, np.minimum(20.0, (t1 - t0) / dt[:, None]))
            a0 = fma(-a1, rlte[:, None], fma(1.0 - fxte, t0, fxte * t1))
            out[k] = (a0, a1)
        return out


def rates_file(folder):
    return find_path(folder, "b2frates")


def track(folder):
    """The residuals and corrections of the last complete step of
    b2ftrack (empty without one)."""
    p = find_path(folder, "b2ftrack")
    if p is None:
        return {}
    f = CfFile(p)
    n = min(len(f.all(k)) for k in TRACK)
    return {k: f.get(k, n - 1) for k in TRACK} if n else {}
