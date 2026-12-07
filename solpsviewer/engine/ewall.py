"""The EIRENE wall fields of b2plot (eirene_wall_field) on the EIRENE
wall elements (the B2.5 wall elements, the other faces of the resolved
EIRENE surfaces, the additional surfaces; mesh.wall.eirene_wall): the
fluxes EIRENE tallies on its surfaces (fort.44), by resolved segment
where it has them, else the surface total over the surface area. Each
value is the sum over the strata of its value in the stratum times the
recycling coefficient B2.5 scales that stratum with; without the values
of each stratum on the resolved segments (fort.44 before 20261126) the
segments take the total of the run, split over the strata as the
surface total is."""

import numpy as np

from .atomic import lnext
from .recycling import Recycling
from .run import EV
from .wallheat import eirene_wall, fort44

# the fields: (group, number of species) group 1 atoms, 2 molecules,
# 3 one value, 4 atoms, molecules and test ions
GROUP = dict.fromkeys(("wldna", "wldra", "ewlda", "ewldea", "wldpa",
                       "wldspta"), 1)
GROUP.update(dict.fromkeys(("wldnm", "wldrm", "ewldm", "ewldem", "wldpm",
                            "wldsptm"), 2))
GROUP.update(dict.fromkeys(("ewldt", "ewldk", "ewldp", "ewldrp"), 3))
GROUP["wlpump"] = 4
# the resolved fields of the first fort.44 group and of the 20261126 one
RES_A = ("wldna", "wldnm", "ewlda", "ewldm", "ewldea", "ewldem", "ewldt",
         "ewldk", "ewldp", "ewldrp", "wldspta", "wldsptm", "wlpump")
RES_B = ("wldra", "wldrm", "wldpa", "wldpm")
STRATA = 20261126                      # fort.44 with fields by stratum


class EWall:
    """The EIRENE wall data of a run (None for n_ewall 0 by ewall())."""

    def __init__(self, r):
        self.r = r
        self.f44 = f = fort44(r)
        self.wall = eirene_wall(r)
        self.version = _version(r)
        self.nlimi = f.nlim
        self.nsurf = f.nsurf
        self.ns = max(1, f.nstra)
        self.natm, self.nmol, self.nion = f.natm, f.nmol, f.nion
        self.ncl = len(f.block("sarea_res")) if f.has("sarea_res") else 0
        self.strat = self.version >= STRATA and f.has("ewldea(0)")
        self.rec = Recycling(r, self.ns, self.natm, self.nmol, self.nion)
        self.cache = {}
        self.strata = {}

    # ------------------------------------------------------- fort.44 data
    def _block(self, name, shape):
        if name not in self.cache:
            f = self.f44
            v = f.block(name) if f.has(name) else np.zeros(
                int(np.prod(shape)))
            self.cache[name] = v.reshape(shape)
        return self.cache[name]

    def tally(self, name, k, m):
        """(nsurf, m) surface tally of stratum k (ngread: stratum 1 is
        the run's one without strata)."""
        key = "%s(%d)" % (name, k if self.ns > 1 else 0)
        return self._block(key, (m, self.nsurf)).T

    def surface_field(self, name, k, m):
        """(nsurf, m) field of stratum k given surface by surface (the
        20261126 fields by stratum, wlpump)."""
        return self._block(_key(name, k), (self.nsurf, m))

    def resolved(self, name, k, m):
        """(ncl, m) resolved field of stratum k (None: the run's)."""
        return self._block(_key(name, k), (self.ncl, m))

    # ------------------------------------------------------------ species
    def nz(self, key):
        g = GROUP[key]
        return {1: self.natm, 2: self.nmol, 3: 1,
                4: self.natm + self.nmol + self.nion}[g]

    def column_atom(self, g, s, k):
        rec, natm = self.rec, self.natm
        ca = 0
        if g == 1:
            ca = s + 1
        elif g == 2:
            m = rec.lmolscl[s + 1] if s + 1 < len(rec.lmolscl) else 0
            if 1 <= m <= natm:
                ca = m
        elif g == 3:
            m = rec.species_start[k - 1]
            if 0 <= m < len(self.r.zn):
                ca = rec.b2espcr[m]
        else:
            if s < natm:
                ca = s + 1
            elif s < natm + self.nmol:
                m = rec.lmolscl[s - natm + 1]
                if 1 <= m <= natm:
                    ca = m
            else:
                m = rec.lionscl[s - natm - self.nmol + 1]
                if 1 <= m <= natm:
                    ca = m
        return 0 if ca > natm else ca

    def coefficient(self, ia, k):
        rec, r = self.rec, self.r
        if rec.use_recyceir > 0:
            return rec.recyceir[k - 1]
        if ia < 1:
            return 1.0
        nsp = len(r.zn)
        iref = -1
        for j in range(nsp):
            if r.zamin[j] == 0.0:
                continue
            if rec.b2espcr[j] == ia:
                iref = j
                break
        if iref < 0:
            j = rec.eb2atcr[ia] if ia < len(rec.eb2atcr) else -1
            if 0 <= j and j + 1 < nsp and lnext(r, j, j + 1):
                iref = j + 1
        return rec.recyc[iref, k - 1] if iref >= 0 else 1.0

    # -------------------------------------------------------------- values
    def stratum_value(self, key, k):
        """(nsurf, nz) the field on the surfaces in stratum k."""
        if (key, k) not in self.strata:
            self.strata[(key, k)] = self._stratum_value(key, k)
        return self.strata[(key, k)]

    def _stratum_value(self, key, k):
        na, nm = self.natm, self.nmol
        t = self.tally
        if key in ("wldna", "wldra", "wldpa", "wldspta"):
            return t(key, k, na)
        if key in ("wldnm", "wldrm", "wldpm", "wldsptm"):
            return t(key, k, nm)
        if key == "ewlda":
            return t("wldna", k, na) * t("ewlda", k, na) * EV
        if key == "ewldm":
            return t("wldnm", k, nm) * t("ewldm", k, nm) * EV
        if key == "ewldt":
            return t("wldnek", k, 1) + t("wldnep", k, 1)
        if key == "ewldk":
            return t("wldnek", k, 1)
        if key == "ewldp":
            return t("wldnep", k, 1)
        if key == "ewldrp":
            return t("wldpeb", k, 1)
        out = np.zeros((self.nsurf, self.nz(key)))
        if not self.strat:
            return out
        if key == "ewldea":
            return self.surface_field("ewldea", k, na)
        if key == "ewldem":
            return self.surface_field("ewldem", k, nm)
        out[:, :na] = self.surface_field("wlpump(A", k, na)
        out[:, na:na + nm] = self.surface_field("wlpump(M", k, nm)
        out[:, na + nm:] = self.surface_field("wlpump(I", k, self.nion)
        return out

    def particles(self, g, k):
        t = self.tally
        if g == 1:
            return t("wldna", k, self.natm)
        if g == 2:
            return t("wldnm", k, self.nmol)
        a = t("wldna", k, self.natm)
        b = t("wldnm", k, self.nmol)
        out = np.zeros((self.nsurf, 1))
        for i in range(self.nsurf):
            out[i, 0] = _fsum(a[i]) + _fsum(b[i])
        return out

    def face_values(self, key, k):
        """(ncl, nz) the field on the resolved segments in stratum k
        (None: of the run)."""
        na, nm = self.natm, self.nmol
        rz = self.resolved
        if key in ("wldna", "ewlda", "ewldea", "wldra", "wldpa"):
            return rz(key + "_res", k, na)
        if key in ("wldnm", "ewldm", "ewldem", "wldrm", "wldpm"):
            return rz(key + "_res", k, nm)
        if key == "ewldt":
            return rz("ewldt_res", k, 1)
        if key in ("ewldk", "ewldp"):
            mr = rz("ewldmr_res", k, nm)
            s = np.array([_fsum(mr[i]) for i in range(self.ncl)])
            if key == "ewldp":
                return s[:, None]
            return rz("ewldt_res", k, 1) - s[:, None]
        if key == "ewldrp":
            return rz("ewldrp_res", k, 1)
        if key == "wldspta":
            return rz("wldspta_res", k, na) / EV
        if key == "wldsptm":
            return rz("wldsptm_res", k, nm) / EV
        out = np.zeros((self.ncl, self.nz(key)))
        out[:, :na] = rz("wlpump_res(A", k, na)
        out[:, na:na + nm] = rz("wlpump_res(M", k, nm)
        out[:, na + nm:] = rz("wlpump_res(I", k, self.nion)
        return out / EV

    def field(self, key, kk=0):
        """(n_ewall, nz) field key, of stratum kk only (wstrat) or of
        all; the console lines it writes."""
        w, f = self.wall, self.f44
        nz, g = self.nz(key), GROUP[key]
        n = w.n_ewall
        out = np.zeros((n, nz))
        console = []
        ns = self.ns
        if nz <= 0 or kk < 0 or kk > ns:
            return out, console
        if kk > 0 and not self.strat and key in ("ewldea", "ewldem",
                                                 "wlpump"):
            return out, console
        c = np.array([[self.coefficient(self.column_atom(g, s, k), k)
                       for k in range(1, ns + 1)] for s in range(nz)])
        if key in RES_A:
            res = self.ncl > 0
        elif key in RES_B:
            res = self.ncl > 0 and self.strat
        else:
            res = False
        rows = np.flatnonzero(w.res[:n] > 0)
        if res and self.strat:
            for k in range(1, ns + 1):
                if kk > 0 and k != kk:
                    continue
                fv = self.face_values(key, k)
                for e in rows:
                    i = w.res[e]
                    out[e] = out[e] + fv[i - 1] * c[:, k - 1]
        tot = self.face_values(key, None) if res and not self.strat \
            else None
        wl = f.block("wlarea")
        told = []
        for e in range(n):
            i, ix = w.res[e], w.srf[e]
            if res and i > 0:
                if self.strat:
                    continue
                for s in range(nz):
                    split, sh = self.shares(key, g, ix - 1, s)
                    same = bool(np.all(c[s] == c[s, 0]))
                    if kk > 0:
                        out[e, s] = tot[i - 1, s] * c[s, kk - 1] * \
                            sh[kk - 1] if split else 0.0
                    elif split:
                        out[e, s] = tot[i - 1, s] * _fsum(c[s] * sh)
                    elif same:
                        out[e, s] = tot[i - 1, s] * c[s, 0]
                    else:
                        out[e, s] = tot[i - 1, s]
                        told.append(1)
            elif ix > self.nlimi:
                a = wl[ix - 1]
                if a <= 0.0:
                    continue
                for s in range(nz):
                    out[e, s] = self.surface_total(key, ix - 1, s, kk, c,
                                                   told) / a
        for ix in range(min(self.nlimi, len(w.add))):
            e = w.add[ix]
            if e <= 0:
                continue
            a = w.area[e - 1]
            if a <= 0.0:
                continue
            for s in range(nz):
                out[e - 1, s] = out[e - 1, s] + self.surface_total(
                    key, ix, s, kk, c, told) / a
        if told and not self.r.__dict__.get("_ewall_told"):
            self.r.__dict__["_ewall_told"] = True
            console.append(" eirene_wall: %s not scaled by the recycling "
                           "coefficients (no values by stratum, the strata "
                           "have different ones)\n" % key)
        return out, console

    def surface_total(self, key, row, s, ks, c, told):
        if key == "wlpump" and not self.strat:
            na, nm = self.natm, self.nmol
            v = np.concatenate([
                self.surface_field("wlpump(A", None, na)[row],
                self.surface_field("wlpump(M", None, nm)[row],
                self.surface_field("wlpump(I", None, self.nion)[row]])
            if np.all(c[s] == c[s, 0]):
                return v[s] * c[s, 0]
            told.append(1)
            return v[s]
        if ks > 0:
            return self.stratum_value(key, ks)[row, s] * c[s, ks - 1]
        t = 0.0
        for k in range(1, self.ns + 1):
            t = t + self.stratum_value(key, k)[row, s] * c[s, k - 1]
        return t

    def shares(self, key, g, row, s):
        """(split, the share of each stratum) of the surface tally."""
        ns = self.ns
        sh = np.zeros(ns)
        if key in ("ewldea", "ewldem", "wlpump"):
            return False, sh
        for k in range(1, ns + 1):
            sh[k - 1] = self.stratum_value(key, k)[row, s]
        if np.any(sh > 0.0) and np.any(sh < 0.0):
            sh[:] = 0.0
        t = _fsum(sh)
        if t == 0.0:
            for k in range(1, ns + 1):
                sh[k - 1] = self.particles(g, k)[row, s]
            t = _fsum(sh)
        if t == 0.0:
            return False, sh
        return True, sh / t


def _key(name, k):
    """The fort.44 name of field name of stratum k (None: of the run);
    name with an open parenthesis for those named with a letter,
    wlpump(A for wlpump(A) and wlpump(A,k)."""
    if "(" in name and not name.endswith(")"):
        return name + (")" if k is None else ",%d)" % k)
    return name if k is None else "%s(%d)" % (name, k)


def _fsum(v):
    """A sum in order, as the Fortran sum intrinsic adds."""
    t = 0.0
    for x in v:
        t = t + x
    return t


def _version(r):
    from ..files.find import find_file
    import os
    rel = find_file(r.folder, "fort.44")
    with open(os.path.join(r.folder, rel)) as f:
        try:
            return int(f.readline().split()[1])
        except (ValueError, IndexError):
            return 0


def ewall(r):
    """The EIRENE wall of run r, None without one (n_ewall 0)."""
    if "_ewall" not in r.__dict__:
        out = None
        f = fort44(r)
        if f is not None and f.has("wlarea"):
            w = eirene_wall(r)
            if getattr(w, "n_ewall", 0) > 0:
                out = EWall(r)
        r.__dict__["_ewall"] = out
    return r.__dict__["_ewall"]
