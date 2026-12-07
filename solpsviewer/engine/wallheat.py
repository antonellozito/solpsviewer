"""The wall heat elements of b2plot (wall_heat_init): the B2.5 wall
elements with their EIRENE surface, its type, the material of the
surface (eirene.input.json, else the first wall along the element's
normal), the plate data, the material properties (read_b2mod_wall) and
the depth points of each plate, the ions that reach each face, the wall
heat options. Made once per run; the wall heat settings (wthset) change
it later, and the wall labels of the materials always show it."""

import math

import numpy as np

from .. import kernels
from ..files import eirene as efiles
from ..files import walldata
from . import plate
from .plate import PlateError
from .run import EV, MP, PI
from .wall import wall

KBOLT = 1.380649e-23
# the material file of an element by the Z of its surface
MATERIAL = {4: "Be", 6: "C", 13: "Al", 22: "Ti", 24: "SS", 26: "SS",
            28: "SS", 29: "Cu", 42: "Mo", 74: "W"}
# the wall heat options: mode 0 steady, 1 the load held for hold s from
# tstart K (0: the backplate temperature), then cool s without load;
# show 0 the temperatures at the end of the load, 1 of the cool-down;
# the IR band lam1 .. lam2 (micrometres); gyro 1: the ions of the tiles
# on their orbits (nsamp orbits per element), 0 on the field lines
OPTIONS = dict(mode=0, show=0, hold=5.0, tstart=300.0, cool=0.0, lam1=3.0,
               lam2=5.0, gyro=1, nsamp=16384)
NDEPTH = 41                     # depth points of a plate


def fort44(r):
    """The run's fort.44 (balances.fort44.Fort44), None without EIRENE."""
    if "_f44" not in r.__dict__:
        f44 = None
        if r.b2mn.get_int("b2mndr_eirene", 0):
            f44 = efiles.fort44(r.folder)
        r.__dict__["_f44"] = f44
    return r.__dict__["_f44"]


def eirene_wall(r):
    """The wall of run r with the EIRENE wall after the B2.5 elements
    (eirene_wall_init), made once; n_ewall 0 without it."""
    w = wall(r)
    if "srf" not in w.__dict__:
        from ..mesh.wall import eirene_wall as extend
        w.srf = np.zeros(w.nbnd, int)
        line = extend(r.mesh, w, fort44(r))
        w.console = [line + "\n"] if line else []
    return w


def along_normals(r1, z1, r2, z2, ez, ea, et, adds):
    """The material of the elements without one (ez 0): that of the
    first wall the normal from the element's middle (to the side of the
    inner cell) meets, an additional surface (adds: [(z, a, t, ends in
    cm)] of the walls among them) or another element with a material.
    Gives (nray, nnone): the elements that got one, those left without."""
    k = kernels.load("wall")
    if k is not None and len(r1):
        za = np.array([int(z) for z, a, t, p in adds], np.int32)
        pa = np.array([[a, t] + [float(x) for x in p[:4]]
                       for z, a, t, p in adds], float).reshape(-1, 6)
        ezo, eao, eto, nray, nnone = k.wall_normals(
            r1, z1, r2, z2, np.asarray(ez, np.int32), ea, et, za, pa.T)
        ez[:], ea[:], et[:] = ezo, eao, eto
        return int(nray), int(nnone)
    own = ez.copy()
    ea0, et0 = ea.copy(), et.copy()
    nb = len(r1)
    nray = nnone = 0
    for ib in range(nb):
        if own[ib] > 0:
            continue
        el = np.sqrt((r2[ib] - r1[ib]) ** 2 + (z2[ib] - z1[ib]) ** 2)
        if el <= 0.0:
            nnone += 1
            continue
        xm, ym = 0.5 * (r1[ib] + r2[ib]), 0.5 * (z1[ib] + z2[ib])
        ux, uy = -(z2[ib] - z1[ib]) / el, (r2[ib] - r1[ib]) / el
        best, got = np.inf, None
        for z, a, t, p in adds:
            hit, s = _ray(xm, ym, ux, uy, 0.01 * p[0], 0.01 * p[1],
                          0.01 * p[2], 0.01 * p[3])
            if hit and s < best:
                best, got = s, (z, a, t)
        for k in range(nb):
            if own[k] <= 0 or k == ib:
                continue
            hit, s = _ray(xm, ym, ux, uy, r1[k], z1[k], r2[k], z2[k])
            if hit and s < best:
                best, got = s, (own[k], ea0[k], et0[k])
        if got is not None:
            ez[ib], ea[ib], et[ib] = got
            nray += 1
        else:
            nnone += 1
    return nray, nnone


def _ray(x, y, ux, uy, ax, ay, bx, by):
    """(hit, t): the ray (x, y) + t (ux, uy), t > 1e-6, meets the segment
    a-b."""
    dx, dy = bx - ax, by - ay
    den = ux * dy - uy * dx
    if abs(den) <= 1.0e-14:
        return False, 0.0
    t = ((ax - x) * dy - (ay - y) * dx) / den
    s = ((ax - x) * uy - (ay - y) * ux) / den
    return (t > 1.0e-6 and 0.0 <= s <= 1.0), t


def _is_wall(s):
    return (s.iliin > 0 or max(s.tr) > 0.0) and min(s.tr) < 1.0


class Elements:
    """The wall heat elements of a run (wall_heat_init)."""

    def __init__(self, r):
        w = eirene_wall(r)
        n = w.nbnd
        self.n = n
        self.face = w.imapfc.copy()
        f44 = fort44(r)
        nl = f44.nlim if f44 is not None else 0
        self.srf = np.zeros(n, int)
        if w.n_ewall > 0:
            self.srf[:] = w.srf[:n]
        self.kind = np.ones(n, int)
        if f44 is not None and f44.has("isrftype"):
            types = f44.block("isrftype").astype(int)
            ok = (self.srf > 0) & (self.srf <= len(types))
            self.kind[ok] = types[self.srf[ok] - 1]
        ez, ea, et = np.zeros(n, int), np.zeros(n), np.zeros(n)
        surf = efiles.surfaces(r.folder, EV, KBOLT)
        if surf is not None:
            std, add = surf
            for e in range(n):
                k = self.srf[e]
                s = None
                if nl < k <= nl + len(std):
                    s = std[k - nl - 1]
                elif 1 <= k <= min(nl, len(add)):
                    s = add[k - 1]
                if s is not None and _is_wall(s):
                    ez[e], ea[e], et[e] = s.z, s.a, s.t
            adds = [(s.z, s.a, s.t, s.p) for s in add
                    if _is_wall(s) and s.z > 0]
            along_normals(w.r1[:n], w.z1[:n], w.r2[:n], w.z2[:n], ez, ea,
                          et, adds)
        thick = r.b2mn.get_real("b2stbr_plate_thick", 0.0)
        if thick <= 0.0:
            thick = 0.01
        self.surface = [MATERIAL.get(int(z), "") for z in ez]
        self.bulk = list(self.surface)
        self.coating = np.zeros(n)
        self.thickness = np.full(n, thick)
        self.tback = np.full(n, 300.0)
        self.inertial = np.ones(n, bool)
        self.conductance = np.full(n, -1.0)
        self.cls = np.array([1 if b else 0 for b in self.bulk])
        self.sectors = np.zeros(n, int)
        self.tilt = np.zeros(n)
        self.gap = np.zeros(n)
        self.opts = dict(OPTIONS)
        self.load = None                # the loads, engine.wallheatwords
        self.result = None              # the temperatures for the options
        self.face_ions(r)
        self.materials(r)

    def face_ions(self, r):
        """The ions at each face: the charged species of the largest
        particle flux through it, its mass and charge, the ion
        temperature there (eV)."""
        n = self.n
        self.ti, self.am, self.zi = np.zeros(n), np.zeros(n), np.zeros(n)
        me = r.mesh
        for e in range(n):
            f = self.face[e] - 1
            c1, c2 = me.fcCv[f, 0], me.fcCv[f, 1]
            if min(c1, c2) < 1:
                continue
            h1, h2 = me.fcHc[f, 0], me.fcHc[f, 1]
            self.ti[e] = (r.ti[c1 - 1] * h2 + r.ti[c2 - 1] * h1) / (h1 + h2) \
                / EV
            best, fbest = -1, -1.0
            for s in range(r.ns):
                if r.neutral[s]:
                    continue
                v = abs(r.fna[f, 0, s] + r.fna[f, 1, s])
                if v > fbest:
                    best, fbest = s, v
            if best < 0:
                continue
            self.am[e] = r.am[best]
            self.zi[e] = (r.rza[c1 - 1, best] * h2 + r.rza[c2 - 1, best] *
                          h1) / (h1 + h2)

    def materials(self, r):
        """The material data of the elements and the depth points of
        their plates (wall_heat_materials)."""
        self.read_materials(r.folder)
        linlog = r.b2mn.get_int("heatdiff1D_linlog", 1)
        ratio = r.b2mn.get_real("heatdiff1D_ratio", 100.0) if linlog == 2 \
            else 100.0
        self.x = np.array([plate.depth_grid(t, NDEPTH, linlog, ratio)
                           for t in self.thickness])

    def params(self, r):
        """The plate parameters (n, plate.NPM) of the elements, zero for
        those without a material."""
        evap = r.b2mn.get_real("b2stbr_therm_evap", 0.0)
        if not 0.0 <= evap <= 1.0:
            raise PlateError("faulty parameter therm_evap")
        atm = walldata.incatm(r.folder) if evap != 0.0 else {}
        pm = np.zeros((self.n, plate.NPM))
        for e in range(self.n):
            if self.cls[e] != 1:
                continue
            b, s = self.bulk_props[e], self.surf_props[e]
            if b is None or s is None:
                raise PlateError("wall heat: no material data for %s"
                                 % self.bulk[e])
            unit = b["temp_unit"].strip()[:1]
            if unit not in ("K", "C"):
                raise PlateError("Unrecognized temperature units (bulk "
                                 "Kappa) !")
            p = pm[e]
            p[plate.KAPPA:plate.KAPPA + 5] = [b["Kappa_A%d" % k]
                                              for k in range(1, 6)]
            p[plate.KPERP:plate.KPERP + 5] = [b["Kappa_perp_A%d" % k]
                                              for k in range(1, 6)]
            p[plate.CP:plate.CP + 4] = [b["Cp_B%d" % k] for k in range(1, 5)]
            p[plate.FORMAT] = b["format"]
            p[plate.CELSIUS] = unit == "C"
            p[plate.RHO] = b["target_density"]
            p[plate.EMIS] = s["blackbody_emiss"]
            p[plate.RADC] = p[plate.EMIS] * plate.SB
            p[plate.TBACK] = self.tback[e]
            p[plate.CONTACT] = self.conductance[e] if \
                self.conductance[e] >= 0.0 else (
                    plate.INERTIAL if self.inertial[e] else plate.ACTIVE)
            p[plate.TVAP] = s["vapor_temp"]
            p[plate.VAPA] = s["vapprs_A"]
            p[plate.VAPB] = s["vapprs_B"]
            for k in range(r.ns):
                z = int(round(r.zn[k]))
                if not r.neutral[k] or z not in s["z"]:
                    continue
                p[plate.EVAP] += s["stick_coef"] * r.am[k] * MP * \
                    s["heat_sublim"] * evap / math.sqrt(
                        2.0 * PI * atm.get(z, (0.0,))[0] * MP * plate.KBOLT)
        return pm

    def read_materials(self, folder):
        """The surface and bulk properties of each element (dicts of
        files.walldata, None for no material), each file read once."""
        cache = {}

        def get(kind, name):
            if not name:
                return None
            if (kind, name) not in cache:
                f = walldata.surface_properties if kind == "s" else \
                    walldata.bulk_properties
                cache[(kind, name)] = f(folder, name)
            return cache[(kind, name)]
        self.surf_props = [get("s", s) for s in self.surface]
        self.bulk_props = [get("b", b) for b in self.bulk]

    def surface_value(self, key):
        return np.array([p[key] if p else 0.0 for p in self.surf_props])

    def bulk_value(self, key):
        return np.array([p[key] if p else 0.0 for p in self.bulk_props])


def elements(r):
    """The wall heat elements of run r, set up once."""
    if "_wallheat" not in r.__dict__:
        r.__dict__["_wallheat"] = Elements(r)
    return r.__dict__["_wallheat"]
