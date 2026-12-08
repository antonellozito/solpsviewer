"""The data labels computed from the run's arrays (b2plot's label cases
that do more than copy an array): field and grid quantities, plasma
parameters, face arrays brought to the cells, masks of cells. Each
function gives the values (nCv,) or (nCv, nz) in double precision, in
the order of operations of b2plot."""

import numpy as np

from ..mesh.metric import intcell
from .arith import fma, fpow
from .matrix import NS, Out, formula
from .run import EPS0, ME, MP, MU0, QE
from .stack import StackError


def _cells(r, face, direction):
    m = r.mesh
    return intcell(m, m.intcellP if direction == 0 else m.intcellR, face)


def _per_species(r, f):
    return np.stack([f(s) for s in range(r.ns)], axis=1)


# ------------------------------------------------------------ the field
@formula("pit pitch", 1, "blank", "Pitch")
def _pit(r):
    b = r.mesh.cvBb
    return np.abs(b[:, 0]) / b[:, 3]


@formula("bz btor", 1, "blank", "b_{z} (T) (toroidal)")
def _bz(r):
    return np.copysign(r.mesh.cvBb[:, 2], r.mesh.cvEb[:, 2])


@formula("ffbz", 1, "blank", "Toroidal magnetic flux function (Wb/m)")
def _ffbz(r):
    return np.copysign(r.mesh.cvBb[:, 2], r.mesh.cvEb[:, 2]) * r.mesh.cvX


@formula("psi", 1, "blank", "Poloidal magnetic flux function (Wb)")
def _psi(r):
    m = r.mesh
    owner = np.repeat(np.arange(m.nCv), m.cvVxP[:, 1])
    start = np.repeat(m.cvVxP[:, 0] - 1, m.cvVxP[:, 1])
    pos = start + np.arange(owner.size) - np.repeat(
        np.cumsum(m.cvVxP[:, 1]) - m.cvVxP[:, 1], m.cvVxP[:, 1])
    v = m.vxFpsi[m.cvVx[pos] - 1]
    lo = np.full(m.nCv, np.inf)
    hi = np.full(m.nCv, -np.inf)
    np.minimum.at(lo, owner, v)
    np.maximum.at(hi, owner, v)
    return (lo + hi) / 2.0


@formula("ww", NS, "species", "Toroidal velocity (ww) (m.s^{-1})")
def _ww(r):
    b, eb = r.mesh.cvBb, r.mesh.cvEb

    def one(s):
        w = _cells(r, r.vaecrb[:, 0, s] + r.wadia[:, 0, s], 0)
        return (r.ua[:, s] * b[:, 2] / b[:, 3] - w * b[:, 0] / b[:, 2]) * \
            np.copysign(1.0, eb[:, 2])
    return _per_species(r, one)


@formula("ne2", 1, "blank", "ne2 (m^{-3})")
def _ne2_label(r):
    out = np.zeros(r.mesh.nCv)
    for s in range(r.ns):
        out = out + r.rz2[:, s] * r.na[:, s]
    return out


# ------------------------------------------- face factors to the cells
for _lab, _arr, _desc in (
        ("fle", "fllime", "Electron heat flow flux limit factor"),
        ("fli", "fllimi", "Ion heat flow flux limit factor"),
        ("fluce", "f_luc_ke",
         "Electron heat diffusivity Luciani flux limit factor"),
        ("fluci", "f_luc_ki",
         "Ion heat diffusivity Luciani flux limit factor"),
        ("flucv", "f_luc_et", "Viscosity Luciani flux limit factor"),
        ("flucs", "f_luc_sg",
         "Electric conductivity Luciani flux limit factor"),
        ("fluca", "f_luc_al", "Thermo-electric Luciani flux limit factor"),
        ("flke", "fllim_ke",
         "Electron heat diffusivity classical flux limit factor"),
        ("flki", "fllim_ki",
         "Ion heat diffusivity classical flux limit factor"),
        ("flal", "fllim_al", "Thermo-electric classical flux limit factor")):
    formula(_lab, 1, "blank", _desc)(
        lambda r, a=_arr: _cells(r, getattr(r, a), 0))


@formula("flalc", 1, "blank", "Thermo-electric coefficient limit factor")
def _flalc(r):
    """A cell array (b2pl.exe interpolated it as a face array, reading
    past its end)."""
    return r.fllim_al_c


@formula("flvisc", NS, "species", "Viscosity flux limit factor")
def _flvisc(r):
    return _per_species(r, lambda s: _cells(r, r.fllimvisc[:, s], 0))


@formula("ceqp", 1, "blank", "ceqp")
def _ceqp(r):
    return r.ceqp


for _lab, _arr, _d, _dir, _desc in (
        ("ud", "uadia", None, 0,
         "pol comp of the drift velocity [uadia.x] (m.s^{-1})"),
        ("vd", "uadia", None, 1,
         "rad comp of the drift velocity [uadia.y] (m.s^{-1})"),
        ("wadia.x", "wadia", None, 0, "pol comp of the total ion "
         "diamagnetic velocity [wadia.x] (m.s^{-1})"),
        ("wadia.y", "wadia", None, 1, "rad comp of the total ion "
         "diamagnetic velocity [wadia.y] (m.s^{-1})"),
        ("vexb.x", "vaecrb", None, 0,
         "pol comp of the ion E\\mU\\dB velocity [vaecrb.x] (m.s^{-1})"),
        ("vexb.y", "vaecrb", None, 1,
         "rad comp of the ion E\\mU\\dB velocity [vaecrb.y] (m.s^{-1})"),
        ("vadia.x", "uadia", "vaecrb", 0, "pol comp of the divergent part "
         "of the ion diamagnetic velocity [vadia.x] (m.s^{-1})"),
        ("vadia.y", "uadia", "vaecrb", 1, "rad comp of the divergent part "
         "of the ion diamagnetic velocity [vadia.y] (m.s^{-1})")):
    formula(_lab, NS, "species", _desc)(
        lambda r, a=_arr, d=_d, k=_dir: _per_species(r, lambda s: _cells(
            r, getattr(r, a)[:, k, s] - (getattr(r, d)[:, k, s] if d else
                                         0.0), k)))

for _lab, _arr, _dir, _desc in (
        ("vedia.x", "vedia", 0, "pol comp of the divergent part of the "
         "electron diamagnetic velocity [vedia.x] (m.s^{-1})"),
        ("vedia.y", "vedia", 1, "rad comp of the divergent part of the "
         "electron diamagnetic velocity [vedia.y] (m.s^{-1})"),
        ("wedia.x", "wedia", 0, "pol comp of the total electron "
         "diamagnetic velocity [wedia.x] (m.s^{-1})"),
        ("wedia.y", "wedia", 1, "rad comp of the total electron "
         "diamagnetic velocity [wedia.y] (m.s^{-1})"),
        ("veexb.x", "veecrb", 0, "pol comp of the electron E\\mU\\dB "
         "velocity [veecrb.x] (m.s^{-1})"),
        ("veexb.y", "veecrb", 1, "rad comp of the electron E\\mU\\dB "
         "velocity [veecrb.y] (m.s^{-1})")):
    formula(_lab, 1, "blank", _desc)(
        lambda r, a=_arr, k=_dir: _cells(r, getattr(r, a)[:, k], k))


# --------------------------------------------------------- cell sizes
def _faces_across(m, keep, value):
    """Per cell: sum and count of value over its faces where keep."""
    from ..mesh.metric import lists, summed
    owner, pos = lists(m.cvFcP)
    fc = m.cvFc[pos] - 1
    k = keep[fc]
    return (summed(owner[k], value[fc][k], m.nCv),
            np.bincount(owner[k], minlength=m.nCv))


def _radial_faces(m):
    v1, v2 = m.fcVx[:, 0] - 1, m.fcVx[:, 1] - 1
    f1, f2 = m.vxFs[v1], m.vxFs[v2]
    return (f1 != 0) & (f2 != 0) & (f1 != f2)


@formula("hy", 1, "blank", "hy (m)")
def _hy(r):
    m = r.mesh
    s, i = _faces_across(m, _radial_faces(m), m.fcHt)
    return np.where(i > 0, s / np.maximum(i, 1), s)


@formula("qc", 1, "blank", "qc")
def _qc(r):
    m = r.mesh
    s, i = _faces_across(m, _radial_faces(m), m.fcQgam[:, 0])
    return np.where(i > 0, s / np.maximum(i, 1), s)


@formula("hy1", 1, "blank", "hy1 (m) (hy corrected)")
def _hy1(r):
    """The corrected poloidal width (b2pl.exe pushed it, then pushed its
    work array over it)."""
    return r.geo.cvHy


@formula("sx", 1, "blank", "sx (m^{2})")
def _sx(r):
    m = r.mesh
    a = m.cvFt[m.fcCv[:, 0] - 1]
    b = m.cvFt[m.fcCv[:, 1] - 1]
    s, _ = _faces_across(m, (a == b) & (a != 0) & (b != 0), m.fcHt)
    s[:m.nCi] = 0.5 * s[:m.nCi]
    return s * r.geo.cvHz


@formula("sxperp", 1, "blank", "sxperp (m^{2})")
def _sxperp(r):
    return r.geo.cvHy * r.geo.cvHz


@formula("sy", 1, "blank", "sy (m^{2})")
def _sy(r):
    return r.mesh.cvHx * r.geo.cvHz


@formula("cr", 1, "blank", "CR (m)")
def _cr(r):
    return r.mesh.cvX


@formula("cz", 1, "blank", "CZ (m)")
def _cz(r):
    return r.mesh.cvY


# --------------------------------------------------- plasma parameters
@formula("mach", 1, "blank", "Mach number")
def _mach(r):
    vth = np.zeros(r.mesh.nCv)
    vel = np.zeros(r.mesh.nCv)
    for s in range(r.ns):
        if r.neutral[s]:
            continue
        vth = vth + r.na[:, s] * (r.rza[:, s] * r.te + r.ti) / (
            r.am[s] * (r.ni[:, 1] + 0.0) * MP)
        vel = vel + r.ua[:, s] * r.rza[:, s] * r.na[:, s] / r.ne
    return vel / np.sqrt(vth)


@formula("mach4", 1, "blank", "Mach number (SOLPS4.0)")
def _mach4(r):
    n = r.mesh.nCv
    mass, vel, press = np.zeros(n), np.zeros(n), np.zeros(n)
    for s in range(r.ns):
        if not r.neutral[s]:
            mass = mass + r.am[s] * MP * r.na[:, s]
            vel = vel + r.rza[:, s] * r.na[:, s] * r.ua[:, s]
            press = press + r.na[:, s] * r.ti
    press = press + r.ne * r.te
    return vel / (np.sqrt(press / mass) * r.ne)


def _hydrogenic_neutral(r, s):
    return r.neutral[s] and np.rint(r.zn[s]) == 1


@formula("mch2", NS, "species", "Normalised parallel velocity")
def _mch2(r):
    return _per_species(r, lambda s: r.ua[:, s] / fpow(
        (r.tn if _hydrogenic_neutral(r, s) else r.ti) / (MP * r.am[s]),
        0.5))


@formula("mi", NS, "species", "Ion mass (kg)")
def _mi(r):
    return np.tile(r.am * MP, (r.mesh.nCv, 1))


@formula("zn", NS, "species", "Nuclear charge (e)")
def _zn(r):
    return np.tile(r.zn, (r.mesh.nCv, 1))


@formula("p*", 1, "blank", "Dynamic plasma pressure (Pa)")
def _pstar(r):
    n = r.mesh.nCv
    mass, vel = np.zeros(n), np.zeros(n)
    for s in range(r.ns):
        if r.neutral[s]:
            continue
        mass = mass + MP * r.am[s] * r.na[:, s]
        vel = vel + r.rza[:, s] * r.na[:, s] * r.ua[:, s]
    mach = vel / (np.sqrt(r.pz / mass) * r.ne)
    return r.pz * (1.0 + mach ** 2)


@formula("wpe", 1, "blank", "\\Gx\\R_{pe} (rad/s)")
def _wpe(r):
    return np.sqrt(r.ne * QE ** 2 / ME / EPS0)


@formula("wpi", NS, "species", "\\Gx\\R_{pi} (rad/s)")
def _wpi(r):
    return _per_species(r, lambda s: np.zeros(r.mesh.nCv) if r.neutral[s]
                        else np.sqrt(r.na[:, s] * (r.rza[:, s] * QE) ** 2 /
                                     (EPS0 * r.am[s] * MP)))


@formula("ldebye", 1, "blank", "Debye length (m)")
def _ldebye(r):
    return np.sqrt(EPS0 * r.te / (r.ne * QE ** 2))


@formula("betae", 1, "blank", "Electron plasma beta")
def _betae(r):
    return 2.0 * MU0 * r.ne * r.te / r.mesh.cvBb[:, 3] ** 2


@formula("beta", 1, "blank", "Plasma beta")
def _beta(r):
    return 2.0 * MU0 * r.pz / r.mesh.cvBb[:, 3] ** 2


@formula("wce", 1, "blank", "\\Gx\\R_{ce} (rad/s)")
def _wce(r):
    return QE * r.mesh.cvBb[:, 3] / ME


@formula("wci", NS, "species", "\\Gx\\R_{ci} (rad/s)")
def _wci(r):
    return _per_species(r, lambda s: r.rza[:, s] * QE * r.mesh.cvBb[:, 3] /
                        MP / r.am[s])


@formula("vthe", 1, "blank", "v_{th,e} (m/s)")
def _vthe(r):
    return np.sqrt(r.te / ME)


@formula("vthi", NS, "species", "v_{th,i} (m/s)")
def _vthi(r):
    return _per_species(r, lambda s: np.sqrt(
        (r.tn if _hydrogenic_neutral(r, s) else r.ti) / MP / r.am[s]))


@formula("valfven", NS, "species", "v_{Alfven} (m/s)")
def _valfven(r):
    return _per_species(r, lambda s: np.zeros(r.mesh.nCv) if r.neutral[s]
                        else r.mesh.cvBb[:, 3] / np.sqrt(
                            MU0 * r.na[:, s] * r.am[s] * MP))


@formula("smth", NS, "species", "Thermal force (N)")
def _smth(r):
    return r.smpr + r.smpt


@formula("pot*", NS, "species", "Ionisation energy (eV) [shifted down one]")
def _potstar(r):
    out = np.zeros((r.mesh.nCv, r.ns))
    out[:, :r.ns - 1] = r.rpi[:, 1:]
    return out


@formula("dp", NS, "species", "D_{pa} (m^{2}.s^{-1})")
def _dp(r):
    return _per_species(r, lambda s: r.dpa0[:, s] * r.tn
                        if _hydrogenic_neutral(r, s) else
                        r.dpa0[:, s] * (r.rza[:, s] * r.te + r.ti))


@formula("kye", 1, "blank", "\\Gv\\R_{e} (m^{2}.s^{-1})")
def _kye(r):
    return r.hce0 / r.ne


@formula("kyi", NS, "species", "\\Gv\\R_{i} (m^{2}.s^{-1})")
def _kyi(r):
    return r.hcib / r.na


@formula("kyi0", 1, "blank", "\\Gv\\R_{i}^{0} (m^{2}.s^{-1})")
def _kyi0(r):
    return r.hci0 / r.ni[:, 0]


@formula("vlax", NS, "species", "Poloidal pinch velocity (m.s^{-1})")
def _vlax(r):
    return r.vla0[:, 0, :]


@formula("vlay", NS, "species", "Radial pinch velocity (m.s^{-1})")
def _vlay(r):
    return r.vla0[:, 1, :]


@formula("visc", NS, "species", "Viscosity (m.kg^{-1}.s^{-1})")
def _visc(r):
    return _per_species(r, lambda s: r.vsa0[:, s] / (MP * r.am[s] *
                                                     r.na[:, s]))


@formula("sig", 1, "blank", "Anomalous conductivity (mho.m^{-1})")
def _sig(r):
    return r.sig0 / (QE * r.ne)


@formula("alf", 1, "blank", "Thermo-electric coefficient (mho.m^{-1})")
def _alf(r):
    return r.alf0 / (r.ne * np.sqrt(QE / r.te))


@formula("dkt", 1, "blank",
         "E\\mU\\dB turbulent energy diffusivity (m^{2}.s^{-1})")
def _dkt(r):
    return r.dkt0


@formula("dzt", 1, "blank",
         "E\\mU\\dB turbulent enstrophy diffusivity (m^{2}.s^{-1})")
def _dzt(r):
    return r.dzt0


# --------------------------------------------------------- masks
def _top(m):
    """The integer on top of the stack (bad_args: one is needed)."""
    if not m.ints:
        raise StackError("Insufficient data on integer stack")
    return m.ints[-1]


def _classical(r):
    if r.mesh.isClassicalGrid != 1:
        raise StackError("Option only available for classical grids")
    from ..mesh.derive import reverse_classical
    if "_cvix" not in r.__dict__:
        r.__dict__["_cvix"] = reverse_classical(r.mesh)["cv"]
    return r.__dict__["_cvix"]


def _mask(name, test, axis):
    def f(r, m):
        k = _top(m)
        idx = _classical(r)[axis]
        out = test(idx, k).astype(float)
        m.ints.pop()
        return out
    formula(name, 1, "blank", name, stack=True)(f)


for _ax, _p in ((0, "ix"), (1, "iy")):
    _mask(_p + "lt", lambda i, k: (i < k) & (i != -2), _ax)
    _mask(_p + "le", lambda i, k: (i <= k) & (i != -2), _ax)
    _mask(_p + "eq", lambda i, k: i == k, _ax)
    _mask(_p + "ne", lambda i, k: i != k, _ax)
    _mask(_p + "ge", lambda i, k: i >= k, _ax)
    _mask(_p + "gt", lambda i, k: i > k, _ax)


def _cell_mask(name, test):
    def f(r, m):
        k = _top(m)
        ic = np.arange(1, r.mesh.nCv + 1)
        out = test(ic, k).astype(float)
        m.ints.pop()
        return out
    formula(name, 1, "blank", name, stack=True)(f)


_cell_mask("iclt", lambda i, k: i < k)
_cell_mask("icle", lambda i, k: i <= k)
_cell_mask("iceq", lambda i, k: i == k)
_cell_mask("icne", lambda i, k: i != k)
_cell_mask("icge", lambda i, k: i >= k)
_cell_mask("icgt", lambda i, k: i > k)


def _species_mask(name, test):
    def f(r, m):
        k = _top(m)
        out = np.tile(test(np.arange(r.ns), k).astype(float),
                      (r.mesh.nCv, 1))
        m.ints.pop()
        return out
    formula(name, NS, "species", name, stack=True)(f)


_species_mask("islt", lambda i, k: i < k)
_species_mask("isle", lambda i, k: i <= k)
_species_mask("iseq", lambda i, k: i == k)
_species_mask("isne", lambda i, k: i != k)
_species_mask("isge", lambda i, k: i >= k)
_species_mask("isgt", lambda i, k: i > k)


@formula("ifeq", 1, "blank", "ifeq", stack=True)
def _ifeq(r, m):
    k = _top(m)
    me = r.mesh
    out = np.zeros(me.nCv)
    if 1 <= k <= me.nFc:
        out[me.fcCv[k - 1] - 1] = 1.0
    m.ints.pop()
    return out


@formula("iveq", 1, "blank", "iveq", stack=True)
def _iveq(r, m):
    k = _top(m)
    me = r.mesh
    out = np.zeros(me.nCv)
    if 1 <= k <= me.nVx:
        a, n = me.vxCvP[k - 1]
        out[me.vxCv[a - 1:a - 1 + n] - 1] = 1.0
    m.ints.pop()
    return out


@formula("fteq", 1, "blank", "fteq", stack=True)
def _fteq(r, m):
    k = _top(m)
    me = r.mesh
    out = np.zeros(me.nCv)
    if 1 <= k <= me.nFt:
        a, n = me.ftCvP[k - 1]
        out[me.ftCv[a - 1:a - 1 + n] - 1] = 1.0
    m.ints.pop()
    return out


@formula("nreg", 1, "blank", "Volume region index", stack=True)
def _nreg(r, m):
    k = _top(m)
    reg = r.mesh.cvReg
    if k == 0:
        out = reg.astype(float)
    elif k > 0:
        out = (reg == k).astype(float)
    else:
        out = (reg != -k).astype(float)
    m.ints.pop()
    return out


def _face_cells(me, keep, value):
    out = np.zeros(me.nCv)
    f = np.nonzero(keep)[0]
    out[me.fcCv[f, 0] - 1] = value[f]
    out[me.fcCv[f, 1] - 1] = value[f]
    return out


@formula("freg", 1, "blank", "Face region index", stack=True)
def _freg(r, m):
    k = _top(m)
    me = r.mesh
    reg = me.fcReg
    if k == 0:
        out = _face_cells(me, reg != 0, reg.astype(float))
    elif k > 0:
        out = _face_cells(me, reg == k, np.ones(me.nFc))
    else:
        out = np.zeros(me.nCv)
    m.ints.pop()
    return out


@formula("clbl", 1, "blank", "Cell label", stack=True)
def _clbl(r, m):
    k = _top(m)
    lbl = r.mesh.cvLbl
    out = np.where(lbl != 0, lbl, 0).astype(float) if k == 0 else \
        (lbl == k).astype(float)
    m.ints.pop()
    return out


@formula("flbl", 1, "blank", "Face label", stack=True)
def _flbl(r, m):
    k = _top(m)
    me = r.mesh
    lbl = me.fcLbl
    out = _face_cells(me, lbl != 0, lbl.astype(float)) if k == 0 else \
        _face_cells(me, lbl == k, np.ones(me.nFc))
    m.ints.pop()
    return out


@formula("tlbl", 1, "blank", "Flux tube label", stack=True)
def _tlbl(r, m):
    k = _top(m)
    me = r.mesh
    out = np.zeros(me.nCv)
    for t in range(me.nFt):
        if (k == 0 and me.ftLbl[t] != 0) or (k != 0 and me.ftLbl[t] == k):
            a, n = me.ftCvP[t]
            c = me.ftCv[a - 1:a - 1 + n] - 1
            out[c] = me.cvLbl[c] if k == 0 else 1.0
    m.ints.pop()
    return out


@formula("rlcl", 1, "blank", "Real cells")
def _rlcl(r):
    out = np.zeros(r.mesh.nCv)
    out[:r.mesh.nCi] = 1.0
    return out


@formula("gdcl", 1, "blank", "Guard cells")
def _gdcl(r):
    out = np.ones(r.mesh.nCv)
    out[:r.mesh.nCi] = 0.0
    return out


@formula("bdcl", 1, "blank", "Boundary cells")
def _bdcl(r):
    me = r.mesh
    out = np.zeros(me.nCv)
    g = np.arange(me.nCi, me.nCv)
    fc = me.cvFc[me.cvFcP[g, 0] - 1] - 1
    out[np.minimum(me.fcCv[fc, 0], me.fcCv[fc, 1]) - 1] = 1.0
    return out


def _index(name, desc, f):
    formula(name, 1, "blank", desc)(f)


_index("ix", "ix (normalised)", lambda r: (_classical(r)[0] + 1.0) /
       (r.mesh.nx + 1.0))
_index("iy", "iy (normalised)", lambda r: (_classical(r)[1] + 1.0) /
       (r.mesh.ny + 1.0))
_index("iix", "ix", lambda r: _classical(r)[0].astype(float))
_index("iiy", "iy", lambda r: _classical(r)[1].astype(float))
_index("ic", "ic", lambda r: np.arange(1.0, r.mesh.nCv + 1.0))


@formula("ift", 1, "blank", "Flux tube number")
def _ift(r):
    me = r.mesh
    out = np.zeros(me.nCv)
    for t in range(me.nFt):
        a, n = me.ftCvP[t]
        out[me.ftCv[a - 1:a - 1 + n] - 1] = t + 1.0
    return out


# ------------------------------------------------- sources by option
class _Nothing(Exception):
    """b2plot returned before pushing (a console line says why)."""


def _option(m, top):
    """b2plot's optional selector: the popped integer (None without
    one); out of 0..top: a console line and nothing pushed."""
    if not m.ints:
        return None
    k = m.ints.pop()
    if not 0 <= k <= top:
        m.console.append(" selected value of %12d  out of range 0..%d\n"
                         % (k, top))
        raise _Nothing
    return k


def _source(label, array, total, parts, nz, texts, linear):
    """A source label: the linearised source at the plasma state, or with
    an integer on the stack one coefficient (descriptions in parts)."""
    def f(r, m):
        try:
            k = _option(m, len(parts) - 1)
        except _Nothing:
            return None
        a = getattr(r, array)
        if k is not None:
            return Out(a[:, k] if a.ndim == 2 else a[:, k, :],
                       desc=parts[k])
        return Out(linear(r, a), desc=total)
    formula(label, nz, texts, parts[0], stack=True)(f)


def _momentum(r, a):
    ua, ro = r.ua, r.ro
    return fma(ro * a[:, 3, :], ua, fma(ro, a[:, 2, :], fma(ua, a[:, 1, :],
                                                            a[:, 0, :])))


def _heat(t, n):
    def f(r, a):
        x, d = getattr(r, t), n(r)
        return fma(d * a[:, 3], x, fma(d, a[:, 2], fma(x, a[:, 1],
                                                       a[:, 0])))
    return f


_MOMENTUM = ("constant part (N)", "ua part (kg.s^{-1})",
             "mass density part (m^{4}.s^{-2})",
             "momentum density part (m^{3}.s^{-1})")
_HEAT = ("constant part (W)", "temperature part (s^{-1})",
         "density part (W.m^{3})", "energy density part (m^{3}.s^{-1})")
_TURB = "E\\mU\\dB turbulent "

_source("sna", "sna", "Total particle source (#.s^{-1})",
        ("Particle source, constant part (#.s^{-1})",
         "Particle source, variable part (m^{3}.s^{-1})"), NS, "species",
        lambda r, a: fma(r.na, a[:, 1, :], a[:, 0, :]))
_source("sne", "sne", "Total electron particle source (e.s^{-1})",
        ("Electron particle source, constant part (e.s^{-1})",
         "Electron particle source, variable part (m^{3}.s^{-1})"), 1,
        "blank", lambda r, a: fma(r.ne, a[:, 1], a[:, 0]))
for _lab, _arr, _total, _head in (
        ("smo", "smo", "Total parallel momentum source (N)",
         "Parallel momentum source"),
        ("smq", "smq",
         "Total smq (momentum sources from atomic physics) (N)", "smq"),
        ("smaf", "b2npmo_smaf", "Total smaf (extended friction term) (N)",
         "Friction term"),
        ("smag", "b2npmo_smag", "Total smag (pressure gradient term) (N)",
         "Pressure gradient term"),
        ("smav", "b2npmo_smav",
         "Total smav (additional viscosity term) (N)",
         "Additional viscosity term")):
    _source(_lab, _arr, _total, tuple("%s, %s" % (_head, p)
                                      for p in _MOMENTUM), NS, "species",
            _momentum)
for _lab, _t, _n, _total, _head, _parts in (
        ("she", "te", lambda r: r.ne, "Total electron heat source (W)",
         "Electron heat source", _HEAT),
        ("shi", "ti", lambda r: r.ni[:, 0], "Total ion heat source (W)",
         "Ion heat source", _HEAT),
        ("shn", "tn", lambda r: r.nn, "Total fluid neutral heat source (W)",
         "Fluid neutral heat source", _HEAT),
        ("sch", "po", lambda r: r.ne, "Total charge source (A)",
         "Charge source", ("constant part (A)", "potential part (S)",
                           "density part (A.m^{3})",
                           "potential*density part (S.m^{3})")),
        ("skt", "kt", lambda r: r.ni[:, 1],
         "Total " + _TURB + "energy source (W)", _TURB + "energy source",
         ("constant part (W)", "energy part (s^{-1})",
          "density part (W.m^{3})", "energy*density part (m^{3}.s^{-1})")),
        ("szt", "zt", lambda r: r.ni[:, 1],
         "Total " + _TURB + "enstrophy source (s^{-3}?)",
         _TURB + "enstrophy source",
         ("constant part (s^{-3}?)", "enstrophy part (s^{-1})",
          "density part (m^{3}.s^{-3}?)",
          "enstrophy*density part (m^{3}.s^{-1})"))):
    _source(_lab, _lab, _total, tuple("%s, %s" % (_head, p)
                                      for p in _parts), 1, "blank",
            _heat(_t, _n))


# ------------------------------------------------ face fluxes to cells
_DENSITY = {
    "ne": lambda r: r.ne, "nn": lambda r: r.nn, "na": lambda r: r.na,
    "ni0": lambda r: r.ni[:, 0], "ni1": lambda r: r.ni[:, 1],
    "kt": lambda r: r.kt, "zt": lambda r: r.zt, "nua": lambda r: r.na * r.ua,
    "p": lambda r: fma(r.ne, r.te, r.ni[:, 0] * r.ti),
    "pe": lambda r: r.ne * r.te, "pi": lambda r: r.ni[:, 0] * r.ti}


def _flux(names, nz, face, density, comp, texts, desc):
    """A face flux brought to the cells through the face density
    (intflux): one component, per species when nz is NS."""
    def f(r):
        a, d = getattr(r, face), _DENSITY[density](r)
        if nz == NS:
            return _per_species(r, lambda s: _intflux(r, a[:, :, s],
                                                      d[:, s])[comp])
        return _intflux(r, a, d)[comp]
    formula(names, nz, texts, desc, needs=lambda r: r.absent(face))(f)


def _intflux(r, flux, density):
    from .state import _intflux as intflux
    return intflux(r, flux, density)


for _row in [
    ('fnex', 1, 'fne', 'ne', 0, 'blank',
     'Poloidal electron flux (s^{-1})'),
    ('fney', 1, 'fne', 'ne', 1, 'blank',
     'Radial electron flux (s^{-1})'),
    ('fnnx', 1, 'fnn', 'nn', 0, 'blank',
     'Poloidal fluid neutral particle flux (s^{-1})'),
    ('fnny', 1, 'fnn', 'nn', 1, 'blank',
     'Radial fluid neutral particle flux (s^{-1})'),
    ('fhex', 1, 'fhe', 'p', 0, 'blank',
     'Poloidal electron energy flux (W)'),
    ('fhey', 1, 'fhe', 'p', 1, 'blank',
     'Radial electron energy flux (W)'),
    ('fhetx', 1, 'fhet', 'pe', 0, 'blank',
     'Poloidal electron energy flux [fhetx] (W)'),
    ('fhety', 1, 'fhet', 'pe', 1, 'blank',
     'Radial electron energy flux [fhety] (W)'),
    ('fhix', 1, 'fhi', 'p', 0, 'blank',
     'Poloidal ion energy flux (W)'),
    ('fhiy', 1, 'fhi', 'p', 1, 'blank',
     'Radial ion energy flux (W)'),
    ('fhitx', 1, 'fhit', 'pi', 0, 'blank',
     'Poloidal ion energy flux [fhitx] (W)'),
    ('fhity', 1, 'fhit', 'pi', 1, 'blank',
     'Radial ion energy flux [fhity] (W)'),
    ('fhnx', 1, 'fhn', 'p', 0, 'blank',
     'Poloidal fluid neutral energy flux (W)'),
    ('fhny', 1, 'fhn', 'p', 1, 'blank',
     'Radial fluid neutral energy flux (W)'),
    ('fhjx', 1, 'fhj', 'p', 0, 'blank',
     'Poloidal electrostatic energy flux (W)'),
    ('fhjy', 1, 'fhj', 'p', 1, 'blank',
     'Radial electrostatic energy flux (W)'),
    ('fhtx', 1, 'fht', 'p', 0, 'blank',
     'Poloidal total energy flux (W)'),
    ('fhty', 1, 'fht', 'p', 1, 'blank',
     'Radial total energy flux (W)'),
    ('fktx', 1, 'fkt', 'kt', 0, 'blank',
     'Poloidal E\\mU\\dB turbulent energy flux (W)'),
    ('fkty', 1, 'fkt', 'kt', 1, 'blank',
     'Radial E\\mU\\dB turbulent energy flux (W)'),
    ('fztx', 1, 'fzt', 'zt', 0, 'blank',
     'Poloidal E\\mU\\dB turbulent enstrophy flux (s^{-3}?)'),
    ('fzty', 1, 'fzt', 'zt', 1, 'blank',
     'Radial E\\mU\\dB turbulent enstrophy flux (s^{-3}?)'),
    ('fchp', 1, 'fch_p', 'ne', 0, 'blank',
     'Parallel current (A)'),
    ('fchx', 1, 'fch', 'ne', 0, 'blank',
     'Poloidal current (A)'),
    ('fchy', 1, 'fch', 'ne', 1, 'blank',
     'Radial current (A)'),
    ('cd', 1, 'fchdia', 'ni1', 0, 'blank',
     'fchdia.x'),
    ('dd', 1, 'fchdia', 'ni1', 1, 'blank',
     'fchdia.y'),
    ('fnax32', NS, 'fna_32', 'na', 0, 'species',
     'Convective poloidal particle flux (s^{-1})'),
    ('fnay32', NS, 'fna_32', 'na', 1, 'species',
     'Convective radial particle flux (s^{-1})'),
    ('fnax52', NS, 'fna_52', 'na', 0, 'species',
     'Conductive poloidal particle flux (s^{-1})'),
    ('fnay52', NS, 'fna_52', 'na', 1, 'species',
     'Conductive radial particle flux (s^{-1})'),
    ('fnaxnodr', NS, 'fna_nodrift', 'na', 0, 'species',
     'Poloidal particle flux without drifts (s^{-1})'),
    ('fnaynodr', NS, 'fna_nodrift', 'na', 1, 'species',
     'Radial particle flux without drifts (s^{-1})'),
    ('fnix32', 1, 'fni_32', 'ni0', 0, 'blank',
     'Convective poloidal total ion flux (s^{-1})'),
    ('fniy32', 1, 'fni_32', 'ni0', 1, 'blank',
     'Convective radial total ion flux (s^{-1})'),
    ('fnix52', 1, 'fni_52', 'ni0', 0, 'blank',
     'Conductive poloidal total ion flux (s^{-1})'),
    ('fniy52', 1, 'fni_52', 'ni0', 1, 'blank',
     'Conductive radial total ion flux (s^{-1})'),
    ('fnnx32', 1, 'fnn_32', 'nn', 0, 'blank',
     'Convective poloidal fluid neutral flux (s^{-1})'),
    ('fnny32', 1, 'fnn_32', 'nn', 1, 'blank',
     'Convective radial fluid neutral flux (s^{-1})'),
    ('fnnx52', 1, 'fnn_52', 'nn', 0, 'blank',
     'Conductive poloidal fluid neutral flux (s^{-1})'),
    ('fnny52', 1, 'fnn_52', 'nn', 1, 'blank',
     'Conductive radial fluid neutral flux (s^{-1})'),
    ('fnex32', 1, 'fne_32', 'ne', 0, 'blank',
     'Convective poloidal electron flux (s^{-1})'),
    ('fney32', 1, 'fne_32', 'ne', 1, 'blank',
     'Convective radial electron flux (s^{-1})'),
    ('fnex52', 1, 'fne_52', 'ne', 0, 'blank',
     'Conductive poloidal electron flux (s^{-1})'),
    ('fney52', 1, 'fne_52', 'ne', 1, 'blank',
     'Conductive radial electron flux (s^{-1})'),
    ('fchx32', 1, 'fch_32', 'ne', 0, 'blank',
     'Convective poloidal current (A)'),
    ('fchy32', 1, 'fch_32', 'ne', 1, 'blank',
     'Convective radial current (A)'),
    ('fchx52', 1, 'fch_52', 'ne', 0, 'blank',
     'Conductive poloidal current (A)'),
    ('fchy52', 1, 'fch_52', 'ne', 1, 'blank',
     'Conductive radial current (A)'),
    ('fchxvspa', 1, 'fchvispar', 'ne', 0, 'blank',
     'Pol comp of fchvispar (A)'),
    ('fchyvspa', 1, 'fchvispar', 'ne', 1, 'blank',
     'Rad comp of fchvispar (A)'),
    ('fchxvspe', 1, 'fchvisper', 'ne', 0, 'blank',
     'Pol comp of fchvisper (A)'),
    ('fchyvspe', 1, 'fchvisper', 'ne', 1, 'blank',
     'Rad comp of fchvisper (A)'),
    ('fchxn', 1, 'fchin', 'ne', 0, 'blank',
     'Pol comp of fchin (A)'),
    ('fchyn', 1, 'fchin', 'ne', 1, 'blank',
     'Rad comp of fchin (A)'),
    ('fnaxmdf', NS, 'fna_mdf', 'na', 0, 'species',
     'Modified poloidal particle flux (s^{-1})'),
    ('fnaymdf', NS, 'fna_mdf', 'na', 1, 'species',
     'Modified radial particle flux (s^{-1})'),
    ('fhexmdf', 1, 'fhe_mdf', 'p', 0, 'blank',
     'Modified poloidal electron heat flux (W)'),
    ('fheymdf', 1, 'fhe_mdf', 'p', 1, 'blank',
     'Modified radial electron heat flux (W)'),
    ('fhixmdf', 1, 'fhi_mdf', 'p', 0, 'blank',
     'Modified poloidal ion heat flux (W)'),
    ('fhiymdf', 1, 'fhi_mdf', 'p', 1, 'blank',
     'Modified radial ion heat flux (W)'),
    ('fhexps', 1, 'fhePSch', 'p', 0, 'blank',
     'Pfirsch-Schlueter poloidal electron heat flux (W)'),
    ('fheyps', 1, 'fhePSch', 'p', 1, 'blank',
     'Pfirsch-Schlueter radial electron heat flux (W)'),
    ('fhixps', 1, 'fhiPSch', 'p', 0, 'blank',
     'Pfirsch-Schlueter poloidal ion heat flux (W)'),
    ('fhiyps', 1, 'fhiPSch', 'p', 1, 'blank',
     'Pfirsch-Schlueter radial ion heat flux (W)'),
    ('fnaxps', NS, 'fnaPSch', 'na', 0, 'species',
     'Pfirsch-Schlueter poloidal particle flux (s^{-1})'),
    ('fnayps', NS, 'fnaPSch', 'na', 1, 'species',
     'Pfirsch-Schlueter radial particle flux (s^{-1})'),
    ('fnaxfcor', NS, 'fna_fcor', 'na', 0, 'species',
     'Poloidal particle flux with Coriolis term (s^{-1})'),
    ('fnayfcor', NS, 'fna_fcor', 'na', 1, 'species',
     'Radial particle flux with Coriolis term (s^{-1})'),
    ('fnaxhe', NS, 'fna_he', 'na', 0, 'species',
     'Poloidal particle flux for heat equations (s^{-1})'),
    ('fnayhe', NS, 'fna_he', 'na', 1, 'species',
     'Radial particle flux for heat equations (s^{-1})'),
    ('fchxvisq', 1, 'fchvisq', 'ne', 0, 'blank',
     'Poloidal current due to heat flux viscosity tensor (A)'),
    ('fchyvisq', 1, 'fchvisq', 'ne', 1, 'blank',
     'Radial current due to heat flux viscosity tensor (A)'),
    ('fcxviskt', 1, 'fchviskt', 'ne', 0, 'blank',
     'Poloidal current due to Reynolds stress of kt-model (A)'),
    ('fcyviskt', 1, 'fchviskt', 'ne', 1, 'blank',
     'Radial current due to Reynolds stress of kt-model (A)'),
    ('fchxdia', 1, 'fchdia', 'ne', 0, 'blank',
     'Poloidal diamagnetic current (A)'),
    ('fchydia', 1, 'fchdia', 'ne', 1, 'blank',
     'Radial diamagnetic current (A)'),
    ('fchxanml', 1, 'fchanml', 'ne', 0, 'blank',
     'Poloidal anomalous current (A)'),
    ('fchyanml', 1, 'fchanml', 'ne', 1, 'blank',
     'Radial anomalous current (A)'),
    ('fchxinrt', 1, 'fchinert', 'ne', 0, 'blank',
     'Poloidal current due to inertia and gyroviscosity (A)'),
    ('fchyinrt', 1, 'fchinert', 'ne', 1, 'blank',
     'Radial current due to inertia and gyroviscosity (A)'),
    ('fnaxpll', NS, 'fna_pll', 'na', 0, 'species',
     'Poloidal parallel particle flux (s^{-1})'),
    ('fnaypll', NS, 'fna_pll', 'na', 1, 'species',
     'Radial parallel particle flux (s^{-1})'),
    ('fnaxpnch', NS, 'fna_pinch', 'na', 0, 'species',
     'Poloidal pinch particle flux (s^{-1})'),
    ('fnaypnch', NS, 'fna_pinch', 'na', 1, 'species',
     'Radial pinch particle flux (s^{-1})'),
    ('fnaxecrb', NS, 'fna_ecrb', 'na', 0, 'species',
     'Poloidal ExB drift particle flux (s^{-1})'),
    ('fnayecrb', NS, 'fna_ecrb', 'na', 1, 'species',
     'Radial ExB drift particle flux (s^{-1})'),
    ('fnaxdia', NS, 'fna_dia', 'na', 0, 'species',
     'Poloidal grad-B drift particle flux (s^{-1})'),
    ('fnaydia', NS, 'fna_dia', 'na', 1, 'species',
     'Radial grad-B drift particle flux (s^{-1})'),
    ('fnaxch', NS, 'fna_ch', 'na', 0, 'species',
     'Poloidal particle flux carried by currents (s^{-1})'),
    ('fnaych', NS, 'fna_ch', 'na', 1, 'species',
     'Radial particle flux carried by currents (s^{-1})'),
    ('fnaxnanm', NS, 'fna_nanom', 'na', 0, 'species',
     'Poloidal density diffusion particle flux (s^{-1})'),
    ('fnaynanm', NS, 'fna_nanom', 'na', 1, 'species',
     'Radial density diffusion particle flux (s^{-1})'),
    ('fnaxpanm', NS, 'fna_panom', 'na', 0, 'species',
     'Poloidal pressure diffusion particle flux (s^{-1})'),
    ('fnaypanm', NS, 'fna_panom', 'na', 1, 'species',
     'Radial pressure diffusion particle flux (s^{-1})'),
    ('fmoxflua', NS, 'fmo_flua', 'nua', 0, 'species',
     'Poloidal convected momentum flux (N)'),
    ('fmoyflua', NS, 'fmo_flua', 'nua', 1, 'species',
     'Radial convected momentum flux (N)'),
    ('fmoxcvsa', NS, 'fmo_cvsa', 'nua', 0, 'species',
     'Poloidal viscous momentum flux (N)'),
    ('fmoycvsa', NS, 'fmo_cvsa', 'nua', 1, 'species',
     'Radial viscous momentum flux (N)'),
    ('fmoxhybr', NS, 'fmo_hybr', 'nua', 0, 'species',
     'Poloidal hybrid correction of momentum flux (N)'),
    ('fmoyhybr', NS, 'fmo_hybr', 'nua', 1, 'species',
     'Radial hybrid correction of momentum flux (N)'),
    ('fhexconv', 1, 'fhe_conv', 'p', 0, 'blank',
     'Poloidal convective electron heat flux (W)'),
    ('fheyconv', 1, 'fhe_conv', 'p', 1, 'blank',
     'Radial convective electron heat flux (W)'),
    ('fhexcond', 1, 'fhe_cond', 'p', 0, 'blank',
     'Poloidal conductive electron heat flux (W)'),
    ('fheycond', 1, 'fhe_cond', 'p', 1, 'blank',
     'Radial conductive electron heat flux (W)'),
    ('fhexthj', 1, 'fhe_thermj', 'p', 0, 'blank',
     'Poloidal thermoelectric electron heat flux (W)'),
    ('fheythj', 1, 'fhe_thermj', 'p', 1, 'blank',
     'Radial thermoelectric electron heat flux (W)'),
    ('fhexdia', 1, 'fhe_dia', 'p', 0, 'blank',
     'Poloidal diamagnetic electron heat flux (W)'),
    ('fheydia', 1, 'fhe_dia', 'p', 1, 'blank',
     'Radial diamagnetic electron heat flux (W)'),
    ('fhexstr', 1, 'fhe_strange', 'p', 0, 'blank',
     'Poloidal anomalous convective el. heat flux (W)'),
    ('fheystr', 1, 'fhe_strange', 'p', 1, 'blank',
     'Radial anomalous convective el. heat flux (W)'),
    ('fhixconv', 1, 'fhi_conv', 'p', 0, 'blank',
     'Poloidal convective ion heat flux (W)'),
    ('fhiyconv', 1, 'fhi_conv', 'p', 1, 'blank',
     'Radial convective ion heat flux (W)'),
    ('fhixcond', 1, 'fhi_cond', 'p', 0, 'blank',
     'Poloidal conductive ion heat flux (W)'),
    ('fhiycond', 1, 'fhi_cond', 'p', 1, 'blank',
     'Radial conductive ion heat flux (W)'),
    ('fhixdia', 1, 'fhi_dia', 'p', 0, 'blank',
     'Poloidal diamagnetic ion heat flux (W)'),
    ('fhiydia', 1, 'fhi_dia', 'p', 1, 'blank',
     'Radial diamagnetic ion heat flux (W)'),
    ('fhixstr', 1, 'fhi_strange', 'p', 0, 'blank',
     'Poloidal anomalous convective ion heat flux (W)'),
    ('fhiystr', 1, 'fhi_strange', 'p', 1, 'blank',
     'Radial anomalous convective ion heat flux (W)'),
    ('fhixinrt', 1, 'fhi_inert', 'p', 0, 'blank',
     'Poloidal ion heat flux by inertia current (W)'),
    ('fhiyinrt', 1, 'fhi_inert', 'p', 1, 'blank',
     'Radial ion heat flux by inertia current (W)'),
    ('fhixvspa', 1, 'fhi_vispar', 'p', 0, 'blank',
     'Poloidal ion heat flux by par. viscosity current (W)'),
    ('fhiyvspa', 1, 'fhi_vispar', 'p', 1, 'blank',
     'Radial ion heat flux by par. viscosity current (W)'),
    ('fhixvspe', 1, 'fhi_visper', 'p', 0, 'blank',
     'Poloidal ion heat flux by perp. viscosity current (W)'),
    ('fhiyvspe', 1, 'fhi_visper', 'p', 1, 'blank',
     'Radial ion heat flux by perp. viscosity current (W)'),
    ('fhixvisq', 1, 'fhi_visq', 'p', 0, 'blank',
     'Poloidal ion heat flux by q viscosity current (W)'),
    ('fhiyvisq', 1, 'fhi_visq', 'p', 1, 'blank',
     'Radial ion heat flux by q viscosity current (W)'),
    ('fhixanml', 1, 'fhi_anml', 'p', 0, 'blank',
     'Poloidal ion heat flux by anomalous current (W)'),
    ('fhiyanml', 1, 'fhi_anml', 'p', 1, 'blank',
     'Radial ion heat flux by anomalous current (W)'),
    ('fhixvskt', 1, 'fhi_viskt', 'p', 0, 'blank',
     'Poloidal ion heat flux by kt-model current (W)'),
    ('fhiyvskt', 1, 'fhi_viskt', 'p', 1, 'blank',
     'Radial ion heat flux by kt-model current (W)'),
    ('fhixvzh', 1, 'fhi_vzh', 'p', 0, 'blank',
     'Poloidal Zhdanov viscous ion heat flux (W)'),
    ('fhiyvzh', 1, 'fhi_vzh', 'p', 1, 'blank',
     'Radial Zhdanov viscous ion heat flux (W)'),
]:
    _flux(*_row)


@formula("fmx", NS, "species", "Poloidal mass flux (kg/s)")
def _fmx(r):
    return _per_species(r, lambda s: _intflux(
        r, r.fna[:, :, s] * r.am[s] * MP, r.ro[:, s])[0])


@formula("fmy", NS, "species", "Radial mass flux (kg/s)")
def _fmy(r):
    return _per_species(r, lambda s: _intflux(
        r, r.fna[:, :, s] * r.am[s] * MP, r.ro[:, s])[1])


def _pressure_work(r):
    w = r.fht - r.fhe - r.fhi - r.fhn - r.fhj
    f = 1.0 - r.BoRiS
    for s in range(r.ns):
        w = fma(-r.fhm[:, :, s], f, w - r.fhp[:, :, s])
    return w / f if r.BoRiS != 1.0 else np.zeros_like(w)


@formula("fntx fnty", 1, "blank", "Poloidal pressure work energy flux (W)",
         stack=True)
def _fnt(r, m):
    word = m.word_now
    x = _intflux(r, _pressure_work(r), _DENSITY["p"](r))
    if word == "fnty":
        return Out(x[1], desc="Radial pressure work energy flux (W)")
    return x[0]


@formula("fetx", 1, "blank", "Total poloidal internal energy flux (W)")
def _fetx(r):
    return _intflux(r, r.fht - r.fhj + 0.0, _DENSITY["p"](r))[0]


@formula("fety", 1, "blank", "Total radial internal energy flux (W)")
def _fety(r):
    return _intflux(r, r.fht - r.fhj + 0.0, _DENSITY["p"](r))[1]


# ------------------------------------------- safety factor and shear
def _per_tube(r, key):
    ft = r.mesh.cvFt
    v = r.tubes[key]
    return np.where(ft != 0, v[np.maximum(ft, 1) - 1], 0.0)


formula("q", 1, "blank", "q")(lambda r: _per_tube(r, "q"))
formula("s", 1, "blank", "Shear")(lambda r: _per_tube(r, "shear"))


@formula("alph", 1, "blank", "\\Ga\\R (ratio or pressure gradient to "
         "critical ballooning value)")
def _alph(r):
    from .state import _neighbour_tubes
    me = r.mesh
    tb = r.tubes
    r0, q, rave, shear = tb["r0"], tb["q"], tb["rave"], tb["shear"]
    pz, bb = r.pz, me.cvBb
    first = me.ftCv[me.ftCvP[:, 0] - 1] - 1
    out = np.zeros(me.nCv)

    def value(c, p, t, tn):
        return r0 * (pz[p] - pz[c]) / (rave[t] - rave[tn]) / \
            (bb[c, 3] ** 2 / 2.0 / MU0) / \
            (0.0537 + 0.534 * shear[t] / q[t] ** 2)

    for c in np.nonzero(me.cvOnClosedSurface)[0]:
        t = me.cvFt[c] - 1
        if c >= me.nCi:
            f = me.cvFc[me.cvFcP[c, 0] - 1] - 1
            p = me.fcCv[f, 1] - 1 if me.fcCv[f, 0] - 1 == c else \
                me.fcCv[f, 0] - 1
            tp = me.cvFt[p] - 1
            if tp >= 0:
                out[c] = value(c, p, t, tp)
            continue
        tm, tp, cm, cp = _neighbour_tubes(me, c, t + 1, both=False)
        tm, tp = tm - 1, tp - 1
        if me.cvOnClosedSurface[first[tp]] and rave[tp] < rave[tm]:
            out[c] = value(c, cp, t, tp)
        else:
            out[c] = value(c, cm, t, tm)
    return out


# ------------------------------------------------- Coulomb logarithm
_LNLAM = ("_{Br}", "_{ii}", "_{ee}", "_{ei}")


@formula("lnlam", 1, "blank", "ln \\GK\\R_{Br}", stack=True)
def _lnlam(r, m):
    """b2tlnl in the case of the popped integer (0 without one); the run
    keeps its own Coulomb logarithm."""
    from .state import lnlam
    try:
        k = _option(m, 3)
    except _Nothing:
        return None
    k = 0 if k is None else k
    return Out(lnlam(r, k), desc="ln \\GK\\R" + _LNLAM[k])


# ---------------------------------- ionisation and recombination energy
formula("b2iz", NS, "species", "Ionisation energy (W)")(
    lambda r: _ionisation_split(r, True))
formula("b2rc", NS, "species", "Recombination energy (W)")(
    lambda r: _ionisation_split(r, False))


def _ionisation_split(r, ionisation):
    """The electron cooling without line radiation and bremsstrahlung,
    split into ionisation and recombination energy by the rates of the
    run (real cells of the regions)."""
    me = r.mesh
    out = np.zeros((me.nCv, r.ns))
    cells = np.nonzero(me.cvReg[:me.nCi] != 0)[0]
    rates = r.rates
    zn = np.rint(r.zn)
    for s in range(r.ns):
        qfix = np.zeros(cells.size)
        if s > 0 and r.zamax[s - 1] < r.zamin[s] and zn[s - 1] == zn[s] \
                and abs(r.am[s - 1] - r.am[s]) < 1.0e-2 \
                and rates.fix_recomb != 0 and zn[s] <= rates.zmax_recomb:
            qfix = r.rrana[cells, s] * r.rpi[cells, s] * QE
        qrest = r.rqahe[cells, s] + qfix - r.rqrad[cells, s] - \
            r.rqbrm[cells, s]
        rqr = r.rtw_rqr[cells, s]
        qion = r.rtw_rqa[cells, s] - r.rtw_rrd[cells, s] - \
            r.rtw_rbr[cells, s]
        ok = (rqr > 0.0) & (qion + rqr > 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            qrec = np.where(ok, qrest * rqr / (qion + rqr), 0.0)
        out[cells, s] = qrest - qrec if ionisation else qrec - qfix
    return out


# --------------------------------------------- electric field, pressure
def _efield(r, direction):
    """b2xehx (direction 0) or b2xehy: minus the potential gradient
    plus the electron pressure gradient over e ne at the faces, as
    b2tfhe_mode_ehx/ehy choose."""
    from ..mesh.metric import gradient, intface
    me, p = r.mesh, r.b2mn
    if p.get_int("b2news_poteq", 1) != 1 and \
            p.get_int("b2tfhe_no_current", 0) != 0:
        return np.zeros(me.nFc)
    mode = p.get_int("b2tfhe_mode_ehx" if direction == 0 else
                     "b2tfhe_mode_ehy", 0)
    ne, te = r.ne, r.te
    dpo = gradient(me, r.po, direction)
    if mode in (0, 1):
        w0 = gradient(me, ne * te, direction)
        w1 = intface(me, ne, np.ones((me.nFc, 2)) if mode == 0 else me.fcHc)
        return -dpo + w0 / (QE * w1)
    w0 = gradient(me, te, direction)
    w1 = gradient(me, np.log(ne), direction)
    w2 = intface(me, te, np.ones((me.nFc, 2)))
    return -dpo + fma(w1, w2, w0) / QE


formula("ehx", 1, "blank", "ehx")(
    lambda r: _cells(r, _efield(r, 0), 0))
formula("ehy", 1, "blank", "ehy")(
    lambda r: _cells(r, _efield(r, 1), 1))


@formula("smp", NS, "species", "Self-pressure force")
def _smp(r):
    from ..mesh.metric import gradient
    me = r.mesh
    out = np.zeros((me.nCv, r.ns))
    for s in range(r.ns):
        w = gradient(me, r.na[:, s] * r.ti, 0)
        w = -0.5 * w * np.abs(me.fcBb[:, 0]) / me.fcBb[:, 3] * me.fcS * \
            me.fcQalf[:, 0]
        out[:, s] = _cells(r, w, 0)
    return out


formula("kyn0", 1, "blank", "\\Gv\\R_{n}^{0} (m^{2}.s^{-1})")(
    lambda r: _divide(r.hcn0, r.nn))


def _divide(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return a / b
