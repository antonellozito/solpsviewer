"""The neoclassical labels: the NEOART transport coefficients of each
closed flux tube given to its cells (dnneo, chineo, vnneo, vwneo), the
quantities that say whether neoclassical theory holds (collision
frequencies, collisionality, Larmor radius, banana width, gradient
lengths and their ratios), the Chang-Hinton ion heat diffusivity and the
neo_ic word that chooses the NEOART contributions (0 classical, 1
banana-plateau, 2 Pfirsch-Schlueter, 3 both, 4 all) for the rest of its
request; without it the run's neoclassical_ic (3)."""

import math
from decimal import Context, Decimal
from fractions import Fraction

import numpy as np

from .. import kernels
from .arith import fma as afma
from .arith import fpow
from .functions import cell_gradient
from .matrix import NS_EL, PAIRS, Out, formula
from .neoart import ONE_E19, Tube, list_real, viscosity_warnings, voorf_end
from .run import C, EPS0, EV, ME, MP, PI, QE
from .stack import StackError, op

fma = math.fma
NINTS = 10                      # points of the trapped particle integral
MMX = 4                         # Fourier harmonics of the field strength
ITMAX = 22                      # doublings of a viscosity integral
MODELS = {0: "classical", 1: "banana plateau", 2: "Pfirsch-Schlueter",
          3: "banana plateau + Pfirsch-Schlueter", 4: "all"}
# the cgs units of the validity quantities
ERG, CM, GAUSS, GRAMM = 1.0e7, 1.0e2, 1.0e4, 1.0e3
EV_CGS, E_CGS, C_CGS = EV * ERG, QE * C * 10.0, C * CM
E4 = float(Fraction(E_CGS) ** 4)          # e_cgs**4 rounded once
F32 = lambda x: float(np.float32(x))       # noqa: E731


def default_ic(r):
    return r.b2mn.get_int("neoclassical_ic", 3)


class Neo:
    """The neoclassical quantities of a run: tube geometry and validity
    once, the transport coefficients once per contribution set."""

    def __init__(self, r):
        self.r = r
        self.coefficients = {}
        self.text = {}
        self._check()
        self.surfaces = Surfaces(r)
        self.validity = None

    def _check(self):
        """b2pl.exe stops without positive field strength and plasma."""
        r = self.r
        for name, v in (("bb3", r.mesh.cvBb[:, 3]), ("na", r.na),
                        ("te", r.te), ("ti", r.ti), ("ni", r.ni),
                        ("ne", r.ne)):
            if not np.all(np.asarray(v) > 0.0):
                raise StackError("b2xvsg--faulty argument sign %s" % name)

    def transport(self, ic, console):
        """(dn, chi, vn, vw), each (nCv, ns+1), of contribution set ic,
        with b2pl.exe's messages of the computation on console."""
        if ic not in self.coefficients:
            self.coefficients[ic], self.text[ic] = _transport(self, ic)
        console.append(self.text[ic])
        return self.coefficients[ic]

    def valid(self):
        if self.validity is None:
            self.validity = _validity(self.r, self.surfaces)
        return self.validity


def neo(r):
    if "_neo" not in r.__dict__:
        r.__dict__["_neo"] = Neo(r)
    return r.__dict__["_neo"]


# ------------------------------------------------------------ flux tubes
def _tube_cells(me, t):
    a, n = me.ftCvP[t]
    return me.ftCv[a - 1:a - 1 + n] - 1


def flux_average(me, cells, q, use=None):
    """The flux surface average of the cell values q over the tube cells
    (those on closed surfaces, or the cells flagged in use): each cell
    weighted by hx/bx, its values at its two faces by the weights of the
    neighbours along the tube."""
    hx, b0 = me.cvHx, me.cvBb[:, 0]
    use = me.cvOnClosedSurface[cells] if use is None else use
    k = np.nonzero(use)[0]
    if k.size == 0:
        return 0.0
    c = cells[k]
    cm = cells[(k - 1) % len(cells)]
    cp = cells[(k + 1) % len(cells)]
    qc, qm, qp = q[c], q[cm], q[cp]
    w, wm, wp = hx[c] / b0[c], hx[cm] / b0[cm], hx[cp] / b0[cp]
    am = (qm * hx[c] / b0[c] + qc * hx[cm] / b0[cm]) / (wm + w)
    ap = (qp * hx[c] / b0[c] + qc * hx[cp] / b0[cp]) / (w + wp)
    weight = 0.5 * hx[c] / b0[c]
    inner = 0.5 * (am + qc) + 0.5 * (qc + ap)
    qs = ws = 0.0
    for a, b, ww in zip(weight.tolist(), inner.tolist(), w.tolist()):
        qs = fma(a, b, qs)
        ws = ws + ww
    return 0.0 if abs(ws) < 1e-8 else qs / ws


class Surfaces:
    """Per flux tube on closed surfaces: the field averages NEOART needs,
    the trapped fraction fc, the poloidal angle of the cells from the
    cell of largest R, the radius rho (that R), the mean radial width
    and the neighbouring tubes."""

    def __init__(self, r):
        self.me = me = r.mesh
        self.conn = r.geo.ftConn
        nft = me.nFt
        self.cells = [_tube_cells(me, t) for t in range(nft)]
        closed = me.cvOnClosedSurface
        self.closed = np.array([bool(closed[c[0]]) for c in self.cells])
        self.names = ("bav", "b2av", "bi2a", "rbt", "bgradp", "dpsidr",
                      "rnq", "fc", "gclass", "r2i", "rho", "width")
        for n in self.names:
            setattr(self, n, np.zeros(nft))
        self.fm = np.zeros((nft, MMX))
        self.theta = np.zeros(me.nCv)
        self.ilp = np.zeros(nft)
        self.top = np.zeros(nft, int)          # cell of largest R
        self.rhomax = 0.0
        k = kernels.load("neo")
        if k is not None:
            self._kernel(k)
        else:
            for t in np.nonzero(self.closed)[0]:
                self._angles(t)
            for t in np.nonzero(self.closed)[0]:
                self._averages(t)
        self.minus, self.plus = self._neighbours()

    def _kernel(self, k):
        me = self.me
        geo, self.fm, self.theta, top, self.rhomax = k.surfaces(
            nmx=MMX, ftcvp=me.ftCvP, ftcv=me.ftCv, tclosed=_int(self.closed),
            closed=_int(me.cvOnClosedSurface), bb=me.cvBb, hx=me.cvHx,
            x=me.cvX, conn=self.conn, cvfcp=me.cvFcP, cvfc=me.cvFc,
            fcvx=me.fcVx, vxfs=me.vxFs, fcht=me.fcHt,
            fcqgam=me.fcQgam[:, 0], cvvxp=me.cvVxP, cvvx=me.cvVx, vxx=me.vxX)
        for i, n in enumerate(self.names):
            setattr(self, n, geo[:, i].copy())
        self.top = np.maximum(top - 1, 0)

    def _angles(self, t):
        """theta from the cell of largest R (the length along the field
        over the connection length, times 2 pi), the parallel length
        integral ilp and the mean radial width of that cell."""
        me = self.me
        bb, hx, x = me.cvBb, me.cvHx, me.cvX
        cells = self.cells[t]
        c0 = cells[0]
        top = c0
        th = 0.5 * bb[c0, 3] / bb[c0, 0] * hx[c0]
        ilp = hx[c0] / bb[c0, 0]
        for i in range(1, len(cells)):
            c, cn = cells[i], cells[i - 1]
            if x[c] > x[top]:
                top = c
            th = fma(0.5 * bb[c, 3] / bb[c, 0], hx[c],
                     fma(0.5 * bb[cn, 3] / bb[cn, 0], hx[cn], th))
            self.theta[c] = th
            ilp = ilp + hx[c] / bb[c, 0]
        c = cells[-1]
        lpb = fma(0.5 * bb[c, 3] / bb[c, 0], hx[c], th)
        origin = self.theta[top]
        for c in cells:
            a = 2.0 * PI * math.fmod((self.theta[c] - origin) / lpb, 1.0)
            self.theta[c] = a + 2.0 * PI if a < 0.0 else a
        self.top[t] = top
        self.ilp[t] = ilp
        self.width[t] = _radial_width(me, top)

    def _averages(self, t):
        me = self.me
        bb, x = me.cvBb, me.cvX
        cells = self.cells[t]
        top = cells[0]
        bmax = bb[top, 3]
        for c in cells[1:]:
            if x[c] > x[top]:
                top = c
            bmax = max(bmax, bb[c, 3])
        b3 = bb[:, 3]
        fa = lambda q: flux_average(me, cells, q)           # noqa: E731
        self.bav[t] = fa(b3)
        self.b2av[t] = fa(b3 * b3)
        self.bi2a[t] = fa(1.0 / (b3 * b3))
        self.rbt[t] = fa(bb[:, 2] * x)
        self.bgradp[t] = 2.0 * PI / (self.bav[t] * self.ilp[t])
        self.dpsidr[t] = bb[top, 0] * x[top]
        self.rnq[t] = self.conn[t] / (2.0 * PI)
        lam = 1.0 / NINTS
        fc = 0.0
        for i in range(NINTS + 1):
            f = 0.5 if i in (0, NINTS) else 1.0
            with np.errstate(invalid="ignore"):     # outside the tube
                s = np.sqrt(1.0 - i * lam * b3 / bmax)
            fc = fma(i * lam / fa(s) * lam, f, fc)
        self.fc[t] = 0.75 * self.b2av[t] / (bmax * bmax) * fc
        g = x * bb[:, 0] / b3
        self.gclass[t] = fa(g * g)
        lb = np.log(b3)
        for j in range(1, MMX + 1):
            h = j * self.theta
            cs, sn = np.cos(h), np.sin(h)
            cbl, cb2 = fa(cs * b3 * lb), fa(cs * (b3 * b3))
            sbl, sb2 = fa(sn * b3 * lb), fa(sn * (b3 * b3))
            u = j * self.bgradp[t]
            self.fm[t, j - 1] = 2.0 * (u * u) / (self.b2av[t] * self.bav[t]) \
                * fma(cb2, cbl, sb2 * sbl)
        ri = 1.0 / x
        self.r2i[t] = fa(ri * ri)
        self.rho[t] = x[top]
        a, n = me.cvVxP[top]
        for v in me.cvVx[a - 1:a - 1 + n] - 1:
            self.rhomax = max(self.rhomax, me.vxX[v])

    def _neighbours(self):
        """The tubes (from 0, -1 for none) of smaller rho (else the tube
        itself) and of larger rho (or an open one of a region of the
        separatrix kind) around the first cell of each inner closed
        tube."""
        me = self.me
        nft = me.nFt
        minus = np.full(nft, -1)
        plus = np.full(nft, -1)
        for t in range(nft):
            c = self.cells[t][0]
            if c >= me.nCi or not self.closed[t]:
                continue
            fm = fp = 0
            a, n = me.cvVxP[c]
            for v in me.cvVx[a - 1:a - 1 + n] - 1:
                b, k = me.vxCvP[v]
                for cn in me.vxCv[b - 1:b - 1 + k] - 1:
                    f = me.cvFt[cn]
                    if f in (t + 1, fm, fp):
                        continue
                    rf = self.rho[f - 1]
                    if fm == 0 and 0.0 < rf < self.rho[t]:
                        fm = f
                    if fp == 0:
                        if rf != 0.0:
                            if rf > self.rho[t]:
                                fp = f
                        elif me.cvReg[cn] % 4 == 2:
                            fp = f
            minus[t] = (fm or t + 1) - 1
            plus[t] = fp - 1
        return minus, plus

    def per_cell(self, v):
        ft = self.me.cvFt
        return np.where(ft > 0, v[np.maximum(ft, 1) - 1], 0.0)

    def major_radius(self):
        """Per closed tube the mean of its smallest and largest R."""
        x = self.me.cvX
        out = np.zeros(self.me.nFt)
        for t in np.nonzero(self.closed)[0]:
            c = self.cells[t]
            out[t] = 0.5 * (x[c].min() + x[c].max())
        return out


def _int(flags):
    return np.asarray(flags).astype(np.int32)


def _radial_width(me, c):
    """The mean length times fcQgam of the faces of cell c between two
    different flux surfaces."""
    n = 0
    w = 0.0
    a, k = me.cvFcP[c]
    for f in me.cvFc[a - 1:a - 1 + k] - 1:
        s1, s2 = me.vxFs[me.fcVx[f, 0] - 1], me.vxFs[me.fcVx[f, 1] - 1]
        if s1 != 0 and s2 != 0 and s1 != s2:
            n += 1
            w = fma(me.fcHt[f], me.fcQgam[f, 0], w)
    return w / n if n else w


def species(r):
    """NEOART's species: the B2.5 species sorted by mass (and charge
    within 0.5 amu), grouped into elements of their charge states, the
    neutral states left out; the electrons last. (nsl, ncl, sort: the
    B2.5 species of each state, masses in kg)."""
    ns = r.ns
    zah = list((r.zamin + r.zamax) / 2.0)
    amh = list(r.am)
    for s in range(ns - 1):
        zc, ac, k = zah[s], amh[s], s
        for s2 in range(s + 1, ns):
            if abs(amh[s2] - ac) < 0.5 and zah[s2] < zc:
                zc, k = zah[s2], s2
            elif amh[s2] < ac:
                ac, zc, k = amh[s2], zah[s2], s2
        zah[k], amh[k] = zah[s], amh[s]
        zah[s], amh[s] = zc, ac
    ncl = []
    n, ac = 1, amh[0]
    for s in range(1, ns):
        if amh[s] - ac > 0.5:
            ncl.append(n)
            n, ac = 1, amh[s]
        elif abs(amh[s] - ac) < 0.5:
            n += 1
    ncl.append(n)
    za = (r.zamin + r.zamax) / 2.0
    sort, s = [], 0
    for i in range(len(ncl)):
        row = []
        for _ in range(ncl[i]):
            match = 0
            for s2 in range(ns):
                if abs(r.am[s2] - amh[s]) < 0.5 and abs(za[s2] - zah[s]) < 0.5:
                    match = s2
            row.append(match)
            s += 1
        sort.append(row)
    sort = [[s for s in row if not r.neutral[s]] for row in sort]
    sort = [row for row in sort if row]
    mass = [r.am[row[0]] * MP for row in sort] + [ME]
    return sort, mass


# ------------------------------------------------------------- transport
def _transport(nc, ic):
    """neo_diagnostics: per inner closed tube the averaged plasma, the
    forces from the neighbouring tubes, NEOART for the diffusivities and
    the pinches; tubes of guard cells take those of their neighbour; the
    cells get them scaled by their radial width."""
    r, sf = nc.r, nc.surfaces
    me = r.mesh
    text = [" Allocated neo_diagnostics\n NEOART option%12d  has been used\n"
            % ic]
    if ic in MODELS:
        text.append("   NEOART: %s\n" % MODELS[ic])
    eparr = r.b2mn.get_real("b2tqna_eparr", 0.0)
    if eparr != 0.0:
        text.append(" Loop voltage: eparr =%s\n" % list_real(eparr))
    for s in range(r.ns):
        if r.zamin[s] != r.zamax[s]:
            text.append(" Warning: neoclassical diagnostics may not be "
                        "accurate for bundled charge states!\n")
    sort, mass = species(r)
    ncl = [len(row) for row in sort] + [1]
    nsl, nz = len(ncl), max(ncl)
    nft = me.nFt
    dd, vv, chi, vw = (np.zeros((nft, nsl, nz)) for _ in range(4))
    k = kernels.load("neo")
    tubes = [t for t in range(nft) if sf.closed[t] and
             sf.cells[t][0] < me.nCi]
    inputs = [_tube_inputs(r, sf, t, sort) for t in tubes]
    if k is not None and tubes:
        text += _kernel_transport(k, sf, tubes, inputs, ncl, mass, ic, eparr,
                                  (dd, vv, chi, vw))
    for t, (z, temp, den, ds) in zip(tubes, inputs if k is None else []):
        g = dict(bav=sf.bav[t], b2av=sf.b2av[t], bi2a=sf.bi2a[t],
                 rbt=sf.rbt[t], bgradp=sf.bgradp[t], dpsidr=sf.dpsidr[t],
                 rnq=sf.rnq[t], fc=sf.fc[t], gclass=sf.gclass[t],
                 fm=list(sf.fm[t]), r2i=sf.r2i[t])
        tube = Tube(ncl, z, np.array(mass), temp, den, g)
        dd[t], vv[t], chi[t], vw[t], calls = _coefficients(tube, ic, ds,
                                                           eparr)
        text.append(tube.warnings * calls)
    for t in range(nft):
        c = sf.cells[t][0]
        if c < me.nCi:
            continue
        f = me.cvFc[me.cvFcP[c, 0] - 1] - 1
        cn = me.fcCv[f, 1] - 1 if me.fcCv[f, 0] - 1 == c else \
            me.fcCv[f, 0] - 1
        if not me.cvOnClosedSurface[cn]:
            continue
        p = me.cvFt[cn] - 1
        dd[t], vv[t], chi[t], vw[t] = dd[p], vv[p], chi[p], vw[p]
    spec = np.full((nsl, nz), r.ns + 1)
    for i, row in enumerate(sort):
        spec[i, :len(row)] = np.array(row) + 1
    closed = me.cvOnClosedSurface
    if k is not None:
        cells = k.scale_cells(
            nso=r.ns + 1, ncl=ncl, spec=spec, closed=_int(closed),
            cvft=me.cvFt, cvfcp=me.cvFcP, cvfc=me.cvFc, fcvx=me.fcVx,
            vxfs=me.vxFs, fcht=me.fcHt, fcqgam=me.fcQgam[:, 0],
            width=sf.width, dd=dd, vv=vv, chi=chi, vw=vw)
        out = [cells[:, :, i].copy() for i in range(4)]
    else:
        out = [np.zeros((me.nCv, r.ns + 1)) for _ in range(4)]
        for c in np.nonzero(closed)[0]:
            t = me.cvFt[c] - 1
            h = _radial_width(me, c) / sf.width[t]
            h2 = h * h
            for i in range(nsl):
                for j in range(ncl[i]):
                    s = spec[i, j] - 1
                    out[0][c, s] = dd[t, i, j] * h2
                    out[2][c, s] = vv[t, i, j] * h
                    out[1][c, s] = chi[t, i, j] * h2
                    out[3][c, s] = vw[t, i, j] * h
    for c in np.nonzero((closed != 0) & (out[1][:, r.ns] < 0.0))[0]:
        text.append(" dfhce(%12d )=%s\n" % (c + 1,
                                            list_real(out[1][c, r.ns])))
    return tuple(out), "".join(text)


def _kernel_transport(k, sf, tubes, inputs, ncl, mass, ic, eparr, out):
    """NEOART of all inner closed tubes by the kernel (into out: dd, vv,
    chi, vw per tube); the viscosity warnings of b2pl.exe."""
    nsl, nz = inputs[0][2].shape
    z, den = (np.stack([q[i] for q in inputs], axis=-1) for i in (0, 2))
    temp = np.stack([q[1] for q in inputs], axis=-1)
    ds = np.stack([q[3] for q in inputs], axis=-1)
    geo = np.array([[getattr(sf, n)[t] for n in sf.names[:10]]
                    for t in tubes]).T
    *res, hist, niter, ierr = k.transport(
        itmax=ITMAX, ncl=ncl, ic=ic, z=z, m=mass, t=temp, den=den, ds=ds,
        geo=geo, fm=sf.fm[tubes].T, eparr=eparr, ev=EV)
    if np.any(ierr == 1):
        raise RuntimeError("No convergence in viscos")
    if np.any(ierr == 2):
        raise RuntimeError("singular matrix in ludcmp")
    text = []
    calls = 2 * (sum(ncl) + 1) if ic in (1, 3, 4) else 0
    for u, t in enumerate(tubes):
        for a, b in zip(out, res):
            a[t] = b[:, :, u]
        w = [viscosity_warnings([hist[:, :, n, i, j, u]
                                 for n in range(niter[i, j, u])],
                                voorf_end(den[i, j, u], mass[i]))
             for i in range(nsl) for j in range(ncl[i]) if calls]
        text.append("".join(w) * calls)
    return text


def _averages(me, cells, use, q):
    """flux_average of the columns of q over the tube cells (those on
    closed surfaces, or the cells flagged in use)."""
    use = me.cvOnClosedSurface[cells] if use is None else use
    k = kernels.load("neo")
    if k is not None:
        return k.averages(cells=cells + 1, use=_int(use), b0=me.cvBb[:, 0],
                          hx=me.cvHx, q=q)
    return np.array([flux_average(me, cells, q[:, i], use)
                     for i in range(q.shape[1])])


def _outer_cells(me, cells):
    """tfluxav's cells of the outer tube: those on closed surfaces or
    next to one."""
    closed = me.cvOnClosedSurface
    use = np.zeros(len(cells), bool)
    for i, c in enumerate(cells):
        use[i] = closed[c]
        if not use[i]:
            a, n = me.cvFcP[c]
            for f in me.cvFc[a - 1:a - 1 + n] - 1:
                cn = me.fcCv[f, 1] - 1 if me.fcCv[f, 0] - 1 == c else \
                    me.fcCv[f, 0] - 1
                if closed[cn]:
                    use[i] = True
                    break
    return use


def _tube_inputs(r, sf, t, sort):
    """Charges, temperatures (keV), densities (1e19 m^-3) and forces
    (d ln p / d rho, d ln T / d rho) of the states in tube t."""
    me = r.mesh
    tm, tp = sf.minus[t], sf.plus[t]
    nsl = len(sort) + 1
    nz = max([len(row) for row in sort] + [1])
    states = [s for row in sort for s in row]
    n = len(states)
    q = np.column_stack([r.ti] + [r.na[:, s] for s in states] +
                        [r.te, r.ne])
    here = _averages(me, sf.cells[t], None,
                     np.column_stack([q] + [r.rza[:, s] for s in states]))
    inner = _averages(me, sf.cells[tm], None, q)
    outer = np.zeros(q.shape[1]) if tp < 0 else \
        _averages(me, sf.cells[tp], _outer_cells(me, sf.cells[tp]), q)
    kev = 1.0e3 * EV
    z = np.zeros((nsl, nz))
    temp, tl, tr = np.zeros(nsl), np.zeros(nsl), np.zeros(nsl)
    den, dl, dr = (np.zeros((nsl, nz)) for _ in range(3))
    k = 1
    for i, row in enumerate(sort):
        temp[i], tl[i], tr[i] = here[0] / kev, inner[0] / kev, outer[0] / kev
        for j in range(len(row)):
            den[i, j] = here[k] / 1.0e19
            dl[i, j] = inner[k] / 1.0e19
            dr[i, j] = outer[k] / 1.0e19
            z[i, j] = here[n + 2 + k]
            k += 1
    e = nsl - 1
    z[e, 0] = -1.0
    temp[e], den[e, 0] = here[n + 1] / kev, here[n + 2] / 1.0e19
    tl[e], dl[e, 0] = inner[n + 1] / kev, inner[n + 2] / 1.0e19
    tr[e], dr[e, 0] = outer[n + 1] / kev, outer[n + 2] / 1.0e19
    rho = sf.rho
    ds = np.zeros((nsl, nz, 2))
    for i in range(nsl):
        for j in range(len(sort[i]) if i < e else 1):
            if dr[i, j] <= 0.0 or tr[i] <= 0.0:
                if rho[t] != rho[tm]:
                    d = rho[t] - rho[tm]
                    ds[i, j] = ((math.log(den[i, j] * temp[i]) -
                                 math.log(dl[i, j] * tl[i])) / d,
                                (math.log(temp[i]) - math.log(tl[i])) / d)
                continue
            d = rho[tp] - rho[tm] if sf.closed[tp] else sf.rhomax - rho[tm]
            ds[i, j] = ((math.log(dr[i, j] * tr[i]) -
                         math.log(dl[i, j] * tl[i])) / d,
                        (math.log(tr[i]) - math.log(tl[i])) / d)
    return z, temp, den, ds


def _coefficients(tube, ic, ds, eparr):
    """neodv and neochi: the diffusivities from unit forces, the pinches
    from the forces of the plasma; and how many banana-plateau
    computations b2pl.exe makes for that."""
    shape = tube.den.shape
    ddn, kap, chin = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    nnorm = F32(1e19)
    calls = 0
    for i, j in tube.states():
        unit = np.zeros(shape + (2,))
        unit[i, j, 0] = 1.0
        ddn[i, j] = -tube.fluxes(ic, unit, 0.0)[i, j, 0] / \
            (tube.den[i, j] * ONE_E19)
        calls += 1
    coeff = tube.fluxes(ic, ds, eparr)
    calls += 1
    vvn = np.zeros(shape)
    for i, j in tube.states():
        vvn[i, j] = fma(ddn[i, j], ds[i, j, 0] - ds[i, j, 1],
                        coeff[i, j, 0] / (tube.den[i, j] * ONE_E19))
    for i, j in tube.states():
        unit = np.zeros(shape + (2,))
        unit[i, j] = 1.0, 1.0
        kap[i, j] = -tube.fluxes(ic, unit, 0.0)[i, j, 1]
        chin[i, j] = kap[i, j] / (tube.den[i, j] * nnorm)
        calls += 1
    coeff = tube.fluxes(ic, ds, eparr)
    calls += 1
    vwt = np.zeros(shape)
    for i, j in tube.states():
        vwt[i, j] = fma(kap[i, j], ds[i, j, 1], coeff[i, j, 1]) / \
            (tube.den[i, j] * ONE_E19)
    return ddn, vvn, chin, vwt, calls if ic in (1, 3, 4) else 0


# -------------------------------------------------------------- validity
def _validity(r, sf):
    """neo_validity: per cell and species (electrons last) in cgs units
    the collision frequencies, collisionality, thermal speed, Larmor
    radius, banana width, gyro-frequency, gradient lengths and the ratios
    that say whether neoclassical theory holds."""
    me = r.mesh
    ns, n = r.ns, me.nCv
    v = {k: np.zeros((n, ns + 1)) for k in (
        "lnn", "ltt", "vtha", "nua", "nustar", "rhol", "deltal", "wb",
        "deltaw", "deltawn", "deltawt", "omega", "deltab", "deltapar")}
    nuab = np.zeros((n, ns + 1, ns + 1))
    lo = 1.0e-8
    lev = lo * EV

    def length(q, floor):
        g = cell_gradient(me, q, 1)
        return np.maximum(q, floor) / np.maximum(np.abs(g), floor)

    hyd = [r.neutral[s] and int(np.rint(r.zn[s])) == 1 for s in range(ns)]
    lti, ltn = length(r.ti, lev), None
    for s in range(ns):
        v["lnn"][:, s] = length(r.na[:, s], lo)
        if hyd[s]:
            ltn = length(r.tn, lev) if ltn is None else ltn
            v["ltt"][:, s] = ltn
        else:
            v["ltt"][:, s] = lti
    v["lnn"][:, ns] = length(r.ne, lo)
    v["ltt"][:, ns] = length(r.te, lev)
    for s in range(ns):
        t = r.tn if hyd[s] else r.ti
        v["vtha"][:, s] = np.sqrt(ERG * t / (r.am[s] * MP * GRAMM))
    v["vtha"][:, ns] = np.sqrt(ERG * r.te / (ME * GRAMM))
    k = kernels.load("neo")
    rmaj = sf.major_radius()
    fc = sf.fc
    if k is not None:
        nuab, rest = k.validity(
            ne=r.ne, te=r.te, ti=r.ti, na=r.na, rz2=r.rz2, rza=r.rza,
            am=r.am, charged=_int(~np.asarray(r.neutral)), vtha=v["vtha"],
            lnn=v["lnn"], ltt=v["ltt"], b0=me.cvBb[:, 0], b3=me.cvBb[:, 3],
            cvft=me.cvFt, closed=_int(me.cvOnClosedSurface),
            q=r.tubes["q"], rmaj=rmaj, fc=fc,
            cst=[16.0 * math.sqrt(PI), MP, GRAMM, ME, E4, ERG, EV_CGS, CM,
                 C_CGS, E_CGS, GAUSS])
        for i, name in enumerate(("nua", "nustar", "rhol", "deltal", "wb",
                                  "deltaw", "deltawn", "deltawt", "omega",
                                  "deltab", "deltapar")):
            v[name] = rest[:, :, i].copy()
        v["nuab"] = nuab
        return v
    _collision_frequencies(r, v["vtha"], nuab)
    for a in range(ns + 1):
        for b in range(ns + 1):
            v["nua"][:, a] = v["nua"][:, a] + nuab[:, a, b]
    q = r.tubes["q"]
    ions = [s for s in range(ns) if not r.neutral[s]]
    for c in range(n):
        t = me.cvFt[c] - 1
        tube = t >= 0 and me.cvOnClosedSurface[c]
        u = 1.0 - fc[t] if t >= 0 else 1.0
        for s in ions + [ns]:
            if tube:
                v["nustar"][c, s] = v["nua"][c, s] * q[t] * rmaj[t] * CM / \
                    (v["vtha"][c, s] * (u * u * u))
        b3, b0 = me.cvBb[c, 3], me.cvBb[c, 0]
        for s in ions + [ns]:
            lnn, ltt = v["lnn"][c, s], v["ltt"][c, s]
            lmin = lnn if lnn < ltt else ltt
            vt = v["vtha"][c, s]
            if s < ns:
                za, mass = r.rza[c, s], r.am[s] * MP * GRAMM
                v["rhol"][c, s] = mass * C_CGS * vt / \
                    (za * E_CGS * b3 * GAUSS * CM)
                if t >= 0:
                    v["wb"][c, s] = mass * C_CGS * u * vt / \
                        (za * E_CGS * b0 * GAUSS * CM)
                v["omega"][c, s] = za * E_CGS * b3 * GAUSS / (mass * C_CGS)
            else:
                v["rhol"][c, s] = ME * GRAMM * C_CGS * vt / \
                    (E_CGS * b3 * GAUSS * CM)
                if t >= 0:
                    v["wb"][c, s] = ME * GRAMM * C_CGS * u * vt / \
                        (E_CGS * b0 * GAUSS * CM)
                v["omega"][c, s] = E_CGS * b3 * GAUSS / (ME * GRAMM * C_CGS)
            v["deltal"][c, s] = v["rhol"][c, s] / lmin
            wb = v["wb"][c, s]
            v["deltaw"][c, s] = wb / lmin
            v["deltawn"][c, s] = wb / lnn
            v["deltawt"][c, s] = wb / ltt
            v["deltab"][c, s] = v["nua"][c, s] / v["omega"][c, s]
            if t >= 0:
                u2 = u * u
                v["deltapar"][c, s] = u2 * u2 * v["nustar"][c, s] * wb * \
                    rmaj[t] * v["nua"][c, s] / (lmin * lmin *
                                                v["omega"][c, s])
    v["nuab"] = nuab
    return v


def _collision_frequencies(r, vt, nuab):
    """The collision frequencies of every pair of charged species and
    electrons (cgs), each with the Coulomb logarithm of the pair."""
    ns = r.ns
    ne, te, ti = r.ne, r.te, r.ti
    c16 = 16.0 * math.sqrt(PI)
    l1 = np.log(ne / F32(1e20))
    lti = np.log(ti * ERG / (EV_CGS * 1.0e3))
    lte = np.log(te * ERG / (EV_CGS * 1.0e3))
    ions = [s for s in range(ns) if not r.neutral[s]]
    me_g = ME * GRAMM
    for a in ions:
        ma = r.am[a] * MP * GRAMM
        lnab = afma(1.5, lti, afma(-0.5, l1, F32(17.3)))
        for b in ions:
            mb = r.am[b] * MP * GRAMM
            p = fpow(afma(vt[:, a], vt[:, a], vt[:, b] * vt[:, b]), 1.5)
            nuab[:, a, b] = c16 * r.na[:, b] / 1.0e6 * r.rz2[:, a] * \
                r.rz2[:, b] * E4 / (3.0 * r.am[a] * MP * GRAMM) * lnab * \
                (1.0 / ma + 1.0 / mb) / p
    lnae = afma(-0.5, l1, F32(15.2)) + lte
    for a in ions:
        ma = r.am[a] * MP * GRAMM
        p = fpow(afma(vt[:, a], vt[:, a], vt[:, ns] * vt[:, ns]), 1.5)
        nuab[:, a, ns] = c16 * ne / 1.0e6 * r.rz2[:, a] * E4 / \
            (3.0 * r.am[a] * MP * GRAMM) * lnae * (1.0 / ma + 1.0 / me_g) / p
        nuab[:, ns, a] = c16 * r.na[:, a] / 1.0e6 * r.rz2[:, a] * E4 / \
            (3.0 * ME * GRAMM) * lnae * (1.0 / ma + 1.0 / me_g) / p
    lnee = afma(-0.5, l1, F32(14.9)) + lte
    p = fpow(2.0 * (vt[:, ns] * vt[:, ns]), 1.5)
    nuab[:, ns, ns] = c16 * ne / 1.0e6 * E4 / (3.0 * ME * GRAMM) * lnee * \
        (2.0 / me_g) / p


# ------------------------------------------------------------ Chang-Hinton
def _chang_hinton(r):
    """The Chang-Hinton ion heat diffusivity of each charged species per
    closed flux tube, from the plasma at the cell of largest R (main ion
    the lightest charged species, the others as impurities)."""
    me = r.mesh
    ns = r.ns
    out = np.zeros((me.nCv, ns))
    from .state import lnlam
    lam = lnlam(r, 1)
    q = r.tubes["q"]
    x = me.cvX
    charged = [s for s in range(ns) if not r.neutral[s]]
    fuel, amin = 1, 54.0
    for s in charged:
        if r.am[s] < amin:
            fuel, amin = s, r.am[s]
    k = kernels.load("neo")
    if k is not None:
        return k.chang_hinton(
            ftcvp=me.ftCvP, ftcv=me.ftCv, closed=_int(me.cvOnClosedSurface),
            x=x, b3=me.cvBb[:, 3], na=r.na, rz2=r.rz2, rza=r.rza, ti=r.ti,
            am=r.am, charged=_int(~np.asarray(r.neutral)), fuel=fuel + 1,
            lam=lam, q=q, cst=[QE, MP, TAU0, QE4])
    for t in range(me.nFt):
        cells = _tube_cells(me, t)
        if not me.cvOnClosedSurface[cells[0]]:
            continue
        c = cells[int(np.argmax(x[cells]))]
        rmin, rmax = x[cells].min(), x[cells].max()
        bave = x[c] * 2.0 / (rmax + rmin) * me.cvBb[c, 3]
        eps = (rmax - rmin) / (rmax + rmin)
        dp = -2.0
        f1 = fma(0.375 * (eps * eps * eps), dp,
                 fma(1.5, fma(eps, dp, eps * eps), 1.0)) / \
            fma(0.5 * eps, dp, 1.0)
        se = math.sqrt(1.0 - eps * eps)
        f2 = se * fma(0.5 * eps, dp, 1.0) / fma(dp / eps, se - 1.0, 1.0)
        alpha = 0.0
        for s in charged:
            if s != fuel:
                alpha = fma(r.na[c, s], r.rz2[c, s], alpha)
        alpha = alpha / (r.na[c, fuel] * r.rz2[c, fuel])
        for s in charged:
            vth = math.sqrt(r.ti[c] / MP / r.am[s])
            om = r.rza[c, s] * QE * bave / MP / r.am[s]
            rho = math.sqrt(2.0) * vth / om
            tau = TAU0 * \
                math.pow(r.am[s] * MP, 0.5) * math.pow(r.ti[c], 1.5) / \
                (r.na[c, s] * (r.rz2[c, s] * r.rz2[c, s]) * QE4 * lam[c])
            nus = 1.0 / tau * (rmax + rmin) / 2.0 * q[t] / \
                math.pow(eps, 1.5) / vth
            mus = nus * fma(1.54, alpha, 1.0)
            b1 = fma(0.66, fma(1.54, alpha, 1.0),
                     fma(1.88, math.pow(eps, 0.5), -(1.54 * eps)) *
                     fma(3.75, alpha, 1.0)) / \
                fma(F32(0.31), mus, fma(1.03, math.pow(mus, 0.5), 1.0))
            b2 = 0.59 * mus * eps / fma(0.74 * mus, math.pow(eps, 1.5), 1.0) \
                * (1.0 + 1.33 * alpha * fma(0.60, alpha, 1.0) /
                   fma(1.79, alpha, 1.0))
            chi = math.pow(eps, -1.5) * (q[t] * q[t]) * (rho * rho) / tau * \
                fma(b1, f1, b2 * (f1 - f2))
            out[cells, s] = chi
    return out


QE4 = float(Fraction(QE) ** 4)            # qe**4 rounded once
# 12 pi**1.5 eps0**2 as the compiler folds it (pi**1.5 rounded once)
TAU0 = 12.0 * float(Decimal(PI) * Decimal(PI).sqrt(
    Context(prec=60))) * (EPS0 * EPS0)


# ------------------------------------------------------------- the words
@op("neo_ic")
def _neo_ic(m):
    """The NEOART contributions of the following neoclassical labels of
    the request (computed at once, as b2pl.exe does)."""
    m.need(ints=1)
    ic = m.ints.pop()
    m.console.append(" Set neo_ic to%12d\n" % ic)
    m.neo_ic = ic
    neo(m.run).transport(ic, m.console)


def _ic(m):
    return getattr(m, "neo_ic", None)


def _coefficient(k):
    def f(r, m):
        ic = _ic(m)
        nc = neo(r)
        if ic is None:
            ic = default_ic(r)
            if ic not in nc.coefficients:
                return Out(nc.transport(ic, m.console)[k],
                           r.texts.species_el)
        return Out(nc.transport(ic, [])[k], r.texts.species_el)
    return f


for _k, (_name, _desc) in enumerate((
        ("dnneo", "Neoclassical particle diffusivity D_{n} (m^{2}.s^{-1})"),
        ("chineo", "Neoclassical heat conductivity \\Gv\\R (m^{2}.s^{-1})"),
        ("vnneo", "Neoclassical particle pinch v_{n} (m.s^{-1})"),
        ("vwneo", "Neoclassical heat pinch vw (m.s^{-1})"))):
    formula(_name, NS_EL, "species_el", _desc, stack=True)(_coefficient(_k))


def _first_use(r, m):
    """b2pl.exe computes the transport coefficients with the first
    neoclassical label (and prints their messages)."""
    nc = neo(r)
    if not nc.coefficients and _ic(m) is None:
        nc.transport(default_ic(r), m.console)
    return nc


def _valid(key, scale=1.0):
    def f(r, m):
        nc = _first_use(r, m)
        return Out(nc.valid()[key] * scale, r.texts.species_el)
    return f


for _key, _desc, _scale in (
        ("lnn", "Density gradient length (m)", 1.0),
        ("ltt", "Temperature gradient length (m)", 1.0),
        ("nua", "Total collision frequency (s^{-1})", 1.0),
        ("nustar", "Normalized collisionality", 1.0),
        ("vtha", "Thermal velocity (m.s^{-1})", 1.0 / 1.0e2),
        ("rhol", "Full-B Larmor radius (m)", 1.0),
        ("deltal", "Ratio of Larmor radius to minimum gradient length", 1.0),
        ("wb", "Width of the banana orbit (m)", 1.0),
        ("deltaw", "Ratio of banana width to minimum gradient length", 1.0),
        ("deltawn", "Ratio of banana width to density gradient length", 1.0),
        ("deltawt", "Ratio of banana width to temperature gradient length",
         1.0),
        ("omega", "Gyro-frequency (rad.s^{-1})", 1.0),
        ("deltab", "Ratio of collision frequency to gyro-frequency", 1.0),
        ("deltapar", "Ratio of radial to parallel dynamics", 1.0)):
    formula("vth" if _key == "vtha" else _key, NS_EL, "species_el", _desc,
            stack=True)(_valid(_key, _scale))


@formula("nuab", PAIRS, "pairs", "Two species collision frequency (s^{-1})",
         stack=True)
def _nuab(r, m):
    nc = _first_use(r, m)
    n = r.ns + 1
    texts = [r.texts.pairs[a][b] for b in range(n) for a in range(n)]
    return Out(nc.valid()["nuab"].reshape(r.mesh.nCv, n * n, order="F"),
               texts)


@formula("chhichii", -1, "species", "Chang-Hinton \\Gv\\R_{i} (m^{2}/s)")
def _chhichii(r):
    if "_chang_hinton" not in r.__dict__:
        r.__dict__["_chang_hinton"] = _chang_hinton(r)
    return r.__dict__["_chang_hinton"]


# ------------------------------------- collision times and neoclassics
def _collision_ratio(what):
    """b2plot's collision_times for nustarc, deltabc, deltparc: the
    neoclassical ratios with the collision times of B2.5's classical
    transport (electrons last)."""
    def f(r, m):
        from .collisions import _lnlam, tau_e, tau_i
        nc = _first_use(r, m)
        v = nc.valid()
        sf = nc.surfaces
        me = r.mesh
        ns = r.ns
        tau = np.zeros((me.nCv, ns + 1))
        tau[:, ns] = tau_e(r, _lnlam(r, "b2tlnl_ee"))
        tau[:, :ns] = tau_i(r, _lnlam(r, "b2tlnl_ii"))
        out = np.zeros((me.nCv, ns + 1))
        om = v["omega"]
        if what == "deltabc":
            p = tau * om
            with np.errstate(divide="ignore"):
                out = np.where(p > 0.0, 1.0 / (om * tau), 0.0)
            return Out(out, r.texts.species_el)
        rmaj = sf.major_radius()
        q = r.tubes["q"]
        k = kernels.load("neo")
        if k is not None:
            out = k.ratios(
                mode=1 if what == "nustarc" else 2, ti=r.ti, te=r.te,
                am=r.am, tau=tau, lnn=v["lnn"], ltt=v["ltt"], wb=v["wb"],
                om=om, cvft=me.cvFt, closed=_int(me.cvOnClosedSurface), q=q,
                rmaj=rmaj, fc=sf.fc, mp=MP, me=ME)
            return Out(out, r.texts.species_el)
        for c in range(me.nCv):
            t = me.cvFt[c] - 1
            if t < 0 or not me.cvOnClosedSurface[c] or sf.fc[t] >= 1.0:
                continue
            u = 1.0 - sf.fc[t]
            for s in range(ns + 1):
                if tau[c, s] <= 0.0:
                    continue
                vt = math.sqrt(r.ti[c] / (r.am[s] * MP)) if s < ns else \
                    math.sqrt(r.te[c] / ME)
                nu = q[t] * rmaj[t] / (u * u * u * vt * tau[c, s])
                if what == "nustarc":
                    out[c, s] = nu
                    continue
                lmin = min(v["lnn"][c, s], v["ltt"][c, s])
                if lmin != 0.0 and om[c, s] > 0.0:
                    u2 = u * u
                    out[c, s] = u2 * u2 * nu * v["wb"][c, s] * rmaj[t] / \
                        (tau[c, s] * (lmin * lmin) * om[c, s])
        return Out(out, r.texts.species_el)
    return f


formula("nustarc", NS_EL, "species_el",
        "Normalized collisionality from the collision times",
        stack=True)(_collision_ratio("nustarc"))
formula("deltabc", NS_EL, "species_el",
        "Collision to gyro-frequency ratio from the collision times",
        stack=True)(_collision_ratio("deltabc"))
formula("deltparc", NS_EL, "species_el",
        "Radial to parallel dynamics ratio from the collision times",
        stack=True)(_collision_ratio("deltparc"))
