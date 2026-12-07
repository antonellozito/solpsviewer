"""The friction and thermal forces on the ions of the Zhdanov closure
with the analytic coefficients (21N-moment approach, V. M. Zhdanov,
Transport Processes in Multicomponent Plasma, 2002): the species grouped
in nuclei (isonuclear sequences), the coefficients per cell from the
charge-weighted densities of the nuclei, the thermal force reduced by
the flux limiter cflim(4) on open flux surfaces."""

import math

import numpy as np

from ..mesh.metric import intcell
from .arith import fma

SQ2 = math.sqrt(2.0)


class Nuclei:
    """The nuclei of the species (a new one where the rounded charge or
    mass changes), their mass, charge and the species of each charge
    state; mass ratios and reduced masses of the pairs."""

    def __init__(self, r):
        zn, am = np.rint(r.zn), np.rint(r.am)
        self.of = np.zeros(r.ns, int)
        first = [0]
        for s in range(1, r.ns):
            n = len(first) - 1
            if zn[s] != zn[first[n]] or am[s] != am[first[n]]:
                first.append(s)
            self.of[s] = len(first) - 1
        self.n = len(first)
        self.am = r.am[first]
        self.z = [int(zn[s]) for s in first]
        self.state = [{} for _ in first]
        for s in range(r.ns):
            for iz in range(int(round(r.zamin[s])),
                            int(round(r.zamax[s])) + 1):
                self.state[self.of[s]][iz] = s
        a = self.am
        self.mu = a[:, None] * a[None, :] / (a[:, None] + a[None, :])
        self.rmu = np.sqrt(self.mu)
        self.mum = self.mu / a[:, None]
        self.mdm = a[:, None] / a[None, :]

    def missing(self):
        """The first nucleus and charge without a species, or None."""
        for n in range(self.n):
            for iz in range(1, self.z[n] + 1):
                if iz not in self.state[n]:
                    return n, iz
        return None

    def charged(self, n):
        return [(iz, self.state[n][iz]) for iz in range(1, self.z[n] + 1)]


def _sums(nu, nz2n):
    """The sums over the other nuclei j of b2mod_Zzh (Z2, Z5, Z8, Z9,
    Z11 of each nucleus i), per cell."""
    m, d = nu.mum, nu.mdm
    s = np.sqrt(m)
    coef = dict(
        z2=m * s,
        z5=(1 + 16 / 13 * d + 30 / 13 * d ** 2) * m ** 2 * s,
        z8=m ** 2 * s,
        z9=(1 + 32 / 23 * d + 84 / 23 * d ** 2) * m ** 3 * s,
        z11=(1 + 1088 / 433 * d + 3672 / 433 * d ** 2 + 1792 / 433 * d ** 3
             + 1400 / 433 * d ** 4) * m ** 4 * s)
    out = {k: np.zeros(nz2n.shape) for k in coef}
    for i in range(nu.n):
        for j in range(nu.n):
            if i == j:
                continue
            rz = nz2n[:, j] / nz2n[:, i]
            for k, c in coef.items():
                out[k][:, i] = out[k][:, i] + c[i, j] * rz
    return out


def _cells_of(me):
    """For each cell the cell whose flux surface decides the limiter:
    itself inside, the inner neighbour across the first face of a guard
    cell."""
    out = np.arange(me.nCv)
    g = np.arange(me.nCi, me.nCv)
    f = me.cvFc[me.cvFcP[g, 0] - 1] - 1
    out[g] = np.minimum(me.fcCv[f, 0], me.fcCv[f, 1]) - 1
    return out


class Forces:
    """The quantities of the closure at the plasma state: per cell and
    nucleus the summed squared charge density z2n, density nal, mean
    velocity av_u, gradient of the temperature gtal; per species the
    weight Ia and gradient gt_a of its temperature; the mass-averaged
    ion velocity avm_u; the friction coefficients c_R_w and thermal
    force coefficients c_R_TA, c_R_TB."""

    def __init__(self, r, zetap, cflim4):
        from .run import MP
        from .functions import cell_gradient
        p, me = r.b2mn, r.mesh
        nu = self.nu = Nuclei(r)
        ncv, nn = me.nCv, nu.n
        na, ua = r.na, r.ua
        z2n = np.zeros((ncv, nn))
        nal = np.zeros((ncv, nn))
        for n in range(nn):
            for iz, s in nu.charged(n):
                z2n[:, n] = z2n[:, n] + iz ** 2 * na[:, s]
                nal[:, n] = nal[:, n] + na[:, s]
        ia = np.zeros((ncv, r.ns))
        av = np.zeros((ncv, nn))
        for n in range(nn):
            for iz, s in nu.charged(n):
                ia[:, s] = iz ** 2 * na[:, s] / z2n[:, n]
                av[:, n] = av[:, n] + ia[:, s] * ua[:, s]
        self.z2n, self.nal, self.ia, self.av_u = z2n, nal, ia, av
        self.avm_u = avm_u(r)
        corr = p.get_int("b2tral_zhd_corr", 1) * \
            p.get_int("b2tral_zhd_corrT", 1)
        gt = np.zeros((ncv, r.ns))
        for s in range(r.ns):
            if not r.neutral[s]:
                w = ua[:, s] - self.avm_u
                t = r.ti + corr * (r.am[s] * MP * w ** 2) / 3.0
                gt[:, s] = cell_gradient(me, t, 0) * me.cvBb[:, 0] / \
                    me.cvBb[:, 3]
        gtal = np.zeros((ncv, nn))
        for n in range(nn):
            for iz, s in nu.charged(n):
                gtal[:, n] = gtal[:, n] + na[:, s] / nal[:, n] * gt[:, s]
        self.gt_a, self.gtal = gt, gtal
        self._coefficients(r, zetap, cflim4)

    def _coefficients(self, r, zetap, cflim4):
        from .run import MP
        p, me, nu = r.b2mn, r.mesh, self.nu
        nn, mum, mdm = nu.n, nu.mum, nu.mdm
        z2n = self.z2n
        nz2n = z2n / np.sum(z2n, axis=1)[:, None]
        z = _sums(nu, nz2n)
        # the charge state corrections
        dp = (1 + 204376 * SQ2 / 160413 * z["z11"]
              + 72670 * SQ2 / 53471 * z["z5"]
              - 76728 * SQ2 / 53471 * z["z9"]
              + 360256 / 160413 * z["z5"] * z["z11"]
              - 101568 / 53471 * z["z9"] ** 2)
        tb = 31500 / 53471 * (
            559 / 420 * (1 + 6928 * SQ2 / 8385 * z["z11"])
            * (1 + 2 * SQ2 * z["z2"])
            - 139 / 420 * (1 + 184 * SQ2 / 139 * z["z9"])
            * (1 + 4 * SQ2 * z["z8"])) / dp
        hwb = 31500 / 53471 * (
            1 - 139 * SQ2 / 105 * z["z8"] - 46 * SQ2 / 105 * z["z9"]
            + 1732 * SQ2 / 1575 * z["z11"] + 559 * SQ2 / 210 * z["z2"]
            - 368 / 105 * z["z8"] * z["z9"]
            + 6928 / 1575 * z["z2"] * z["z11"]) / dp
        rwb = 17080 / 53471 * (
            1 + 276 * SQ2 / 61 * z["z9"] + 417 * SQ2 / 61 * z["z2"]
            - 590 * SQ2 / 61 * z["z8"] - 130 * SQ2 / 61 * z["z5"]
            + 1104 / 61 * z["z2"] * z["z9"]
            - 1040 / 61 * z["z5"] * z["z8"]) / dp
        # wb[c, j, i]: the friction correction of nucleus i on j
        wb = (1 - 0.6 * mum.T[None] * hwb[:, None, :]
              + 3 / 14 * mum.T[None] ** 2 * rwb[:, None, :])
        # the analytic thermal force and velocity coefficients
        delta = (1 + 433 * SQ2 / 288 * z["z11"] + 65 * SQ2 / 32 * z["z5"]
                 - 23 * SQ2 / 16 * z["z9"]
                 + 5629 / 1152 * z["z5"] * z["z11"]
                 - 529 / 128 * z["z9"] ** 2)
        m15 = mum * np.sqrt(mum)
        ta = 25 * SQ2 / 16 * m15[None] * (
            1.5 + 433 * SQ2 / 240 * z["z11"][:, :, None]
            - 0.5 * mum[None] * (1 + 23 * SQ2 / 8 * z["z9"])[:, :, None]) \
            / delta[:, :, None]
        hta = 125 / 32 * (1 + 433 * SQ2 / 360 * z["z11"]) / delta
        ratio = nz2n[:, None, :] / nz2n[:, :, None]     # [c, i, j]: j / i
        hwa = np.transpose(ta * ratio, (0, 2, 1))       # [c, j, i]
        rwa = np.transpose(
            -35 * SQ2 / 24 * m15[None] * (
                -1.5 - 69 * SQ2 / 16 * z["z9"][:, :, None]
                + 2.5 * mum[None]
                * (1 + 13 * SQ2 / 8 * z["z5"])[:, :, None])
            / delta[:, :, None] * ratio, (0, 2, 1))
        if p.get_int("b2tral_zh_analyt_mdf", 0) == 1:
            off = (mdm > 1.0).T[None]
            hwa = np.where(off, 0.0, hwa)
            rwa = np.where(off, 0.0, rwa)
        # the flux limit of the thermal force (open surfaces)
        amti = nu.am[None, :] * MP / r.ti[:, None]
        lim = np.ones((me.nCv, nn))
        limb = np.ones((me.nCv, nn))
        cells = _cells_of(me)
        if cflim4 != 0.0:
            gamma = p.get_real("b2tlc0_gamma", 2.0)
            t0 = (zetap / MP)[:, None] * (
                self.nal / z2n ** 2 * np.sqrt(2.0 / nu.am)[None]
                * np.abs(hta * self.gtal))
            t1 = p.get_real("b2tral_zhflcorr", 3.0) * cflim4 / \
                np.sqrt(amti)
            with np.errstate(divide="ignore", invalid="ignore"):
                fl = 1.0 / (1.0 + (t0 / t1) ** gamma) ** (1.0 / gamma)
                flb = 0.5 + 0.5 * np.tanh(10.0 * (t1 / t0 - 1.0))
            open_ = ~np.asarray(me.cvOnClosedSurface)[cells]
            lim[open_], limb[open_] = fl[open_], flb[open_]
        tfa = ta * lim[:, :, None] * _thermal_switches(p, nn)[None]
        rta = -np.transpose(tfa, (0, 2, 1)) * (
            nz2n[:, :, None] / nz2n[:, None, :])
        diag = np.zeros((me.nCv, nn))
        for k in range(nn):
            diag = diag + tfa[:, :, k] * ratio[:, :, k]
        idx = np.arange(nn)
        rta[:, idx, idx] = rta[:, idx, idx] + diag
        self.c_R_TA = rta
        self.c_R_TB = limb * tb
        self.c_R_w = _friction(p, nu, z2n, hwa, rwa, wb)

    def friction(self, s, coef):
        """(c0, c1): the ion friction force on species s is c0 + c1 ua."""
        nu = self.nu
        b = nu.of[s]
        t1 = np.zeros(len(coef))
        t0 = np.zeros(len(coef))
        for n in range(nu.n):
            w = self.z2n[:, n] * nu.rmu[n, b]
            t1 = fma(w, self.c_R_w[:, n, b], t1)
            t0 = fma(w * self.c_R_w[:, n, b], self.av_u[:, n], t0)
        return coef * t0, -coef * t1

    def thermal(self, r, s, zhcscorr):
        """The ion thermal force on species s."""
        nu = self.nu
        b = nu.of[s]
        d = np.zeros(r.mesh.nCv)
        for n in range(nu.n):
            d = fma(self.nal[:, n] * self.c_R_TA[:, b, n], self.gtal[:, n],
                    d)
        out = -self.ia[:, s] * d
        if zhcscorr == 1:
            nb = self.nal[:, b]
            out = fma(-(self.c_R_TB[:, b] * nb), fma(
                -self.ia[:, s], self.gtal[:, b],
                r.na[:, s] / nb * self.gt_a[:, s]), out)
        return out


def _thermal_switches(p, nn):
    """b2tral_zh_tf_toff: '1' turns off the thermal force between a pair
    of nuclei, the pairs from the last one down."""
    n = max(1, (nn * (nn + 1)) // 2 - nn)
    text = p.params.get("b2tral_zh_tf_toff", "0" * n).ljust(n)
    on = np.ones((nn, nn))
    if nn > 1:
        i, j = nn - 1, nn - 2
        for k in range(n, 0, -1):
            v = 0.0 if text[k - 1] == "1" else 1.0
            on[i, j] = on[j, i] = v
            j -= 1
            if j == -1:
                i -= 1
                j = i - 1
    return on


def _friction(p, nu, z2n, hwa, rwa, wb):
    """b2trfr: the friction coefficients [c, j, i] from the velocity
    coefficients and the charge state correction wb."""
    nn, mum, rmu = nu.n, nu.mum, nu.rmu
    rel = 3.0 / 14.0
    ncv = z2n.shape[0]
    wa = np.empty((ncv, nn, nn))
    for i in range(nn):
        for j in range(nn):
            a1 = a2 = a3 = np.zeros(ncv)
            for k in range(nn):
                if k != i:
                    t = (rmu[i, k] / rmu[i, j]) * (z2n[:, k] / z2n[:, j])
                    a1 = a1 - mum[i, k] * t * (
                        0.6 * hwa[:, j, i] - rel * mum[i, k] * rwa[:, j, i])
                    a2 = a2 + mum[k, i] * t * (
                        0.6 * hwa[:, j, k] - rel * mum[k, i] * rwa[:, j, k])
                a3 = a3 - mum[j, i] * (
                    0.6 * hwa[:, k, j] - rel * mum[j, i] * rwa[:, k, j])
            wa[:, j, i] = 1 + a1 + a2 + a3
    w = wa.copy()
    for i in range(nn):
        if p.get_int("b2tral_zhcscorr", 1) == 1:
            t = np.zeros(ncv)
            for k in range(nn):
                t = t + (rmu[i, k] / rmu[i, i]) * (z2n[:, k] / z2n[:, i]) \
                    * (wb[:, k, i] - wa[:, k, i])
            w[:, i, i] = w[:, i, i] + t
        else:
            w[:, i, i] = 1.0
    return w


def avm_u(r):
    """The mass-averaged parallel velocity of the ions."""
    rho = np.zeros(r.mesh.nCv)
    out = np.zeros(r.mesh.nCv)
    for s in range(r.ns):
        if not r.neutral[s]:
            w = r.am[s] * r.na[:, s]
            rho = rho + w
            out = out + w * r.ua[:, s]
    return out / rho


def luc_weights(r):
    """f_luc_sg brought to the cells."""
    return intcell(r.mesh, r.mesh.intcellP, r.f_luc_sg)
