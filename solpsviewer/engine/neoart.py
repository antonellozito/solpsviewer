"""NEOART in one flux tube (pure Python; the neo kernel does the same):
the neoclassical particle and heat fluxes of every species and charge
state for given thermodynamic forces, from the classical,
Pfirsch-Schlueter (contributions 0, 2) and banana-plateau (1) parts, 3
all but classical, 4 all. Units as NEOART: temperatures in keV,
densities in 1e19 m^-3. The literals b2pl.exe keeps in single precision
(F32) are kept so, and products added to a sum are rounded once (fma),
as b2pl.exe computes them.

The viscosity integral of a state does not depend on the forces: it is
computed once per tube (with the warnings b2pl.exe prints each time it
repeats it)."""

import math

import numpy as np

from .run import EV

fma = math.fma


def f32(x):
    return float(np.float32(x))


PI32 = f32(math.pi)                     # 4.*atan(1.) in single precision
ONE_E19 = f32(1e19)
EPSN = f32(1e-3)                        # parameter (epsn=1.e-3)
TINY = f32(1e-20)
A6 = [float(np.float32(a) / np.float32(b)) for a, b in
      ((2, 5), (-22, 105), (6, 35), (-34, 231), (166, 1287), (-82, 715))]
EVK = EV / 1000.0                       # ev/1000
EV19 = EV * 1.0e19


class Tube:
    """The plasma of one closed flux tube as NEOART sees it: nsl species
    of ncl[i] states, charges z (nsl, nz), masses m (kg), temperatures t
    (keV), densities den (1e19 m^-3), and the geometry g (bav, b2av,
    bi2a, rbt, bgradp, dpsidr, rnq, fc, gclass, fm, r2i)."""

    def __init__(self, ncl, z, m, t, den, g):
        self.ncl, self.z, self.m, self.t, self.den, self.g = \
            ncl, z, m, t, den, g
        self.nsl = len(ncl)
        self._collisions()
        self.visc = self.bp = self.ps = None
        self.warnings = ""

    def states(self):
        for i in range(self.nsl):
            for j in range(self.ncl[i]):
                yield i, j

    # ------------------------------------------------------ collisions
    def _collisions(self):
        """colxi: ntau and the weights xi; menn: la, lab."""
        nsl, ncl, z, den, t, m = self.nsl, self.ncl, self.z, self.den, \
            self.t, self.m
        dene = 0.0
        for i in range(nsl):
            if z[i, 0] < 0.0:
                dene = den[i, 0]
        if dene == 0.0:
            for i, j in self.states():
                dene = fma(den[i, j], z[i, j], dene)
        ld = math.log(0.1 * dene)
        ntau = np.zeros((nsl, nsl))
        for i in range(nsl):
            for j in range(nsl):
                ei, ej = z[i, 0] < 0.0, z[j, 0] < 0.0
                if ei and ej:
                    lnab = fma(-0.5, ld, 14.9) + math.log(t[i])
                elif ei:
                    lnab = fma(-0.5, ld, 15.2) + math.log(t[i])
                elif ej:
                    lnab = fma(-0.5, ld, 15.2) + math.log(t[j])
                else:
                    lnab = fma(1.5, math.log(0.5 * (t[i] + t[j])),
                               fma(-0.5, ld, 17.3))
                s = 0.0
                for k in range(ncl[i]):
                    for kk in range(ncl[j]):
                        s = fma(den[i, k] * den[j, kk] * (z[i, k] * z[i, k]),
                                z[j, kk] * z[j, kk], s)
                ntau[i, j] = s * 8.74202e6 * lnab * \
                    math.sqrt(m[i] / (t[i] * t[i] * t[i]))
        xi = np.zeros_like(den)
        for i in range(nsl):
            s = 0.0
            for j in range(ncl[i]):
                s = fma(den[i, j], z[i, j] * z[i, j], s)
            for j in range(ncl[i]):
                xi[i, j] = den[i, j] * (z[i, j] * z[i, j]) / s
        la = np.zeros((nsl, 3, 3))
        lab = np.zeros((nsl, nsl, 3, 3))
        for i in range(nsl):
            for j in range(nsl):
                mm, nn = _menn(t[i], t[j], m[i], m[j])
                for k in range(3):
                    for l in range(3):
                        lab[i, j, k, l] = ntau[i, j] * nn[k][l]
                        la[i, k, l] = fma(ntau[i, j], mm[k][l], la[i, k, l])
        self.ntau, self.xi, self.la, self.lab = ntau, xi, la, lab

    # ------------------------------------------------------ the fluxes
    def fluxes(self, ic, ds, eparr):
        """coeff (nsl, nz, 2): particle and heat flux of each state for
        the forces ds (nsl, nz, 2) and the loop voltage eparr."""
        g = self.g
        out = np.zeros(self.den.shape + (2,))
        eparn = 1.0e-3 * g["dpsidr"] * g["r2i"] * eparr
        rd = g["rbt"] / g["dpsidr"]
        if ic in (0, 4):
            c = self._classical(ds)
            for i, j in self.states():
                for k in range(2):
                    out[i, j, k] += c[i, j, k] * g["gclass"] / \
                        (EVK * self.z[i, j] * (g["dpsidr"] * g["dpsidr"]))
        if ic in (2, 3, 4):
            c = self._pfirsch_schlueter(ds)
            f = fma(-g["b2av"], g["bi2a"], 1.0)
            for i, j in self.states():
                for k in range(2):
                    out[i, j, k] -= c[i, j, k] * f * (rd * rd) / \
                        (EVK * self.z[i, j] * g["b2av"])
        if ic in (1, 3, 4):
            c = self._banana_plateau(ds, eparn)
            for i, j in self.states():
                for k in range(2):
                    out[i, j, k] -= c[i, j, k] * (rd * rd) / \
                        (EVK * self.z[i, j] * g["b2av"])
        return out

    def _classical(self, ds):
        t, z, xi, la, lab = self.t, self.z, self.xi, self.la, self.lab
        c = np.zeros(self.den.shape + (2,))
        for i, j in self.states():
            c1 = c2 = 0.0
            for k, l in self.states():
                v = t[k] / z[k, l]
                w = v * xi[i, j] * xi[k, l]
                c1 = fma(w, fma(lab[i, k, 0, 0], ds[k, l, 0],
                                lab[i, k, 0, 1] * ds[k, l, 1]), c1)
                c2 = fma(w, fma(lab[i, k, 1, 0], ds[k, l, 0],
                                lab[i, k, 1, 1] * ds[k, l, 1]), c2)
                if k == i and l == j:
                    w = v * xi[i, j]
                    c1 = fma(w, fma(la[i, 0, 0], ds[i, j, 0],
                                    la[i, 0, 1] * ds[i, j, 1]), c1)
                    c2 = fma(w, fma(la[i, 1, 0], ds[i, j, 0],
                                    la[i, 1, 1] * ds[i, j, 1]), c2)
            c[i, j] = c1, c2
        return c

    # ------------------------------------------------- banana-plateau
    def _banana_plateau(self, dsi, epar):
        nsl, ncl, t, z, den, xi = self.nsl, self.ncl, self.t, self.z, \
            self.den, self.xi
        lab = self.lab
        if self.bp is None:
            self.bp = self._bp_matrices()
        aaa, lu, indx = self.bp
        visc = self.visc
        n = 3 * nsl
        ds = np.zeros_like(dsi)
        for i, j in self.states():
            for k in range(2):
                ds[i, j, k] = t[i] * dsi[i, j, k] / z[i, j]
        bt = [0.0] * n
        for i in range(nsl):
            for k in range(3):
                s = 0.0
                for j in range(ncl[i]):
                    s = fma(EV19 * xi[i, j] * z[i, j] * den[i, j] *
                            aaa[i, j][k][0], epar, s)
                for l in range(3):
                    for mt in range(2):
                        for j in range(ncl[i]):
                            s = fma(-(xi[i, j] * aaa[i, j][k][l] *
                                      visc[i, j][l][mt]), ds[i, j, mt], s)
                bt[i * 3 + k] = s
        bt = _lubksb(lu, indx, bt)
        c = np.zeros(den.shape + (2,))
        for i in range(nsl):
            a1 = [0.0] * 3
            for k in range(3):
                s = 0.0
                for l in range(3):
                    for j in range(nsl):
                        s = fma(lab[i, j, k, l], bt[j * 3 + l], s)
                a1[k] = s
            for j in range(ncl[i]):
                v = visc[i, j]
                upar = [0.0] * 3
                for k in range(3):
                    s = 0.0
                    for l in range(3):
                        a2 = fma(v[l][0], ds[i, j, 0], 0.0)
                        a2 = fma(v[l][1], ds[i, j, 1], a2)
                        s = fma(aaa[i, j][k][l],
                                fma(xi[i, j], a1[l], -a2), s)
                    upar[k] = fma(aaa[i, j][k][0] * EV19 * z[i, j] *
                                  den[i, j], epar, s)
                for mt in range(2):
                    upar[mt] = upar[mt] + ds[i, j, mt]
                c1 = c2 = 0.0
                for mt in range(3):
                    c1 = fma(v[0][mt], upar[mt], c1)
                    c2 = fma(v[1][mt], upar[mt], c2)
                c[i, j] = c1, c2
        return c

    def _bp_matrices(self):
        """The parts of the banana-plateau solution that do not depend
        on the forces: the viscosities, the inverse of each state's
        friction-viscosity matrix and the LU of the coupled system."""
        nsl, ncl, xi = self.nsl, self.ncl, self.xi
        la, lab = self.la, self.lab
        self._viscosities()
        visc = self.visc
        aaa = {}
        for i, j in self.states():
            a = [[fma(-xi[i, j], la[i, k, l], visc[i, j][k][l])
                  for l in range(3)] for k in range(3)]
            lu, indx = _ludcmp(a)
            inv = [[0.0] * 3 for _ in range(3)]
            for k in range(3):
                col = [1.0 if q == k else 0.0 for q in range(3)]
                col = _lubksb(lu, indx, col)
                for q in range(3):
                    inv[q][k] = col[q]
            aaa[i, j] = inv
        n = 3 * nsl
        ainv = [[1.0 if p == q else 0.0 for q in range(n)] for p in range(n)]
        for i in range(nsl):
            akp = [[0.0] * 3 for _ in range(3)]
            for k in range(3):
                for l in range(3):
                    s = 0.0
                    for j in range(ncl[i]):
                        s = fma(xi[i, j] * xi[i, j], aaa[i, j][k][l], s)
                    akp[k][l] = s
            for j in range(nsl):
                for k in range(3):
                    for l in range(3):
                        s = ainv[i * 3 + k][j * 3 + l]
                        for mt in range(3):
                            s = fma(-akp[k][mt], lab[i, j, mt, l], s)
                        ainv[i * 3 + k][j * 3 + l] = s
        lu, indx = _ludcmp(ainv)
        return aaa, lu, indx

    def _viscosities(self):
        """viscos of every state (and the warnings of b2pl.exe for one
        banana-plateau call)."""
        self.visc, text = {}, []
        for i, j in self.states():
            self.visc[i, j], w = _viscosity(self, i, j)
            text.append(w)
        self.warnings = "".join(text)

    # ----------------------------------------------- Pfirsch-Schlueter
    def _pfirsch_schlueter(self, ds):
        nsl, ncl, t, z, den, xi = self.nsl, self.ncl, self.t, self.z, \
            self.den, self.xi
        la, lab = self.la, self.lab
        if self.ps is None:
            self.ps = self._ps_matrices()
        ha, rm, rmo, rmoo, rmoi, dv, ev, fv, lu, indx = self.ps
        n2 = 2 * nsl
        uaio = np.zeros(den.shape + (3,))
        for i, j in self.states():
            for k in range(2):
                uaio[i, j, k] = t[i] * ds[i, j, k] / z[i, j]
        uo = np.zeros((nsl, 3))
        uoo = np.zeros((nsl, 3))
        for i in range(nsl):
            for k in range(3):
                s1 = s2 = 0.0
                for n in range(ncl[i]):
                    s1 = fma(xi[i, n], uaio[i, n, k], s1)
                    s2 = s2 + xi[i, n] * xi[i, n] * uaio[i, n, k] / den[i, n]
                uo[i, k], uoo[i, k] = s1, s2
        sor = np.zeros(den.shape + (2,))
        for i, j in self.states():
            r = xi[i, j] / den[i, j]
            for k in range(2):
                s = 0.0
                for l in range(3):
                    for mt in range(2):
                        s = fma(-(r * rm[i, j, k, mt] * ha[i, mt, l]),
                                uaio[i, j, l], s)
                        for n in range(nsl):
                            s = fma(rm[i, j, k, mt],
                                    fma(r * ev[i, n, mt, l], uo[n, l],
                                        fma(fv[i, n, mt, l], uo[n, l],
                                            dv[i, n, mt, l] * uoo[n, l])), s)
                sor[i, j, k] = s
        soro = np.zeros((nsl, 2))
        soroo = np.zeros((nsl, 2))
        for i in range(nsl):
            for k in range(2):
                s1 = s2 = 0.0
                for j in range(ncl[i]):
                    s1 = fma(xi[i, j], sor[i, j, k], s1)
                    s2 = s2 + xi[i, j] * xi[i, j] * sor[i, j, k] / den[i, j]
                soro[i, k], soroo[i, k] = s1, s2
        b = [0.0] * n2
        for i in range(nsl):
            for k in range(2):
                s = soro[i, k]
                for n in range(nsl):
                    for mt in range(2):
                        for nt in range(2):
                            p = rmo[i, k, mt] * dv[i, n, mt, nt + 1]
                            s = fma(p, soroo[n, nt], s)
                            for kt in range(2):
                                for lt in range(2):
                                    s = fma(-(p * rmoo[n, nt, kt] *
                                              rmoi[n, kt, lt]),
                                            soro[n, lt], s)
                b[2 * i + k] = s
        b = _lubksb(lu, indx, b)
        uai = np.zeros(den.shape + (3,))
        for i, j in self.states():
            r = xi[i, j] / den[i, j]
            for k in range(2):
                s = sor[i, j, k]
                for mt in range(2):
                    for nt in range(2):
                        s = fma(rm[i, j, k, mt] * rmoi[i, mt, nt],
                                b[2 * i + nt] - soro[i, nt], s)
                for kt in range(2):
                    for lt in range(2):
                        d1 = r if kt == lt else 0.0
                        for mt in range(2):
                            d1 = fma(-rmoi[i, kt, mt], rmoo[i, mt, lt], d1)
                        for mt in range(2):
                            for n in range(nsl):
                                s = fma(rm[i, j, k, kt] * d1 *
                                        ev[i, n, lt, mt + 1],
                                        b[2 * n + mt], s)
                uai[i, j, k + 1] = s
        usolo = np.zeros((nsl, 3))
        for i, j in self.states():
            uai[i, j, 0] = uaio[i, j, 0]
            uai[i, j, 1] = uai[i, j, 1] + uaio[i, j, 1]
            usolo[i] = uo[i, 0], uo[i, 1] + b[2 * i], b[2 * i + 1]
        c = np.zeros(den.shape + (2,))
        for i in range(nsl):
            f1 = f2 = 0.0
            for j in range(nsl):
                for k in range(3):
                    f1 = fma(lab[i, j, 0, k], usolo[j, k], f1)
                    f2 = fma(lab[i, j, 1, k], usolo[j, k], f2)
            for j in range(ncl[i]):
                c1 = c2 = 0.0
                for k in range(3):
                    c1 = fma(xi[i, j], la[i, 0, k] * uai[i, j, k], c1)
                    c2 = fma(xi[i, j], la[i, 1, k] * uai[i, j, k], c2)
                c[i, j] = fma(xi[i, j], f1, c1), fma(xi[i, j], f2, c2)
        return c


    def _ps_matrices(self):
        """The parts of the Pfirsch-Schlueter solution that do not
        depend on the forces, with the LU of its coupled system."""
        nsl, ncl, t, den, xi, m = self.nsl, self.ncl, self.t, self.den, \
            self.xi, self.m
        la, lab, ntau = self.la, self.lab, self.ntau
        a1, a2 = 4.0 / 25.0, 16.0 / 175.0
        a3 = (8.0 / 35.0) ** 2
        rnq = self.g["rnq"]
        lg = -1.0 / (rnq * rnq)
        pab = np.zeros((nsl, nsl, 2, 2))
        qab = np.zeros((nsl, nsl, 2, 2))
        for i in range(nsl):
            for j in range(nsl):
                pab[i, j], qab[i, j] = _penq(t[i], t[j], m[i], m[j])
        kab = np.zeros((nsl, nsl, 2, 2))
        oa = np.zeros((nsl, 2, 2))
        for i in range(nsl):
            d1 = 1.0 / t[i]
            for j in range(nsl):
                d2 = 1.0 / t[j]
                nt, p, q = ntau[i, j], pab[i, j], qab[i, j]
                p11 = a1 * d1 * 1.0 * nt * p[0, 0]
                kab[i, j, 0, 0] = -p11
                kab[i, j, 0, 1] = -(a2 * d2 * 1.0 * nt * q[0, 1])
                p21 = a2 * d1 * 1.0 * nt * (p[1, 0] + p[0, 0])
                kab[i, j, 1, 0] = p21
                kab[i, j, 1, 1] = a3 * d2 * nt * 1.0 * \
                    fma(1.0, q[0, 1], q[1, 1])
                oa[i, 0, 0] = oa[i, 0, 0] + p11
                oa[i, 0, 1] = fma(-(a2 * d1 * 1.0 * nt), p[0, 1], oa[i, 0, 1])
                oa[i, 1, 0] = oa[i, 1, 0] - p21
                oa[i, 1, 1] = fma(a3 * d1 * nt * 1.0,
                                  fma(1.0, p[0, 1], p[1, 1]), oa[i, 1, 1])
        ha = np.zeros((nsl, 2, 3))
        for i in range(nsl):
            for k in range(2):
                for l in range(3):
                    s = 0.0
                    for jj in range(2):
                        s = fma(-oa[i, k, jj], la[i, jj + 1, l], s)
                    ha[i, k, l] = s
        rm = np.zeros(den.shape + (2, 2))
        for i in range(nsl):
            h = ha[i]
            da = fma(h[0, 1], h[1, 2], -(h[0, 2] * h[1, 1]))
            ta = h[0, 1] + h[1, 2]
            lga = lg * m[i] * (EV * 1000.0 * 1.0e38)
            for j in range(ncl[i]):
                r = xi[i, j] / den[i, j]
                r2 = r * r
                dnom = r / fma(r2 * r2, da, fma(lga, lga, r2 * lga * ta))
                rm[i, j, 0, 0] = dnom * fma(r2, h[1, 2], lga)
                rm[i, j, 0, 1] = -(dnom * r2 * h[0, 2])
                rm[i, j, 1, 0] = -(dnom * r2 * h[1, 1])
                rm[i, j, 1, 1] = dnom * fma(r2, h[0, 1], lga)
        gk = np.zeros(nsl)
        rmo = np.zeros((nsl, 2, 2))
        rmoo = np.zeros((nsl, 2, 2))
        rmooo = np.zeros((nsl, 2, 2))
        for i in range(nsl):
            for j in range(ncl[i]):
                d1 = xi[i, j] * xi[i, j] / den[i, j]
                d2 = xi[i, j] * d1 / den[i, j]
                gk[i] += d1
                for k in range(2):
                    for l in range(2):
                        rmo[i, k, l] = fma(xi[i, j], rm[i, j, k, l],
                                           rmo[i, k, l])
                        rmoo[i, k, l] = fma(d1, rm[i, j, k, l], rmoo[i, k, l])
                        rmooo[i, k, l] = fma(d2, rm[i, j, k, l],
                                             rmooo[i, k, l])
        rmoi = np.zeros((nsl, 2, 2))
        for i in range(nsl):
            r = rmo[i]
            dnom = 1.0 / fma(r[0, 0], r[1, 1], -(r[0, 1] * r[1, 0]))
            rmoi[i] = [[dnom * r[1, 1], -dnom * r[0, 1]],
                       [-dnom * r[1, 0], dnom * r[0, 0]]]
        dv = np.zeros((nsl, nsl, 2, 3))
        ev = np.zeros((nsl, nsl, 2, 3))
        fv = np.zeros((nsl, nsl, 2, 3))
        for i in range(nsl):
            for j in range(nsl):
                for k in range(2):
                    for l in range(3):
                        sd = se = sf = 0.0
                        for mm in range(2):
                            sd = fma(kab[i, j, k, mm], la[j, mm + 1, l], sd)
                            se = fma(oa[i, k, mm], lab[i, j, mm + 1, l], se)
                            for n in range(nsl):
                                sf = fma(gk[n] * kab[i, n, k, mm],
                                         lab[n, j, mm + 1, l], sf)
                        dv[i, j, k, l], ev[i, j, k, l], fv[i, j, k, l] = \
                            sd, se, sf
        n2 = 2 * nsl
        aaa = [[0.0] * n2 for _ in range(n2)]
        for i in range(nsl):
            for j in range(nsl):
                for k in range(2):
                    for l in range(2):
                        d1 = d2 = 0.0
                        for n in range(2):
                            d1 = fma(rmoo[i, k, n], ev[i, j, n, l + 1],
                                     fma(rmo[i, k, n], fv[i, j, n, l + 1],
                                         d1))
                            for mt in range(2):
                                for nt in range(2):
                                    d2 = fma(rmo[i, k, n] * dv[i, j, n, mt + 1]
                                             * rmoo[j, mt, nt],
                                             rmoi[j, nt, l], d2)
                        a = -d1 - d2
                        d1 = 0.0
                        for n in range(nsl):
                            for kt in range(2):
                                for lt in range(2):
                                    for mt in range(2):
                                        d2 = 0.0
                                        for nt in range(2):
                                            for ms in range(2):
                                                d2 = fma(rmoo[n, lt, nt] *
                                                         rmoi[n, nt, ms],
                                                         rmoo[n, ms, mt], d2)
                                        d2 = rmooo[n, lt, mt] - d2
                                        d1 = fma(rmo[i, k, kt] *
                                                 dv[i, n, kt, lt + 1] * d2,
                                                 ev[n, j, mt, l + 1], d1)
                        aaa[2 * i + k][2 * j + l] = a - d1
        for i in range(n2):
            aaa[i][i] = aaa[i][i] + 1.0
        lu, indx = _ludcmp(aaa)
        return ha, rm, rmo, rmoo, rmoi, dv, ev, fv, lu, indx


# ---------------------------------------------------------------- helpers
def _menn(ta, tb, ma, mb):
    """The friction matrices mm, nn of two species (Hirshman-Sigmar)."""
    tab = ta / tb
    mab = ma / mb
    x = mab / tab
    x2 = x * x
    p15, p25 = math.pow(1.0 + x, 1.5), math.pow(1.0 + x, 2.5)
    p35, p45 = math.pow(1.0 + x, 3.5), math.pow(1.0 + x, 4.5)
    m11 = -(1.0 + mab) / p15
    m12 = 1.5 * (1 + mab) / p25
    m22 = -fma(7.5, x2, fma(4.0, x, 3.25)) / p25
    m13 = -(15.0 * (1.0 + mab) / (8.0 * p35))
    m23 = fma(15.75, x2, fma(6.0, x, 69.0 / 16.0)) / p35
    m33 = -(fma(28.0, x2 * x, fma(17.0, x, 433.0 / 64.0) + 459.0 * x2 / 8.0)
            + 175.0 * (x2 * x2) / 8.0) / p45
    mm = [[m11, m12, m13], [m12, m22, m23], [m13, m23, m33]]
    n23 = -(225.0 * tab * x2 / (16.0 * p35))
    nn = [[-m11, -(x * m12), -(x2 * m13)],
          [-m12, 6.75 * math.sqrt(mab * x) / p25, n23],
          [-m13, n23 / (x * tab), 2625.0 * math.sqrt(tab) * x2 / (64.0 * p45)]]
    return mm, nn


def _penq(ta, tb, ma, mb):
    tab = ta / tb
    mab = ma / mb
    x = mab / tab
    p = np.zeros((2, 2))
    q = np.zeros((2, 2))
    p[0, 0] = -(3.0 * mab / math.pow(1 + x, 1.5))
    p[0, 1] = -(4.5 * x / math.pow(1 + x, 2.5))
    p[1, 0] = p[0, 1]
    p[1, 1] = -(3 * x * fma(2.5, x * x, fma(2.0, x, 3.25)) /
                math.pow(1 + x, 3.5))
    q[0, 0] = -p[0, 0] / tab
    q[0, 1] = -(x * p[0, 1])
    q[1, 0] = -p[0, 1]
    q[1, 1] = 45.0 * (x * x) / (4.0 * math.pow(1 + x, 3.5))
    return p, q


def _ludcmp(a):
    """Crout LU with partial pivoting (rows scaled by their largest
    element) of the list of lists a: (lu, pivots)."""
    n = len(a)
    a = [row[:] for row in a]
    vv = []
    for i in range(n):
        big = max(abs(v) for v in a[i])
        if big == 0.0:
            raise RuntimeError("singular matrix in ludcmp")
        vv.append(1.0 / big)
    indx = [0] * n
    for j in range(n):
        for i in range(j):
            s = a[i][j]
            for k in range(i):
                s = fma(-a[i][k], a[k][j], s)
            a[i][j] = s
        big, imax = 0.0, j
        for i in range(j, n):
            s = a[i][j]
            for k in range(j):
                s = fma(-a[i][k], a[k][j], s)
            a[i][j] = s
            d = vv[i] * abs(s)
            if d >= big:
                imax, big = i, d
        if j != imax:
            a[imax], a[j] = a[j], a[imax]
            vv[imax] = vv[j]
        indx[j] = imax
        if a[j][j] == 0.0:
            a[j][j] = TINY
        if j != n - 1:
            d = 1.0 / a[j][j]
            for i in range(j + 1, n):
                a[i][j] = a[i][j] * d
    return a, indx


def _lubksb(a, indx, b):
    n = len(a)
    b = list(b)
    ii = -1
    for i in range(n):
        ll = indx[i]
        s = b[ll]
        b[ll] = b[i]
        if ii != -1:
            for j in range(ii, i):
                s = fma(-a[i][j], b[j], s)
        elif s != 0.0:
            ii = i
        b[i] = s
    for i in range(n - 1, -1, -1):
        s = b[i]
        for j in range(i + 1, n):
            s = fma(-a[i][j], b[j], s)
        b[i] = s / a[i][i]
    return b


def _collision_rates(tube, s, c, x):
    """viscol: the deflection and energy scattering rates of state c of
    species s at speed x (in thermal speeds)."""
    t, m, ntau = tube.t, tube.m, tube.ntau
    nud = nue = 0.0
    for i in range(tube.nsl):
        xab = math.sqrt(m[s] * t[i] / (m[i] * t[s]))
        y = x / xab
        ph = math.erf(y)
        g = (ph - 2 * x * math.exp(-(y * y)) / (xab * math.sqrt(PI32))) / \
            (2 * (y * y))
        x3 = x * x * x
        nud = nud + ntau[s, i] * (ph - g) / x3
        nue = fma(ntau[s, i], -2.0 * ph / x3 +
                  4.0 * (t[s] / t[i] + 1.0 / (xab * xab)) * g / x, nue)
    d = ONE_E19 * tube.den[s, c] * m[s]
    return nud * 0.75 * math.sqrt(PI32) * tube.xi[s, c] / d, \
        nue * 0.75 * math.sqrt(PI32) * tube.xi[s, c] / d


def _viscosity(tube, s, c):
    """viscos: the viscosity matrix mu (3x3) of state c of species s by
    Simpson's rule in x, the number of points doubled from 100 until
    every element changes by less than epsn; the warnings b2pl.exe
    prints on the way."""
    g = tube.g
    t, m = tube.t, tube.m
    vth = math.sqrt(2.0 * f32(1.6e-16) * t[s] / m[s])
    bgp = abs(g["bgradp"])
    fc = g["fc"]
    ft = 1.0 - fc
    fm = g["fm"]
    muo = [[0.0] * 3 for _ in range(3)]
    nv = 100
    history = []
    vend = voorf_end(tube.den[s, c], m[s])
    while True:
        dx = float(np.float32(10.0) / np.float32(nv))
        m11 = m12 = m22 = m13 = m23 = m33 = 0.0
        for i in range(nv + 1):
            x = i * dx
            x2 = x * x
            if i == 0:
                voorf = 0.0
            else:
                nud, nue = _collision_rates(tube, s, c, x)
                ommn = vth * x * bgp
                nut = fma(3.0, nud, nue)
                kb = ft * nud / fc
                kps = 0.0
                for j in range(1, len(fm) + 1):
                    ntom = nut / (ommn * float(j))
                    if ntom < 10:
                        n2 = ntom * ntom
                        dum = fma(fma(fma(2.25, n2, 1.5), n2, 0.25) * 2 *
                                  ntom, math.atan(1 / ntom),
                                  fma(-1.5, n2, -(4.5 * (n2 * n2))))
                    else:
                        q = 1.0 / ntom
                        q = q * q
                        dum = A6[0]
                        pw = [q, q * q]
                        pw += [pw[1] * q, pw[1] * pw[1]]
                        pw += [pw[2] * pw[1]]
                        for k in range(1, 6):
                            dum = fma(A6[k], pw[k - 1], dum)
                    kps = fma(fm[j - 1], dum, kps)
                v = vth * x
                kps = kps * 1.5 * (v * v) / nut
                ktot = kb * kps / (kb + kps)
                voorf = x2 * x2 * math.exp(-x2) * ktot * dx / 3.0
            weight = 1.0 if i in (0, nv) else 2.0 * 2.0 ** (i % 2)
            wv = weight * voorf
            q = x2 - 2.5
            p = fma(0.5, x2 * x2, fma(-3.5, x2, 35.0 / 8.0))
            wvp = wv * p
            m11 = m11 + wv
            m12 = fma(wv, q, m12)
            m22 = fma(wv, q * q, m22)
            m13 = m13 + wvp
            m23 = fma(wvp, q, m23)
            m33 = fma(wv, p * p, m33)
        mu = [[m11, m12, m13], [m12, m22, m23], [m13, m23, m33]]
        mean = 0.0
        for k in range(3):
            for l in range(3):
                mu[k][l] = mu[k][l] * vend
                mean = mean + abs(mu[k][l])
        mean = mean / 9.0
        history.append(mu)
        bad = False
        for k in range(3):
            for l in range(3):
                if abs(mu[k][l] - muo[k][l]) > abs(EPSN * mu[k][l]) and \
                        abs(mu[k][l]) > EPSN * mean:
                    bad = True
        if not bad:
            return mu, viscosity_warnings(history, vend)
        muo = [row[:] for row in mu]
        nv *= 2
        if nv > 4e8:
            raise RuntimeError("No convergence in viscos")


def voorf_end(den, m):
    """The factor of the viscosity integral of a state."""
    return ONE_E19 * den * m * 8.0 / (3.0 * math.sqrt(PI32))


def viscosity_warnings(history, vend):
    """b2pl.exe's warnings of a viscosity integral, from its matrix
    after each doubling of the points (from 100)."""
    text = []
    for n in range(1, len(history)):
        mu, muo = history[n], history[n - 1]
        for k in range(3):
            for l in range(3):
                if abs(mu[k][l] - muo[k][l]) > abs(EPSN * mu[k][l]):
                    text.append(warning(k, l, (mu[k][l] - muo[k][l]) /
                                        mu[k][l] * 100.0, vend,
                                        100 * 2 ** n))
    return "".join(text)


def warning(k, l, err, voorf, nv):
    from .texts import e15_8
    return (" WARNING: refinement for viscosity integral needed\n"
            " %%err.mu(%d,%d) = %s\n voorf =%s\n nv=%12d\n"
            % (k + 1, l + 1, e15_8(err), list_real(voorf), nv))


def list_real(x):
    """A double precision number as gfortran's list-directed output
    writes it (with the blank before it)."""
    if x != 0.0 and (abs(x) < 0.1 or abs(x) >= 1e16):
        mant, exp = ("%.16E" % x).split("E")
        e = int(exp)
        s = "%sE%s%03d" % (mant, "+" if e >= 0 else "-", abs(e))
    else:
        digits = 17 - (len("%d" % int(abs(x))) if abs(x) >= 1 else 0)
        s = ("%." + str(digits) + "f") % x + "     "
    return " " + s.rjust(25)
