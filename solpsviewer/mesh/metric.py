"""The grid quantities B2.5 computes at the start from b2fgmtry and the
code parameters of b2mn.dat, before any plasma value (the metric part of
its geometry set-up): interpolation weights to faces and vertices, cell
and face widths in the third direction, the poloidal cell width, unit
vectors along B on faces, 1/B^2, the diamagnetic B factor, connection
lengths and the sign of the poloidal field. Computed once per mesh, on
first use, in double precision and in B2.5's order of summation. The
loops run in the mesh kernels when they are built (solpsviewer.kernels),
with the same results."""

import math

import numpy as np

from .. import kernels

_fma = np.frompyfunc(math.fma, 3, 1)


def lists(P):
    """(owner, pos) of a pointer table P (n, 2) of 1-based (start,
    count): the 0-based owner and list position of every entry, in the
    order of a loop over the owners and their entries."""
    counts = np.asarray(P[:, 1], int)
    starts = np.asarray(P[:, 0], int) - 1
    owner = np.repeat(np.arange(len(P)), counts)
    before = np.cumsum(counts) - counts
    pos = np.arange(counts.sum()) - np.repeat(before, counts) + \
        np.repeat(starts, counts)
    return owner, pos


def summed(owner, values, n):
    """Sums of values by owner, each one added in turn from zero."""
    out = np.zeros(n)
    np.add.at(out, owner, values)
    return out


def fma(a, b, c):
    """a*b + c in one rounding, as B2.5's compiled sums of products."""
    return np.asarray(_fma(a, b, c), float)


def intface(m, centre, weights=None):
    """Cell values to faces, weighted by the far cell's share of the
    weights (nFc, 2), fcVol without them."""
    c = np.asarray(centre, float)
    w = metric(m).fcVol if weights is None else weights
    k = kernels.load("mesh")
    if k is not None:
        out = k.intface(m.fcCv, w, c.reshape(len(c), -1))
        return out[:, 0] if c.ndim == 1 else out
    a, b = m.fcCv[:, 0] - 1, m.fcCv[:, 1] - 1
    if c.ndim == 1:
        return fma(w[:, 0], c[b], w[:, 1] * c[a]) / (w[:, 0] + w[:, 1])
    return fma(w[:, :1], c[b], w[:, 1:] * c[a]) / (w[:, :1] + w[:, 1:])


def intvertex(m, centre, vxvol=None):
    """Cell values (nCv,) or (nCv, k) to the vertices: weighted by
    1/vxVol of each (vertex, cell) pair."""
    g = metric(m)
    vxvol = g.vxVol if vxvol is None else vxvol
    c = np.asarray(centre, float)
    k = kernels.load("mesh")
    if k is not None:
        out = k.intvertex(m.vxCvP, m.vxCv, vxvol, c.reshape(len(c), -1))
        return out[:, 0] if c.ndim == 1 else out
    owner, pos = g.vx_lists
    cells = m.vxCv[pos] - 1
    inv = 1.0 / vxvol[pos]
    vsum = summed(owner, inv, m.nVx)
    if c.ndim == 1:
        return summed(owner, c[cells] / vxvol[pos], m.nVx) / (vsum + 1e-30)
    out = np.empty((m.nVx, c.shape[1]))
    for k in range(c.shape[1]):
        out[:, k] = summed(owner, c[cells, k] / vxvol[pos], m.nVx) / \
            (vsum + 1e-30)
    return out


def intcell(m, weights, face):
    """Face values to cells, weighted by a per-(cell, face) weight list
    (intcellP for the poloidal, intcellR for the radial direction); the
    weighted values added in list order, each product fused."""
    k = kernels.load("mesh")
    if k is not None:
        return k.intcell(m.cvFcP, m.cvFc, weights, face)
    g = metric(m)
    owner, pos = g.cv_lists
    w = np.asarray(weights, float)[pos]
    f = np.asarray(face, float)[m.cvFc[pos] - 1]
    wsum = summed(owner, w, m.nCv)
    out = np.zeros(m.nCv)
    for sel in g.cv_ranks:
        o = owner[sel]
        out[o] = fma(f[sel], w[sel], out[o])
    return out / wsum


def gradient(m, centre, direction):
    """The face difference of cell values along direction 0 (poloidal,
    diff_p) or 1 (radial, diff_r): the difference of the two cells by
    fcQalf plus the difference of the vertex values (intvertex) by the
    face's cell widths over its length and fcQbet of the other
    direction."""
    c = np.asarray(centre, float)
    k = kernels.load("mesh")
    if k is not None:
        return k.face_difference(direction, m.fcCv, m.fcVx, m.fcQalf,
                                 m.fcQbet, m.fcHc, m.fcHt, m.vxCvP, m.vxCv,
                                 metric(m).vxVol, c)
    v = intvertex(m, c)
    a, b = m.fcCv[:, 0] - 1, m.fcCv[:, 1] - 1
    va, vb = m.fcVx[:, 0] - 1, m.fcVx[:, 1] - 1
    side = (v[vb] - v[va]) * (m.fcHc[:, 0] + m.fcHc[:, 1]) / m.fcHt * \
        m.fcQbet[:, 1 - direction]
    return fma(c[b] - c[a], m.fcQalf[:, direction], side)


def div(m, flux):
    """Divergence of a face flux (nFc, 2): both components out of cell 1
    and into cell 2, added face by face in B2.5's order."""
    k = kernels.load("mesh")
    if k is not None:
        return k.div(m.fcCv, m.cvFcP, m.cvFc, flux[:, :, None])[:, 0]
    a, b = m.fcCv[:, 0] - 1, m.fcCv[:, 1] - 1
    f0, f1 = flux[:, 0], flux[:, 1]
    cells = np.stack([a, a, b, b], axis=1).ravel()
    values = np.stack([f0, f1, -f0, -f1], axis=1).ravel()
    out = np.zeros(m.nCv)
    np.add.at(out, cells, values)
    return out


class Metric:
    def __init__(self, m):
        p = m.b2mn
        self.cv_lists = lists(m.cvFcP)
        # the entries of the cell lists by their place in the list
        n = np.asarray(m.cvFcP[:, 1], int)
        rank = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        self.cv_ranks = [rank == k for k in range(int(n.max()))]
        self.vx_lists = lists(m.vxCvP)
        self._weights(m, p)
        self._fields(m)
        self._widths(m, p)
        self._connection(m, p)
        self._sign(m)

    # ------------------------------------------------ interpolation
    def _weights(self, m, p):
        style = p.get_int("b2mndr_fcVol_style", 0)
        if style == 0:
            self.fcVol = 0.5 * m.cvVol[m.fcCv - 1]
        elif style == 1:
            self.fcVol = np.full((m.nFc, 2), 0.5)
        else:
            raise ValueError("wrong value of b2mndr_fcVol_style")
        k = kernels.load("mesh")
        if k is not None:
            self.cvFpsi, self.dpsi = k.cell_psi(m.cvVxP, m.cvVx, m.vxFpsi)
        else:
            owner, pos = lists(m.cvVxP)
            psi = m.vxFpsi[m.cvVx[pos] - 1]
            first = np.cumsum(m.cvVxP[:, 1]) - m.cvVxP[:, 1]
            hi = np.maximum.reduceat(psi, first)
            lo = np.minimum.reduceat(psi, first)
            self.cvFpsi = 0.5 * (hi + lo)
            self.dpsi = np.abs(hi - lo)
        self.fcFpsi = 0.5 * (m.vxFpsi[m.fcVx[:, 0] - 1] +
                             m.vxFpsi[m.fcVx[:, 1] - 1])
        self.vxVol = self._vertex_weights(m, p.get_int("b2mndr_vxVol_style",
                                                       2))

    def _vertex_weights(self, m, style):
        if style not in range(12):
            raise ValueError("wrong value of b2mndr_vxVol_style")
        k = kernels.load("mesh")
        if k is not None:
            return k.vertex_weights(style, m.nCi, int(m.vxCvP[:, 1].sum()),
                                    m.vxCvP, m.vxCv, m.cvVxP,
                                    m.cvVol, m.cvX, m.cvY, m.vxX, m.vxY,
                                    self.cvFpsi, m.vxFpsi, self.dpsi)
        owner, pos = self.vx_lists
        cell = m.vxCv[pos] - 1
        inner = cell < m.nCi
        nvc = m.cvVxP[cell, 1].astype(float)        # vertices of the cell
        ncv = m.vxCvP[owner, 1]                      # cells of the vertex
        vol = m.cvVol[cell]
        dist = np.sqrt((m.cvX[cell] - m.vxX[owner]) ** 2 +
                       (m.cvY[cell] - m.vxY[owner]) ** 2)
        diff = self.cvFpsi[cell] - m.vxFpsi[owner]
        up, down = diff > 0, diff < 0
        eq = ~(up | down)
        n_up = summed(owner, up.astype(float), m.nVx)[owner]
        n_down = summed(owner, down.astype(float), m.nVx)[owner]
        n_eq = summed(owner, eq.astype(float), m.nVx)[owner]
        w = np.empty(len(pos))
        if style == 0:
            w = (1.0 / nvc) * vol
        elif style == 1:
            w = np.where(inner, 1.0 / nvc, (1.0 / nvc) * vol)
        elif style in (2, 7, 8):
            w = np.where(up, 2.0 * n_up, np.where(down, 2.0 * n_down, n_eq))
            w = np.where(inner, w, 0.25e-3 if style == 2 else 0.25e-3 * dist)
        elif style == 3:
            w = np.ones(len(pos))
        elif style in (4, 6):
            w = np.where(inner, 0.25, 0.25e-3)
            three = ncv == 3
            w = np.where(three & inner, np.where(nvc == 5, 0.125, 0.25), w)
            if style == 6:
                four = ncv == 4
                w = np.where(four, np.where(inner, vol, vol / 1.0e2), w)
        elif style == 5:
            w = 1.0 / vol
        elif style == 9:
            dmax_up = np.zeros(m.nVx)
            np.maximum.at(dmax_up, owner[up], self.dpsi[cell[up]])
            dmax_up = dmax_up[owner]
            k = ncv.astype(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                # B2.5 scales both sides by the largest psi width above
                tri = np.sqrt(2.0) * np.sqrt(dmax_up / self.dpsi[cell])
            w_up = np.where(nvc == 3, n_up / (k * tri), n_up / k)
            w_down = np.where(nvc == 3, n_down / (k * tri), n_down / k)
            w = np.where(up, w_up, np.where(down, w_down, 0.0))
            w = np.where(inner, w, 0.25e-3 * dist)
            three = ncv == 3
            w = np.where(three & inner, np.where(nvc == 5, 0.125, 0.25), w)
        elif style == 10:
            w = np.where(inner, dist, 0.25e-3 * dist)
        elif style == 11:
            odd = (nvc == 3) | (nvc > 4)
            near = summed(owner, odd.astype(float), m.nVx)[owner] > 0
            w = np.where(near, dist, np.where(inner, 0.25, 0.25e-3))
        return np.asarray(w, float)

    # ------------------------------------------------ field directions
    def _fields(self, m):
        cvBb, vxBb, fcBb = m.cvBb, m.vxBb, m.fcBb
        self.cvOnedBsq = 1.0 / cvBb[:, 3] ** 2
        self.vxOnedBsq = 1.0 / (vxBb[:, 3] ** 2 + 1.0e-30)
        k = kernels.load("mesh")
        if k is not None:
            self.fcEb, self.cvHy = k.field_directions(
                m.nCi, m.fcVx, m.vxX, m.vxY, m.fcQalf, m.fcQbet, fcBb,
                m.fcHt, m.cvFcP, m.cvFc)
            return
        v1, v2 = m.fcVx[:, 0] - 1, m.fcVx[:, 1] - 1
        dux = m.vxY[v2] - m.vxY[v1]
        duy = -(m.vxX[v2] - m.vxX[v1])
        du = np.sqrt(dux ** 2 + duy ** 2)
        dux, duy = dux / du, duy / du
        qa, qb = m.fcQalf, m.fcQbet
        sbf = np.copysign(1.0, qa[:, 0] * qb[:, 0] - qa[:, 1] * qb[:, 1])
        eb = np.empty((m.nFc, 3))
        r = fcBb[:, 0] / fcBb[:, 3]
        eb[:, 0] = r * (qa[:, 0] * dux + sbf * qa[:, 1] * duy)
        eb[:, 1] = r * (-sbf * qa[:, 1] * dux + qa[:, 0] * duy)
        eb[:, 2] = sbf * fcBb[:, 2] / fcBb[:, 3]
        n = np.sqrt(eb[:, 0] ** 2 + eb[:, 1] ** 2 + eb[:, 2] ** 2)
        self.fcEb = eb / n[:, None]
        # cell width across the flux tube: half the sum over the faces of
        # fcHt * |fcQalf(0)| (the full sum in guard cells)
        owner, pos = self.cv_lists
        f = m.cvFc[pos] - 1
        self.cvHy = summed(owner, m.fcHt[f] * np.abs(qa[f, 0]), m.nCv)
        self.cvHy[:m.nCi] = 0.5 * self.cvHy[:m.nCi]

    def _widths(self, m, p):
        hz = p.get_real("b2mndr_hz", 1.0)
        width = p.get_real("b2agmt_1d_width", 1.0)
        hzconst = 1.0
        isymm = m._file.scalar("isymm") or 0
        self.cvHz = hzconst * (1.0 - hz) + hz * m.cvVol / m.cvSz
        v1, v2 = m.fcVx[:, 0] - 1, m.fcVx[:, 1] - 1
        if p.get_int("b2mndr_fcHz_style", 1) == 0:
            self.fcHz = intface(m, self.cvHz)
        elif isymm == 0:
            self.fcHz = np.full(m.nFc, hzconst * (1.0 - hz) + hz * width)
        elif isymm in (1, 2):
            self.fcHz = hzconst * (1.0 - hz) + hz * np.pi * (m.vxX[v1] +
                                                             m.vxX[v2])
        else:
            self.fcHz = hzconst * (1.0 - hz) + hz * np.pi * (m.vxY[v1] +
                                                             m.vxY[v2])
        self.fcPbshz = m.fcPbs * self.fcHz
        if p.get_int("b2mndr_vxHz_style", 1) == 0:
            self.vxHz = intvertex(m, self.cvHz, self.vxVol)
        elif isymm == 0:
            self.vxHz = np.full(m.nVx, hzconst * (1.0 - hz) + hz * width)
        elif isymm in (1, 2):
            self.vxHz = hzconst * (1.0 - hz) + hz * 2.0 * np.pi * m.vxX
        else:
            self.vxHz = hzconst * (1.0 - hz) + hz * 2.0 * np.pi * m.vxY
        # diamagnetic factor bz/b^2 - bz/<b^2>_core
        closed = m.cvOnClosedSurface[:m.nCi]
        vol = m.cvVol[:m.nCi][closed]
        bb2 = m.cvBb[:m.nCi, 3][closed] ** 2 * vol
        self.cvBzb, self.fcBzb, self.vxBzb = (np.zeros(m.nCv),
                                              np.zeros(m.nFc),
                                              np.zeros(m.nVx))
        vsum = _sequential(vol)
        if vsum > 0.0:
            b0 = _sequential(bb2) / vsum
            for name, b in (("cvBzb", m.cvBb), ("fcBzb", m.fcBb),
                            ("vxBzb", m.vxBb)):
                with np.errstate(divide="ignore", invalid="ignore"):
                    v = b[:, 2] / b[:, 3] ** 2 - b[:, 2] / b0
                setattr(self, name, np.where(b[:, 3] != 0.0, v, 0.0))

    # ------------------------------------------------ connection lengths
    def _connection(self, m, p):
        conn = np.array(m.cvConn, float)
        recompute = p.get_int("b2mndr_conn_style", 0) != 0 or \
            conn.max() == 0.0
        k = kernels.load("mesh")
        if k is not None:
            self.ftConn, self.ftEps, self.ftBbav2, own = k.connection(
                m.ftCvP, m.ftCv, m.ftFcP, m.ftFc, m.fcCv, m.fcHc, m.fcHt,
                m.cvFcP, m.cvFc, m.cvBb, m.cvVol, m.cvSz,
                np.asarray(m.cvOnClosedSurface, np.int32))
            self.cvConn = own if recompute else conn
            return
        nFt = m.nFt
        tube_cells = lists(m.ftCvP)
        tube_faces = lists(m.ftFcP)
        wrk1 = np.zeros(m.nCv)
        # parallel cell lengths: the poloidal face lengths of the tube
        has_faces = m.ftFcP[:, 1] > 0
        for k, j in zip(*tube_faces):
            if not has_faces[k]:
                continue
            iFc = m.ftFc[j] - 1
            c1, c2 = m.fcCv[iFc] - 1
            wrk1[c1] += m.fcHc[iFc, 0]
            wrk1[c2] += m.fcHc[iFc, 1]
        for k, j in zip(*tube_cells):
            if m.ftFcP[k, 1] == 0:          # tube of guard cells only
                iCv = m.ftCv[j] - 1
                wrk1[iCv] = m.fcHt[m.cvFc[m.cvFcP[iCv, 0] - 1] - 1]
        owner, pos = tube_cells
        cells = m.ftCv[pos] - 1
        wrk0 = np.zeros(m.nCv)
        wrk0[cells] = wrk1[cells] * m.cvBb[cells, 3] / m.cvBb[cells, 0]
        tt0 = summed(owner, wrk1[cells], nFt)
        tt1 = summed(owner, wrk1[cells] * m.cvVol[cells] / m.cvSz[cells],
                     nFt)
        tt2 = summed(owner, m.cvBb[cells, 3] * m.cvBb[cells, 3] *
                     m.cvVol[cells], nFt)
        tt3 = summed(owner, m.cvVol[cells], nFt)
        self.ftConn = summed(owner, wrk0[cells], nFt)
        first = m.ftCv[m.ftCvP[:, 0] - 1] - 1
        closed = m.cvOnClosedSurface[first]
        self.ftEps = np.where(closed, tt0 ** 2 / np.where(closed, tt1, 1.0),
                              0.0)
        self.ftBbav2 = np.where(closed, tt2 / np.where(closed, tt3, 1.0),
                                0.0)
        if recompute:
            conn = np.zeros(m.nCv)
            for k in range(nFt):
                s, n = m.ftCvP[k, 0] - 1, m.ftCvP[k, 1]
                tube = m.ftCv[s:s + n] - 1
                if m.cvOnClosedSurface[tube[0]]:
                    conn[tube] = self.ftConn[k]
                    continue
                for i, iCv in enumerate(tube):
                    l1 = 0.5 * wrk0[iCv]
                    for j in tube[i + 1:]:
                        l1 = l1 + wrk0[j]
                    l2 = 0.5 * wrk0[iCv]
                    for j in tube[:i]:
                        l2 = l2 + wrk0[j]
                    conn[iCv] = min(l1, l2)
        self.cvConn = conn

    # ------------------------------------------------ poloidal field sign
    def _sign(self, m):
        """signmf: the sign of the poloidal field from the first closed
        tube (its cvHx-weighted centre), else that of cvEb(1, 0)."""
        k = kernels.load("mesh")
        if k is not None:
            self.signmf, self.r0, self.z0 = k.poloidal_sign(
                m.nCi, m.ftCvP, m.ftCv,
                np.asarray(m.cvOnClosedSurface, np.int32), m.cvX, m.cvY,
                m.cvHx, m.cvEb)
            return
        r0 = z0 = t0 = 0.0
        tubes = [m.ftCv[s - 1:s - 1 + n] - 1 for s, n in m.ftCvP if n > 0]
        closed = [t for t in tubes if m.cvOnClosedSurface[t[0]]]
        if np.any(m.cvOnClosedSurface[:m.nCi]):
            for t in closed:
                for iCv in t:
                    r0 += m.cvX[iCv] * m.cvHx[iCv]
                    z0 += m.cvY[iCv] * m.cvHx[iCv]
                    t0 += m.cvHx[iCv]
                if t0 != 0.0:
                    break
        s = 0.0
        if t0 > 0.0:
            r0, z0 = r0 / t0, z0 / t0
            for t in closed:
                for iCv in t:
                    s = s - ((m.cvX[iCv] - r0) * m.cvEb[iCv, 1]) + \
                        ((m.cvY[iCv] - z0) * m.cvEb[iCv, 0])
                if s != 0.0:
                    break
            self.signmf = float(np.copysign(1.0, s))
        else:
            self.signmf = float(np.copysign(1.0, m.cvEb[0, 0]))
        self.r0, self.z0 = r0, z0


def _sequential(values):
    s = 0.0
    for v in np.asarray(values, float):
        s += v
    return s


def metric(m):
    """The Metric of mesh m (computed on first use)."""
    g = m.__dict__.get("_metric")
    if g is None:
        g = Metric(m)
        m.__dict__["_metric"] = g
    return g
