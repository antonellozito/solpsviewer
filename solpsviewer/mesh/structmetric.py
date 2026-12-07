"""The geometry of a structured (3.0, 3.1) grid in the form of the 3.2
grid file, as b2us computes it when it converts a run: what B2.5 derives
from the structured b2fgmtry when it reads it (the field at faces and
corners, the face angles, the half widths, the face lengths), the cell,
face and vertex records of the 3.2 file and the connection lengths.
Each product and sum is rounded as the B2.5 build rounds it: a*b + c in
one rounding where the compiler fuses the two (fma), sums in their
order, so that the records equal the ones b2us writes."""

import math

import numpy as np

from ..files.geometry import GridError

P = 2                 # padding of the structured arrays (structured.P)
_FMA = np.frompyfunc(math.fma, 3, 1) if hasattr(math, "fma") else None


def fma(a, b, c):
    """a*b + c rounded once, elementwise (a*b + c, rounded twice, on
    Python versions without math.fma)."""
    if _FMA is None:
        return np.asarray(a, float) * b + c
    return np.asarray(_FMA(a, b, c), float)


def norm(x, y):
    """sqrt(x**2 + y**2) as B2.5 rounds it."""
    return np.sqrt(fma(x, x, y * y))


def _clip(a):
    return np.maximum(-1.0, np.minimum(1.0, a))


def _sign(a):
    """Fortran sign(1, a): +1 or -1 by the sign bit of a."""
    return np.copysign(1.0, a)


def _at(a, nbx, nby):
    """a at the cells (nbx, nby) (B2.5 indices, padded arrays)."""
    return a[nbx + P, nby + P]


# --------------------------------------------------- derived structured
class Fields:
    """What B2.5 derives from a structured b2fgmtry when it reads it
    (b2rugm, b2agbf): cosine and sine of the angle of the x-face (k=0)
    and y-face (k=1) of each cell qc, qs; the field at the left (wbbl)
    and bottom (wbbv) face and at the corners (wbbc); half widths hc;
    field angles qac, qas; field direction ebc; face lengths ht; hz."""

    def __init__(self, g, fac_hz):
        with np.errstate(all="ignore"):
            self._angles(g)
            self.wbbl = _faces(g, g.leftix, g.leftiy, g.leftix != -2,
                               g.bb)
            _reset_regions(g, self.wbbl, 1)
            self.wbbv = _faces(g, g.bottomix, g.bottomiy,
                               g.bottomiy != -2, g.bb)
            self.wbbc = _corners(g, g.bb)
            hx, hy = 0.5 * g.hx, 0.5 * g.hy
            self.hc = np.stack([hx, hy, hx, hy], axis=-1)
            s = _sign(self.wbbl[..., 0])
            self.qac = np.stack([self.qc[..., 0] * s,
                                 np.zeros_like(s)], axis=-1)
            self.qas = np.stack([-self.qs[..., 0] * s,
                                 _sign(self.wbbv[..., 0])], axis=-1)
            x, y, bb = g.crx, g.cry, g.bb
            t0 = (x[..., 1] + x[..., 3]) - (x[..., 0] + x[..., 2])
            t1 = (y[..., 1] + y[..., 3]) - (y[..., 0] + y[..., 2])
            t2 = norm(t0, t1)
            b = bb[..., 0] / bb[..., 3]
            self.ebc = np.stack([b * t0 / t2, b * t1 / t2,
                                 bb[..., 2] / bb[..., 3]], axis=-1)
            self.ht = np.stack([
                np.where(g.leftix != -2, norm(x[..., 2] - x[..., 0],
                                              y[..., 2] - y[..., 0]), 0.0),
                np.where(g.bottomiy != -2, norm(x[..., 1] - x[..., 0],
                                                y[..., 1] - y[..., 0]),
                         0.0)], axis=-1)
            self.hz = (1.0 - fac_hz) + fac_hz * g.vol / g.gs[..., 2]

    def _angles(self, g):
        """qc and qs of both faces: read (3.1), or the y-face values
        interpolated from the cell angles qz of the cell and the one
        below, weighted by hy, the x-face sine from the cell corners and
        both made consistent with the cosines (3.0)."""
        if g.qs is not None:
            self.qc, self.qs = g.qc, g.qs
            return
        x, y = g.crx, g.cry
        p0x = (x[..., 1] + x[..., 3]) - (x[..., 0] + x[..., 2])
        p0y = (y[..., 1] + y[..., 3]) - (y[..., 0] + y[..., 2])
        p1x, p1y = x[..., 2] - x[..., 0], y[..., 2] - y[..., 0]
        n = norm(p0x, p0y) * norm(p1x, p1y)
        qc0 = g.qc if g.qc is not None else \
            _clip(fma(p0x, p1y, -(p0y * p1x)) / n)
        below = g.bottomiy != -2
        hy, qz = g.hy, g.qz
        hyb = _at(hy, g.bottomix, g.bottomiy)
        qzb = _at(qz, g.bottomix, g.bottomiy)
        den = hy + hyb
        qc1 = np.where(below, fma(hy, qz[..., 1], hyb * qzb[..., 1]) / den,
                       0.0)
        qs1 = np.where(below, fma(hy, qz[..., 0], hyb * qzb[..., 0]) / den,
                       0.0)
        qs1 = np.copysign(np.sqrt(fma(-qc1, qc1, 1.0)), qs1)
        qs0 = _clip(fma(p0x, p1x, p0y * p1y) / n)
        qs0 = np.copysign(np.sqrt(fma(-qc0, qc0, 1.0)), qs0)
        self.qc = np.stack([qc0, qc1], axis=-1)
        self.qs = np.stack([qs0, qs1], axis=-1)


def _faces(g, nbx, nby, has, centre):
    """The cell values centre at the face to the neighbour (nbx, nby),
    weighted by the volume of the other cell (0 where has is False), and
    the magnitude of the first three components in the fourth."""
    out = np.zeros(centre.shape)
    vol = g.vol
    voln = _at(vol, nbx, nby)
    for k in range(3):
        c = centre[..., k]
        out[..., k] = np.where(has, fma(vol, _at(c, nbx, nby), voln * c) /
                               (voln + vol), 0.0)
    out[..., 3] = _magnitude(out)
    return out


def _magnitude(b):
    return np.sqrt(fma(b[..., 2], b[..., 2],
                       fma(b[..., 0], b[..., 0], b[..., 1] * b[..., 1])))


def _reset_regions(g, a, loc):
    """The values of the singular regions of class loc set to zero."""
    for xlo, xhi, ylo, yhi, where in g.nlregions:
        if where == loc:
            a[xlo + P:xhi + P + 1, ylo + P:yhi + P + 1] = 0.0


def _wsum(c, v, cells):
    """sum of the products c*v over the cell pairs in their order, each
    product after the second fused with the sum before it, as B2.5
    rounds such a sum."""
    (i1, j1), (i2, j2) = cells[:2]
    s = fma(c[i1], v[j1], c[i2] * v[j2])
    for i, j in cells[2:]:
        s = fma(c[i], v[j], s)
    return s


def _lsum(v, cells):
    s = v[cells[0]]
    for k in cells[1:]:
        s = s + v[k]
    return s


def _corners(g, centre):
    """The cell values centre at the cell corners (B2.5 indices -1..nx+1,
    -1..ny+1 at [ix + P, iy + P]), weighted by the volumes of the cells
    around each corner and taken separately on both sides of the cuts
    (the field jumps there), with the X-points and the tangency points
    of limiter grids weighted over all their cells; magnitude in the
    fourth component."""
    out = np.zeros(centre.shape)
    special = _special_corners(g)
    for k in range(3):
        out[..., k] = _corner_component(g, centre[..., k])
        c, v = centre[..., k], g.vol
        for targets, terms, den in special:
            value = _wsum(c, v, terms) / _lsum(v, den)
            for t in targets:
                out[t + (k,)] = value
    out[..., 3] = _magnitude(out)
    return out


def _corner_component(g, c):
    """The corners of one component, but the special ones."""
    nx, ny = g.nx, g.ny
    cor = np.zeros(c.shape)
    D = (slice(P - 1, nx + P + 1), slice(P - 1, ny + P + 1))
    ix = np.arange(-1, nx + 1)[:, None] + np.zeros((1, ny + 2), int)
    lx, ly = g.leftix[D], g.leftiy[D]
    bx, by = g.bottomix[D], g.bottomiy[D]
    v, cc = g.vol[D], c[D]
    vl, cl = _at(g.vol, lx, ly), _at(c, lx, ly)
    vb, cb = _at(g.vol, bx, by), _at(c, bx, by)
    nocut = (g.periodic_bc != 1) | (lx == ix - 1) | (g.nncut == 0)
    two_l = fma(cc, vl, cl * v) / (vl + v)
    two_b = fma(cc, vb, cb * v) / (vb + v)
    # corners on the bottom edge: along it from the left
    bottom = by == -2
    val = np.where(lx == -2, cc, np.where(nocut, two_l, cc))
    cor[D] = np.where(bottom, val, cor[D])
    last = bottom[-1]
    cor[nx + 1 + P, P - 1:ny + P + 1][last] = cc[-1][last]
    # other corners: the four cells around them
    nocut = nocut | (g.region[D][..., 0] == 5)
    blx, bly = _at(g.bottomix, lx, ly), _at(g.bottomiy, lx, ly)
    lbx, lby = _at(g.leftix, bx, by), _at(g.leftiy, bx, by)
    use_bl = nocut & (lx != -2) & (bly != -2)
    use_lb = nocut & (lx != -2) & (lbx != -2) & ~use_bl
    four = {}
    for name, kx, ky in (("bl", blx, bly), ("lb", lbx, lby)):
        vd, cd = _at(g.vol, kx, ky), _at(c, kx, ky)
        s = fma(cb, vl, fma(cd, v, fma(cc, vd, cl * vb)))
        four[name] = s / (((vd + vb) + v) + vl)
    val = np.where(lx == -2, two_b,
                   np.where(use_bl, four["bl"],
                            np.where(use_lb, four["lb"], two_b)))
    cor[D] = np.where(~bottom, val, cor[D])
    rows = slice(P - 1, ny + P + 1)
    bxn, byn = g.bottomix[nx + P, rows], g.bottomiy[nx + P, rows]
    cn, vn = c[nx + P, rows], g.vol[nx + P, rows]
    cbn, vbn = _at(c, bxn, byn), _at(g.vol, bxn, byn)
    e = byn != -2
    cor[nx + 1 + P, rows][e] = (fma(cn, vbn, cbn * vn) / (vbn + vn))[e]
    # corners on the top edge
    top = g.topiy[D] == ny + 1
    val = np.where(lx == -2, cc, two_l)
    cor[P - 1:nx + P + 1, P:ny + P + 2][top] = val[top]
    t = g.topiy[nx + P, rows] == ny + 1
    cor[nx + 1 + P, P:ny + P + 2][t] = cn[t]
    return cor


def _special_corners(g):
    """The corners at X-points (cells whose left neighbour of the cell
    below differs from the lower neighbour of the cell left), at the
    X-points of diverted islands and at the tangency points of limiter
    grids, which take the volume-weighted value of all cells around
    them: (corners set, (value cell, volume cell) pairs of the sum,
    volume cells of the weight), in the order B2.5 sets them; cells as
    padded indices."""
    nx, ny = g.nx, g.ny
    out = []
    lx, ly, bx, by = g.leftix, g.leftiy, g.bottomix, g.bottomiy
    rx, ry, tx, ty = g.rightix, g.rightiy, g.topix, g.topiy
    reg = g.region[..., 0]

    def at(a, c):
        return int(a[c[0] + P, c[1] + P])

    def left(c):
        return at(lx, c), at(ly, c)

    def below(c):
        return at(bx, c), at(by, c)

    def right(c):
        return at(rx, c), at(ry, c)

    def top(c):
        return at(tx, c), at(ty, c)

    def pad(*cells):
        return [tuple(k + P for k in c) for c in cells]

    def pairs(*cells):
        return list(zip(cells[0::2], cells[1::2]))

    for iy in range(0, ny):
        for ix in range(0, nx):
            a = (ix, iy)
            if reg[ix + P, iy + P] == 0 or at(lx, a) == -2 or \
                    at(by, a) == -2:
                continue
            lb, bl = left(below(a)), below(left(a))
            if lb[0] == bl[0] or lb[0] == -2 or bl[0] == -2:
                continue
            b = (right(top(lb))[0], iy)
            if not 0 <= b[0] <= nx - 1:
                continue
            if g.periodic_bc != 1:
                ba, bb = below(a), below(b)
                cells = pad(a, b, ba, bb, left(ba), left(bb), left(a),
                            left(b), b, a, bb, (ba[0], bb[1]), left(bb),
                            left(ba), left(b), left(a))
                den = pad(b, bb, left(bb), left(b), a, ba, left(ba),
                          left(a))
                out.append((pad(a, b), pairs(*cells), den))
            else:
                for k in (a, b):
                    lk, bk = left(k), below(k)
                    cells = pad(below(lk), bk, lk, k, k, lk, bk, below(lk))
                    out.append((pad(k), pairs(*cells),
                                pad(bk, k, lk, below(lk))))
    for iy in range(-1, ny):
        for ix in range(-1, nx):
            a = (ix, iy)
            if reg[ix + P, iy + P] == 0 or at(ty, a) == ny + 1:
                continue
            if at(ty, top(a)) != iy or ny <= 1:
                continue
            c1, c2 = top(right(a)), (top(a)[0], iy)
            l1 = (left(c1[0:1] + (iy,)))
            cells = pad(c1, c2, below(c1), left(c2), l1, left(c1), c2, c1,
                        left(c2), below(c1), left(c1), l1)
            den = pad(c2, left(c2), left(c1), c1, below(c1), l1)
            out.append((pad(c1), pairs(*cells), den))
    for iy in range(0, ny + 1):
        a = (-1, iy)
        if reg[P - 1, iy + P] == 0 or at(by, a) != -2:
            continue
        c1 = right(a)
        c2 = right(top(left(below(c1))))
        c2y = (c2[0], iy)
        l1 = left((c1[0], iy))
        cells = pad(c1, c2y, top(c1), left(c2y), l1, left(c1), c2y, c1,
                    left(c2y), top(c1), left(c1), l1)
        den = pad(c2y, left(c2y), left(c1), c1, top(c1), l1)
        out.append((pad(c1, c2), pairs(*cells), den))
    return out


# ------------------------------------------------------- 3.2 geometry
def records(g, m, b2mn):
    """The geometry records of the 3.2 file (cvBb ... Qalfmin, Qalfmax),
    flat as the file stores them, for the structured grid g with the
    mapping m, with the conversion parameters of b2mn.dat."""
    fac_hz = b2mn.get_real("b2mndr_hz", 1.0)
    if not 0.0 <= fac_hz <= 1.0:
        raise GridError("faulty parameter b2mndr_hz")
    par = dict(Qalfmin=b2mn.get_real("b2us_prep_Qalfmin", 1.0e-3),
               Qalfmax=b2mn.get_real("b2us_prep_Qalfmax", 1.0e-3),
               reduce=b2mn.get_real("b2us_prep_Pbs_reduce_fac", 1.0e-3),
               set_beta=b2mn.get_int("b2us_prep_set_beta_0", 0),
               style=b2mn.get_int("b2us_prep_Qalf_mod_style", 0))
    if b2mn.get_int("b2us_prep_mod_hc", 0) == 1:
        raise GridError("b2us_prep_mod_hc 1 (effective boundary cells) "
                        "not supported")
    if b2mn.get_int("b2mndr_conn_style", 0) == 2:
        raise GridError("b2mndr_conn_style 2 is deprecated")
    f = Fields(g, fac_hz)
    geo = _cells(g, m, f)
    geo.update(_faces_geometry(g, m, f))
    _boundary_faces(m, geo, par)
    if par["set_beta"] == 1:
        _beta_zero(m, geo)
    q = geo["fcQgam"]
    if not ((q[:, 1] > -1.0).all() and (q[:, 1] < 1.0).all() and
            (q[:, 0] > 0.0).all() and (q[:, 0] <= 1.0).all()):
        raise GridError("faulty face angles fcQgam")
    geo.update(_vertices(g, m, f))
    fs = m["fsFc"][m["fsFcP"][:, 0] - 1]
    geo["fsPsi"] = geo["vxFpsi"][m["fcVx"][fs - 1, 0] - 1]
    geo["cvConn"] = _connection(m, geo)
    geo["Qalfmin"] = np.array([par["Qalfmin"]])
    geo["Qalfmax"] = np.array([par["Qalfmax"]])
    return {name: np.asarray(a).ravel("F") for name, a in geo.items()}


def _cells(g, m, f):
    imc = m["imapCv"]
    use = imc > 0
    ic = imc[use] - 1
    n = m["nCv"]
    out = {}

    def put(a, k=None):
        b = np.zeros((n,) + (() if k is None else (k,)))
        b[ic] = a[use]
        return b
    x = g.crx
    out["cvBb"] = put(np.abs(g.bb), 4)
    out["cvEb"] = put(f.ebc, 3)
    out["cvX"] = put(0.25 * (((x[..., 0] + x[..., 1]) + x[..., 2]) +
                             x[..., 3]))
    y = g.cry
    out["cvY"] = put(0.25 * (((y[..., 0] + y[..., 1]) + y[..., 2]) +
                             y[..., 3]))
    out["cvSz"] = put(g.gs[..., 2])
    out["cvHz"] = put(f.hz)
    out["cvHx"] = put(g.hx)
    out["cvQgam"] = put(np.stack([g.qz[..., 1], -g.qz[..., 0]], axis=-1),
                        2)
    out["cvVol"] = put(g.vol)
    return out


def _faces_geometry(g, m, f):
    """fcBb, fcS, fcHc, fcHt, fcQgam, fcQalf, fcQbet, fcPbs of the x-faces
    (left of a cell) and y-faces (below it), the second cell of a face
    being the cell, the first its neighbour."""
    n = m["nFc"]
    out = {name: np.zeros((n, k)) for name, k in (
        ("fcBb", 4), ("fcHc", 2), ("fcQgam", 2), ("fcQalf", 2),
        ("fcQbet", 2))}
    out.update(fcS=np.zeros(n), fcHt=np.zeros(n), fcPbs=np.zeros(n))
    for k, imap, wbb, nbx, nby, hcn in (
            (0, m["imapFcx"], f.wbbl, g.leftix, g.leftiy, 2),
            (1, m["imapFcy"], f.wbbv, g.bottomix, g.bottomiy, 3)):
        use = imap > 0
        i = imap[use] - 1
        out["fcBb"][i] = np.abs(wbb[use])
        out["fcS"][i] = g.gs[..., k][use]
        out["fcHc"][i, 0] = _at(f.hc[..., hcn], nbx, nby)[use]
        out["fcHc"][i, 1] = f.hc[..., k][use]
        out["fcHt"][i] = f.ht[..., k][use]
        g0 = f.qc[..., k][use]
        g1 = (-f.qs[..., 0] if k == 0 else f.qs[..., 1])[use]
        a0, a1 = f.qac[..., k][use], f.qas[..., k][use]
        s = _sign(wbb[..., 2][use])
        out["fcQgam"][i] = np.stack([g0, g1], axis=-1)
        out["fcQalf"][i] = np.stack([a0, a1 * s], axis=-1)
        out["fcQbet"][i] = np.stack([fma(g0, a0, g1 * a1) * s,
                                     fma(g1, a0, -(g0 * a1))], axis=-1)
        out["fcPbs"][i] = g.pbs[..., k][use]
    return out


def _guard_faces(m):
    """The face of each guard cell (to the grid), in cell order."""
    cells = np.arange(m["nCi"], m["nCv"])
    return cells, m["cvFc"][m["cvFcP"][cells, 0] - 1] - 1


def _boundary_faces(m, geo, par):
    """The wall faces of the guard cells (positive labels): those whose
    field angle is large enough keep a field angle of at least Qalfmax
    and are set perpendicular to the field; the others get their
    parallel area reduced (Pbs_reduce_fac)."""
    qalf, bb, q = geo["fcQalf"], geo["fcBb"], geo["fcQgam"]
    beta, pbs, s = geo["fcQbet"], geo["fcPbs"], geo["fcS"]
    lbl = m["fcLbl"]

    def angle(i):
        return abs(qalf[i, 0] * bb[i, 0] / bb[i, 3])

    cells, faces = _guard_faces(m)
    wall = np.zeros(m["nFc"], bool)
    if par["style"] == 0:
        for i in faces:
            wall[i] = angle(i) >= par["Qalfmin"]
    else:
        _wall_faces_by_tube(m, wall, angle, par["Qalfmin"], qalf)
    for ic, i in zip(cells, faces):
        if lbl[i] <= 0:
            continue
        bz = _sign(geo["cvEb"][ic, 2])
        if wall[i]:
            if angle(i) < par["Qalfmax"]:
                pbs[i] = par["Qalfmax"] * s[i] * _sign(pbs[i])
                qalf[i, 0] = _clip(pbs[i] / s[i] * bb[i, 3] / bb[i, 0])
                qalf[i, 1] = np.copysign(
                    math.sqrt(fma(-qalf[i, 0], qalf[i, 0], 1.0)),
                    qalf[i, 1])
            sg = -1.0 if qalf[i, 0] < 0.0 else 1.0
            beta[i, 0] = sg * bz
            q[i, 0] = sg * qalf[i, 0]
            q[i, 1] = sg * qalf[i, 1] * bz
            beta[i, 1] = 0.0
        else:
            pbs[i] = par["reduce"] * pbs[i]
            qalf[i, 0] = _clip(pbs[i] / s[i] * bb[i, 3] / bb[i, 0])
            qalf[i, 1] = np.copysign(
                math.sqrt(fma(-qalf[i, 0], qalf[i, 0], 1.0)), qalf[i, 1])
            beta[i, 0] = fma(q[i, 0], qalf[i, 0], q[i, 1] * qalf[i, 1] *
                             bz) * bz
            beta[i, 1] = fma(q[i, 1], qalf[i, 0], -(q[i, 0] * qalf[i, 1] *
                                                    bz))


def _wall_faces_by_tube(m, wall, angle, qmin, qalf):
    """Wall faces (Qalf_mod_style 1): from both ends of each flux tube,
    the labelled faces of the cells while their field angle reaches
    Qalfmin (the end cells always); when every cell qualifies, the face
    where the angle changes sign is left out."""
    lbl, fccv = m["fcLbl"], m["fcCv"]
    for (c0, n) in m["ftCvP"]:
        tube = m["ftCv"][c0 - 1:c0 - 1 + n]
        counted = 0
        for order in (range(n), range(n - 1, -1, -1)):
            for j in order:
                end = j == (0 if order.step == 1 else n - 1)
                w = 0.0
                for i in _faces_of(m, tube[j]):
                    if lbl[i] > 0:
                        w = angle(i)
                        if w >= qmin or end:
                            wall[i] = True
                            counted += 1
                        else:
                            break
                if w < qmin:
                    break
        if counted < n or n <= 2:
            continue
        last = -1
        for j in range(n):
            for i in _faces_of(m, tube[j]):
                if lbl[i] <= 0:
                    continue
                if j > 0 and last >= 0:
                    a1 = -1.0 if fccv[i, 1] < fccv[i, 0] else 1.0
                    a2 = -1.0 if fccv[last, 1] < fccv[last, 0] else 1.0
                    if _sign(qalf[i, 0] * a1) != _sign(qalf[last, 0] * a2):
                        wall[i if j < n - 1 else last] = False
                last = i
                break


def _faces_of(m, ic):
    start, count = m["cvFcP"][ic - 1]
    return m["cvFc"][start - 1:start - 1 + count] - 1


def _beta_zero(m, geo):
    """b2us_prep_set_beta_0: the faces inside the grid next to the cells
    along the boundary made perpendicular to the field (beta zero)."""
    _, faces = _guard_faces(m)
    along = np.zeros(m["nCv"] + 1, bool)
    along[m["fcCv"][faces].min(axis=1)] = True
    qalf, q, beta = geo["fcQalf"], geo["fcQgam"], geo["fcQbet"]
    for start, count in m["ftFcP"]:
        for iFc in m["ftFc"][start - 1:start - 1 + count]:
            i = iFc - 1
            c1, c2 = m["fcCv"][i]
            if m["fcLbl"][i] > 0 or not (along[c1] or along[c2]):
                continue
            bz = _sign(geo["cvEb"][c1 - 1, 2])
            sg = -1.0 if beta[i, 0] * bz < 0.0 else 1.0
            beta[i, 0] = sg * bz
            q[i, 0] = sg * qalf[i, 0]
            q[i, 1] = sg * qalf[i, 1] * bz
            beta[i, 1] = 0.0


def _vertices(g, m, f):
    """vxBb, vxX, vxY, vxFfbz, vxFpsi: the lower left corner of the cells
    0..nx, 0..ny of each vertex (the last one in the order iy, then ix,
    where several cells share it)."""
    nx, ny = g.nx, g.ny
    part = (slice(P, nx + P + 1), slice(P, ny + P + 1))
    v = m["imapVx"][part].ravel("F")
    pos = np.flatnonzero(v > 0)
    last = np.unique(v[pos][::-1], return_index=True)
    vx, at = last[0] - 1, pos[::-1][last[1]]
    n = m["nVx"]
    out = {"vxBb": np.zeros((n, 4))}
    out["vxBb"][vx] = np.abs(f.wbbc[part].transpose(1, 0, 2)
                             .reshape(-1, 4)[at])
    for name, a in (("vxX", g.crx[..., 0]), ("vxY", g.cry[..., 0]),
                    ("vxFfbz", g.ffbz[..., 0]), ("vxFpsi", g.fpsi[..., 0])):
        out[name] = np.zeros(n)
        out[name][vx] = a[part].ravel("F")[at]
    return out


def _connection(m, geo):
    """cvConn: on closed flux surfaces the connection length of the flux
    tube, elsewhere the parallel distance to the nearer end of the flux
    tube (half the cell plus the cells beyond), sums in tube order."""
    ncv = m["nCv"]
    fccv, hc = m["fcCv"], geo["fcHc"]
    length = np.zeros(ncv)
    for (f0, nf), (c0, nc) in zip(m["ftFcP"], m["ftCvP"]):
        if nf > 0:
            faces = m["ftFc"][f0 - 1:f0 - 1 + nf] - 1
            np.add.at(length, fccv[faces, 0] - 1, hc[faces, 0])
            np.add.at(length, fccv[faces, 1] - 1, hc[faces, 1])
        else:
            for ic in m["ftCv"][c0 - 1:c0 - 1 + nc]:
                if ic <= m["nCi"]:
                    raise GridError("flux tube of real cells without faces")
                length[ic - 1] = geo["fcHt"][_faces_of(m, ic)[0]]
    bb = geo["cvBb"]
    par = length * bb[:, 3] / bb[:, 0]
    conn = np.zeros(ncv)
    closed = m["cvOnClosedSurface"]
    for c0, nc in m["ftCvP"]:
        cells = m["ftCv"][c0 - 1:c0 - 1 + nc] - 1
        w = par[cells]
        if closed[cells[0]]:
            conn[cells] = np.add.accumulate(np.concatenate(([0.0], w)))[-1]
            continue
        up, down = 0.5 * w, 0.5 * w
        for k in range(1, nc):
            up[:nc - k] += w[k:]
            down[k:] += w[k - 1]
        conn[cells] = np.minimum(up, down)
    return conn
