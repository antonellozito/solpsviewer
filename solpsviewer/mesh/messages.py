"""What b2plot sends of the grid (gui_data.F), as decoded messages with
float64 values: GEOMETRY, the overlays (OVERLAY_BEGIN, LINE, POLYLINE,
OVERLAY_END), PSIMAP, TRIMESH, FACEGEOM and TARGETFACES."""

import numpy as np

from solpspy.b2plot import protocol

from ..files import extras

BIG = 1.0e30


def message(op, **fields):
    return protocol.Message(op, protocol.NAMES[op], fields)


def _f(values):
    return np.asarray(values, np.float64)


def _i(values):
    return np.asarray(values, np.int32)


def _nint(x):
    """Fortran nint (halves away from zero)."""
    return int(np.sign(x) * np.floor(abs(x) + 0.5))


# ------------------------------------------------------------- GEOMETRY
def cell_polygon(m, iCv):
    """Vertices of cell iCv in boundary order (gui_cell_polygon)."""
    p0, nf = m.cvFcP[iCv - 1]
    if nf < 1:
        return []
    fv = m.fcVx[m.cvFc[p0 - 1:p0 - 1 + nf] - 1]
    vl = [fv[0, 0], fv[0, 1]]
    used = [False] * nf
    used[0] = True
    for _ in range(1, nf):
        found = False
        for i in range(1, nf):
            if used[i]:
                continue
            if fv[i, 0] == vl[-1]:
                nxt = fv[i, 1]
            elif fv[i, 1] == vl[-1]:
                nxt = fv[i, 0]
            else:
                continue
            used[i] = found = True
            if nxt != vl[0]:
                vl.append(nxt)
            break
        if not found:
            break
    return vl


def geometry(m, rev):
    """GEOMETRY (gui_send_geometry); rev: derive.reverse_classical."""
    cells = np.nonzero(m.cvReg[:m.nCv] != 0)[0] + 1
    polys = [cell_polygon(m, c) for c in cells]
    nv = [len(p) for p in polys]
    vlist = [v for p in polys for v in p]
    if m.isClassicalGrid == 1:
        cix, ciy = rev["cv"][0][cells - 1], rev["cv"][1][cells - 1]
    else:
        cix = ciy = np.full(len(cells), -1)
    psisep = m.fsPsi[m.iFssep - 1] if m.iFssep > 0 else 0.0
    psin = m.vxFpsi[:m.nVx] / psisep if psisep != 0.0 else \
        np.zeros(m.nVx)
    xpt = []
    for k in range(m.nXpt):
        v = m.Xpt[k] - 1
        xpt += [m.vxX[v], m.vxY[v]]
    return message(70, nCv=m.nCv, nVx=m.nVx, isClassicalGrid=
                   m.isClassicalGrid, vxX=_f(m.vxX[:m.nVx]),
                   vxY=_f(m.vxY[:m.nVx]), haspsi=int(psisep != 0.0),
                   psin=_f(psin), ncell=len(cells), cells=_i(cells),
                   nv=_i(nv), nlist=len(vlist), vlist=_i(vlist),
                   cx=_f(m.cvX[cells - 1]), cy=_f(m.cvY[cells - 1]),
                   reg=_i(m.cvReg[cells - 1]), ix=_i(cix), iy=_i(ciy),
                   nxpt=m.nXpt, xpt=_f(xpt))


# ------------------------------------------------------------- overlays
class Overlay:
    """The messages of one overlay, its lines drawn as lined_d draws them
    (none to a value that is not finite, values within +-1e30)."""

    def __init__(self, role, name):
        self.out = [message(71, role=role, name=name)]

    def line(self, xa, ya, xb, yb):
        v = (xa, ya, xb, yb)
        if not all(abs(t) <= np.finfo(np.float64).max for t in v):
            return
        xa, ya, xb, yb = (min(BIG, max(-BIG, float(t))) for t in v)
        self.out.append(message(40, xa=xa, ya=ya, xb=xb, yb=yb))

    def polyline(self, x, y):
        self.out.append(message(41, n=len(x), x=_f(x), y=_f(y)))

    def end(self):
        return self.out + [message(72)]


def vessel(folder):
    """Overlay 1, mesh.extra as pltvessel draws it (segments that
    continue one another, ends closer than 1 cm, joined)."""
    ov = Overlay(1, "Device structure")
    recs = extras.mesh_extra(folder)
    console = []
    if recs is not None:
        if not recs:
            console = [" Empty mesh.extra file found !\n",
                       " Could not plot vessel.\n"]
        else:
            r1o, z1o, r2o, z2o = recs[0]
            r2 = z2 = None
            for r1, z1, r2, z2 in recs[1:]:
                if r2o == r1 and z2o == z1 and np.sqrt(
                        (r1o - r2) ** 2 + (z1o - z2) ** 2) < 1.0e-2:
                    r2o, z2o = r2, z2
                else:
                    ov.line(r1o, z1o, r2o, z2o)
                    r1o, z1o, r2o, z2o = r1, z1, r2, z2
            if r2 is None:                  # one record: b2plot draws to
                r2, z2 = r2o, z2o           # the ends it read last
            ov.line(r1o, z1o, r2, z2)
    return ov.end(), console


def separatrices(m):
    """Overlay 2 (pltsptrix(.true.)): the flux surfaces of the
    separatrices."""
    ov = Overlay(2, "Separatrices")
    onsep = np.zeros(m.nFs + 1, bool)
    for k in range(m.nXpt):
        iVx1 = m.Xpt[k]
        if m.vxFs[iVx1 - 1] > 0:
            onsep[m.vxFs[iVx1 - 1]] = True
        p0, n = m.vxFcP[iVx1 - 1]
        for j in range(n):
            iFc = m.vxFc[p0 - 1 + j]
            if m.fcFs[iFc - 1] > 0:
                onsep[m.fcFs[iFc - 1]] = True
    if m.nXpt >= 2 and m.iFssep2 > 0:
        onsep[m.iFssep2] = True
    if m.nXpt == 0 and m.iFssep > 0:
        onsep[m.iFssep] = True
    for iFs in range(1, m.nFs + 1):
        if not onsep[iFs]:
            continue
        p0, n = m.fsFcP[iFs - 1]
        for i in range(n):
            a, b = m.fcVx[m.fsFc[p0 - 1 + i] - 1] - 1
            ov.line(m.vxX[a], m.vxY[a], m.vxX[b], m.vxY[b])
    return ov.end()


def boundary(m):
    """Overlay 3 (pltoutline(.true.)): every face of the guard cells."""
    ov = Overlay(3, "Grid boundary")
    for iCv in range(m.nCi + 1, m.nCv + 1):
        p0, n = m.cvFcP[iCv - 1]
        for i in range(n):
            a, b = m.fcVx[m.cvFc[p0 - 1 + i] - 1] - 1
            ov.line(m.vxX[a], m.vxY[a], m.vxX[b], m.vxY[b])
    return ov.end()


def structure(folder):
    """Overlay 4, structure.dat (gui_send_structure); nothing without the
    file. (messages, console)"""
    got = extras.structure(folder)
    if got is None:
        return [], []
    lines, warning = got
    if not lines and warning and "section" in warning:
        return [], [warning + "\n"]
    ov = Overlay(4, "Device structure")
    for xy in lines:
        ov.polyline(xy[:, 0], xy[:, 1])
    return ov.end(), [warning + "\n"] if warning else []


def wall_overlay(wall):
    """Overlay 5, the wall elements (gui_send_wall)."""
    ov = Overlay(5, "Wall elements")
    for xa, ya, xb, yb in wall.segments():
        ov.out.append(message(40, xa=float(xa), ya=float(ya),
                              xb=float(xb), yb=float(yb)))
    return ov.end()


def chords(folder, np_=33):
    """Overlay 6 per chord set (gui_send_chords): each chord sampled at
    33 points in (R, Z). (messages, console)"""
    sets, console = extras.chords(folder)
    out = []
    t = np.arange(np_) / (np_ - 1.0)
    for label, rows in sets:
        ov = Overlay(6, label.strip())
        for row in rows:
            p = row[0:3][None, :] + t[:, None] * (row[3:6] - row[0:3])[
                None, :]
            ov.polyline(np.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2), p[:, 2])
        out += ov.end()
    return out, [c + "\n" for c in console]


def targets(m):
    """Overlay 8 per divertor target (gui_send_targets)."""
    out = []
    if not (m.has("strDiv") and m.has("divFcP") and m.has("divFc")):
        return out
    for tid in range(1, min(int(m.strDiv.max()), m.divFcP.shape[0]) + 1):
        p0, n = m.divFcP[tid - 1]
        if n <= 0:
            continue
        ov = Overlay(8, "%d" % tid)
        for i in range(n):
            a, b = m.fcVx[m.divFc[p0 - 1 + i] - 1] - 1
            ov.out.append(message(40, xa=m.vxX[a], ya=m.vxY[a],
                                  xb=m.vxX[b], yb=m.vxY[b]))
        out += ov.end()
    return out


# --------------------------------------------------------------- PSIMAP
def _derivs(r, z, psi, i, j):
    hr = 0.5 * (r[i + 1] - r[i - 1])
    hz = 0.5 * (z[j + 1] - z[j - 1])
    gr = (psi[i + 1, j] - psi[i - 1, j]) / (2.0 * hr)
    gz = (psi[i, j + 1] - psi[i, j - 1]) / (2.0 * hz)
    hrr = (psi[i + 1, j] - 2.0 * psi[i, j] + psi[i - 1, j]) / hr ** 2
    hzz = (psi[i, j + 1] - 2.0 * psi[i, j] + psi[i, j - 1]) / hz ** 2
    hrz = (psi[i + 1, j + 1] - psi[i + 1, j - 1] - psi[i - 1, j + 1]
           + psi[i - 1, j - 1]) / (4.0 * hr * hz)
    return gr, gz, hrr, hzz, hrz


def psimap(m, folder):
    """(PSIMAP or None, console) as gui_send_psimap (rzpsi.dat)."""
    got = extras.rzpsi(folder)
    if got is None:
        return None, []
    r, z, psi, warning = got
    if warning:
        return None, [warning + "\n"]
    nr, nz = len(r), len(z)
    if m.nXpt > 0:
        k = 1
        if m.has("isPrimaryXpt") and m.isPrimaryXpt.size >= m.nXpt:
            for i in range(m.nXpt, 0, -1):
                if m.isPrimaryXpt[i - 1] != 0:
                    k = i
        iVx = m.Xpt[k - 1]
        iFs = m.vxFs[iVx - 1]
    else:
        iFs, iVx = m.iFssep, 0
    if iFs <= 0:
        return None, []
    big = np.finfo(np.float64).max
    xmin, xmax, ymin, ymax = big, -big, big, -big
    p0, n = m.fsFcP[iFs - 1]
    for k in range(n):
        iFc = m.fsFc[p0 - 1 + k]
        for v in m.fcVx[iFc - 1]:
            xmin = min(xmin, m.vxX[v - 1])
            xmax = max(xmax, m.vxX[v - 1])
            ymin = min(ymin, m.vxY[v - 1])
            ymax = max(ymax, m.vxY[v - 1])
        if iVx == 0:
            iVx = m.fcVx[iFc - 1, 0]
    best, ib, jb = big, -1, -1
    for j in range(1, nz - 1):
        for i in range(1, nr - 1):
            if r[i] < xmin or r[i] > xmax or z[j] < ymin or z[j] > ymax:
                continue
            gr, gz, hrr, hzz, hrz = _derivs(r, z, psi, i, j)
            det = hrr * hzz - hrz ** 2
            if det > 0.0 and gr ** 2 + gz ** 2 < best:
                best, ib, jb = gr ** 2 + gz ** 2, i, j
    if ib < 0:
        return None, ["rzpsi.dat: no O-point found\n"]
    gr, gz, hrr, hzz, hrz = _derivs(r, z, psi, ib, jb)
    det = hrr * hzz - hrz ** 2
    du = -(hzz * gr - hrz * gz) / det
    dv = -(hrr * gz - hrz * gr) / det
    du = max(-(r[ib + 1] - r[ib - 1]) / 2.0, min((r[ib + 1] - r[ib - 1])
                                                 / 2.0, du))
    dv = max(-(z[jb + 1] - z[jb - 1]) / 2.0, min((z[jb + 1] - z[jb - 1])
                                                 / 2.0, dv))
    ro, zo = r[ib] + du, z[jb] + dv
    po = psi[ib, jb] + gr * du + gz * dv + 0.5 * (
        hrr * du ** 2 + 2.0 * hrz * du * dv + hzz * dv ** 2)
    rs, zs = m.vxX[iVx - 1], m.vxY[iVx - 1]
    i = 0
    while i < nr - 2 and r[i + 1] < rs:
        i += 1
    j = 0
    while j < nz - 2 and z[j + 1] < zs:
        j += 1
    tr = (rs - r[i]) / (r[i + 1] - r[i])
    tz = (zs - z[j]) / (z[j + 1] - z[j])
    ps = ((1.0 - tr) * (1.0 - tz) * psi[i, j] + tr * (1.0 - tz) *
          psi[i + 1, j] + (1.0 - tr) * tz * psi[i, j + 1] + tr * tz *
          psi[i + 1, j + 1])
    if ps == po:
        return None, []
    psin = ((psi - po) / (ps - po)).reshape(-1, order="F")
    return message(77, nr=nr, nz=nz, r=_f(r), z=_f(z), psin=_f(psin),
                   ro=ro, zo=zo, rs=rs, zs=zs), []


# -------------------------------------------------------------- TRIMESH
def trimesh(tri):
    """TRIMESH of the EIRENE triangles (cellfiles.Triangles)."""
    return message(73, nknot=len(tri.r), x=_f(tri.r), y=_f(tri.z),
                   ntri=len(tri.corners),
                   tri=_i(np.asarray(tri.corners).reshape(-1)))


# ---------------------------------------------------- FACEGEOM, TFACES
def facegeom(m):
    """FACEGEOM (gui_send_fgeom)."""
    n = m.nFc
    return message(81, nFc=n, vx1=_i(m.fcVx[:n, 0]), vx2=_i(m.fcVx[:n, 1]),
                   cv1=_i(m.fcCv[:n, 0]), cv2=_i(m.fcCv[:n, 1]),
                   area=_f(m.fcS[:n]), qalf0=_f(m.fcQalf[:n, 0]),
                   qalf1=_f(m.fcQalf[:n, 1]), label=_i(m.fcLbl[:n]))


def target_faces(m, offset):
    """TARGETFACES (gui_send_tfaces); offset: b2mwti_target_offset."""
    ntgt = m.divFcP.shape[0] if (m.has("divFcP") and m.has("divFc")) \
        else 0
    tlist, names, nlist = [], [], []
    fc, orient, cv, cn, ds, dst, dsp = [], [], [], [], [], [], []
    for i in range(1, ntgt + 1):
        p0, nf = m.divFcP[i - 1]
        if nf <= 0:
            continue
        tlist.append(i)
        nlist.append(nf)
        name = ""
        if i == 1:
            name = "l"
        elif i == ntgt:
            name = "r"
        elif i == 3:
            name = "tr"
        elif i == 2 and ntgt >= 4:
            name = "tl"
        names.append(name)
        sl = 0.0
        l0 = len(fc)
        for j in range(1, nf + 1):
            iFc = m.divFc[p0 + j - 2]
            fc.append(iFc)
            orient.append(_nint(m.divFcOr[p0 + j - 2]))
            iCv1, iCv2 = m.fcCv[iFc - 1]
            if (iCv1 <= m.nCi and offset == 1) or (iCv1 > m.nCi and
                                                   offset == 0):
                cv.append(iCv1)
            else:
                cv.append(iCv2)
            c = 0
            if iCv1 <= m.nCi:
                c = iCv1
            if iCv2 <= m.nCi:
                c = iCv2
            cn.append(c)
            if j == 1:
                sl = 0.5 * m.fcHt[iFc - 1]
            else:
                sl = sl + 0.5 * (m.fcHt[fc[-2] - 1] + m.fcHt[iFc - 1])
            ds.append(sl)
            dst.append(m.fcS[iFc - 1])
            dsp.append(m.fcS[iFc - 1] * abs(m.fcQalf[iFc - 1, 0]))
        isep = 0
        if m.has("ifdiv") and m.ifdiv.size >= i:
            isep = m.ifdiv[i - 1] - 1
        if 1 <= isep < nf:
            sl = 0.5 * (ds[l0 + isep - 1] + ds[l0 + isep])
            for k in range(l0, l0 + nf):
                ds[k] -= sl
    return message(83, ntgt=len(tlist), target=_i(tlist), names=names,
                   nf=_i(nlist), ntot=len(fc), face=_i(fc),
                   orient=_i(orient), cv=_i(cv), cn=_i(cn), ds=_f(ds),
                   dst=_f(dst), dsp=_f(dsp))
