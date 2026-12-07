"""The grid of a run: the arrays of b2fgmtry and what B2.5 derives from
them when a run starts, as far as the viewer needs it: the flux surface
of each face and vertex, the X-points and separatrices, the cells on
closed flux surfaces, the target face lists in their order along the
plate with the face of the strike point, and the boundary condition of
each face with the orientation of the target faces. Index arrays hold
the 1-based numbers of B2.5 (0 = none): the cells of face iFc are
mesh.fcCv[iFc - 1]. The loops over the grid elements run in the mesh
kernels when they are built (solpsviewer.kernels), with the same
results."""

import numpy as np

from .. import kernels
from ..files import geometry
from ..files.inputs import B2mn, boundary_specs
from . import structured
from .specs import label_ranges

class MeshError(RuntimeError):
    pass


def read_grid(folder):
    """The sizes and arrays of the b2fgmtry of folder (geometry.read),
    a structured one (3.0, 3.1) converted to 3.2 (mesh.structured, the
    mesh then has structured True)."""
    if structured.is_structured(folder):
        return structured.read(folder)
    return geometry.read(folder)


def unsupported(grid, b2mn):
    """Why the grid is left to b2plot (a grid family no run has been
    compared on yet), or '' when it is computed here."""
    nreg = int(grid["cvReg"].max())
    topo = grid["topology"]
    if topo is not None:
        if topo["topoID"] != 0 or topo["geometryID"] != 4:
            return "grid topology %d, geometry %d not compared yet" % (
                topo["topoID"], topo["geometryID"])
        if len(topo["Opt"]):
            return "grid with O-points not compared yet"
        return ""
    if nreg not in (2, 4, 8):
        return "grid of %d regions not compared yet" % nreg
    if b2mn.get_int("artificial_slab", 0) == 1:
        return "slab grid with cuts not compared yet"
    return ""


class Mesh:
    """Sizes and arrays of b2fgmtry as attributes, and the derived ones."""

    def __init__(self, folder, grid=None):
        self.console = []
        grid = read_grid(folder) if grid is None else grid
        self.structured = False
        for name, value in grid.items():
            if name != "topology":
                setattr(self, name, value)
        self._extra = {}
        self.b2mn = B2mn(folder)
        self.nreg = int(self.cvReg.max())
        self.topo = grid["topology"]
        self._flux_surfaces()
        if self.topo is not None:
            self._topology_points()
        else:
            self._find_points()
        self._closed_surfaces()
        self._five_point_stencil()
        self._psi_direction()
        if self.b2mn.get_int("b2mndr_temp_ignore_geo", 0) == 0:
            self._orient_targets()
        self._boundary_conditions(folder)

    # b2fgmtry arrays of more than one column (others are 1D)
    _COLUMNS = dict(cvBb=4, fcBb=4, vxBb=4, cvEb=3, cvQgam=2, fcHc=2,
                    fcQgam=2, fcQbet=2, ftCvP=2, ftFcP=2)

    def __getattr__(self, name):
        """A b2fgmtry array not read at the start (cvBb, fcHc, ...), read
        when first used, as (n, k) for k columns."""
        if name.startswith("_") or "_file" not in self.__dict__:
            raise AttributeError(name)
        if name not in self._extra:
            a = self._file.get(name)
            if a is None or isinstance(a, str):
                raise AttributeError(name)
            k = self._COLUMNS.get(name, 1)
            if k > 1:
                a = a.reshape(k, -1).T
            self._extra[name] = a
        return self._extra[name]

    def has(self, name):
        a = getattr(self, name, None)
        return a is not None and np.size(a) > 0

    # ---- flux surfaces of faces and vertices
    def _flux_surfaces(self):
        k = kernels.load("mesh")
        if k is not None and len(self.fsFc):
            fcfs, vxfs = k.flux_surfaces(self.nVx, self.fsFcP, self.fsFc,
                                         self.fcVx)
            self.fcFs, self.vxFs = fcfs.astype(int), vxfs.astype(int)
            return
        self.fcFs = np.zeros(self.nFc, int)
        self.vxFs = np.zeros(self.nVx, int)
        for iFs, (start, count) in enumerate(self.fsFcP, 1):
            for iFc in self.fsFc[start - 1:start - 1 + count]:
                self.fcFs[iFc - 1] = iFs
                for iVx in self.fcVx[iFc - 1]:
                    if self.vxFs[iVx - 1] == 0:
                        self.vxFs[iVx - 1] = iFs

    def _faces_of_vertex(self, iVx):
        start, count = self.vxFcP[iVx - 1]
        return self.vxFc[start - 1:start - 1 + count]

    def _cells_of_vertex(self, iVx):
        start, count = self.vxCvP[iVx - 1]
        return self.vxCv[start - 1:start - 1 + count]

    def _faces_of_surface(self, iFs):
        start, count = self.fsFcP[iFs - 1]
        return self.fsFc[start - 1:start - 1 + count]

    def _separatrix_by_regions(self, need_surface):
        """The flux surface of the first face between two different
        non-zero cell regions (0 if none)."""
        reg = self.cvReg[self.fcCv - 1]
        cross = (reg[:, 0] != reg[:, 1]) & (reg[:, 0] != 0) & (reg[:, 1] != 0)
        if need_surface:
            cross &= self.fcFs != 0
        k = np.flatnonzero(cross)
        return int(self.fcFs[k[0]]) if k.size else 0

    # ---- X-points, strike points and target faces from the records
    def _topology_points(self):
        t = self.topo
        self.Xpt, self.isPrimaryXpt = t["Xpt"], t["isPrimaryXpt"]
        self.nXpt = len(self.Xpt)
        self.strVx, self.strDiv = t["strVx"], t["strDiv"].copy()
        self.tgVx, self.tgDiv = t["tgVx"], t["tgDiv"].copy()
        self.strXpt, self.Opt = t["strXpt"], t["Opt"]
        self.nStr = len(self.strVx)
        self.geometryID, self.topoID = t["geometryID"], t["topoID"]
        self.iFssep = self.iFssep2 = 0
        seps = sorted(set(int(i) for i in t["XptFsID"]))
        primary = self.isPrimaryXpt == 1
        if len(seps) == 1:
            self.iFssep = seps[0]
        elif len(seps) == 2 and np.count_nonzero(primary) == 1:
            self.iFssep = int(t["XptFsID"][primary][0])
            if self.nXpt == 2:
                self.iFssep2 = int(t["XptFsID"][~primary][0])
        # strike points of each X-point (as B2.5 keeps them for the
        # orientation of the targets)
        counts = [int(np.count_nonzero(self.strXpt == x)) for x in self.Xpt]
        starts = np.cumsum([1] + counts[:-1]) if counts else []
        self.strVxP = np.array([[s, c] for s, c in zip(starts, counts)],
                               int).reshape(-1, 2)
        if self.iFssep == 0 and self.nreg == 2:
            self.iFssep = self._separatrix_by_regions(True)
        self.divFcP, self.divFc = t["divFcP"].copy(), t["divFc"].copy()
        if 3 <= self.geometryID <= 7:
            freg = {3: [1, 2], 4: [1, 4]}.get(self.geometryID, [1, 4, 5, 8])
            self.strDiv = self._target_of_points(self.strVx, freg)
            self.tgDiv = self._target_of_points(self.tgVx, freg)
            self._gather_targets(freg)
        self.nDiv = len(self.divFcP)
        self.divFcOr = np.zeros(len(self.divFc))
        self.ifdiv = np.zeros(self.nDiv, int)

    def _target_of_points(self, points, freg):
        """Target number of each point: the face region of its first face
        that is a target region."""
        out = np.zeros(len(points), int)
        for i, iVx in enumerate(points):
            for iFc in self._faces_of_vertex(iVx):
                hit = [k for k, r in enumerate(freg, 1)
                       if self.fcReg[iFc - 1] == r]
                if hit:
                    out[i] = hit[-1]
                    break
        return out

    def _gather_targets(self, freg):
        """divFcP and divFc: the faces of each target face region, each
        list ordered into a chain along the plate."""
        lists = [np.flatnonzero(self.fcReg == r) + 1 for r in freg]
        counts = np.array([len(f) for f in lists], int)
        starts = np.concatenate(([1], 1 + np.cumsum(counts)[:-1]))
        self.divFcP = np.stack([starts, counts], axis=1)
        self.divFc = np.concatenate([self._chain(f) for f in lists]) \
            if lists else np.zeros(0, int)

    def _chain(self, faces):
        """The faces ordered so that neighbours share a vertex: from the
        first face, a face is added at each end per round (the first
        unused face at the left end, then at the right end)."""
        faces = list(faces)
        if not faces:
            return np.zeros(0, int)
        k = kernels.load("mesh")
        if k is not None:
            chain, ok = k.face_chain(faces, self.fcVx)
            if not ok:
                raise MeshError("broken face chain along a target")
            return chain.astype(int)
        left_vx, right_vx = self.fcVx[faces[0] - 1]
        chain, unused = [faces[0]], faces[1:]
        while unused:
            grown = False
            for end in ("left", "right"):
                vx = left_vx if end == "left" else right_vx
                for k, iFc in enumerate(unused):
                    a, b = self.fcVx[iFc - 1]
                    if vx in (a, b):
                        other = b if vx == a else a
                        if end == "left":
                            chain.insert(0, iFc)
                            left_vx = other
                        else:
                            chain.append(iFc)
                            right_vx = other
                        del unused[k]
                        grown = True
                        break
            if not grown:
                raise MeshError("broken face chain along a target")
        return np.array(chain, int)

    # ---- X-points, strike points and target faces found in the grid
    def _find_points(self):
        self.isPrimaryXpt = None
        self.iFssep = self.iFssep2 = 0
        self.nStr = 0
        self.strDiv = None
        self.tgVx = np.zeros(0, int)
        xpts, active = [], 0
        k = kernels.load("mesh")
        if k is not None:
            isx, core = k.xpoint_candidates(self.vxFcP, self.vxFc,
                                            self.vxCvP, self.vxCv,
                                            self.fcFs, self.cvReg)
            xpts = [int(v) for v in np.flatnonzero(isx) + 1]
            hits = np.flatnonzero(core[isx != 0])
            active = int(hits[0]) + 1 if hits.size else 0
        else:
            for iVx in range(1, self.nVx + 1):
                fcs = self._faces_of_vertex(iVx)
                if len(fcs) >= 4 and \
                        np.count_nonzero(self.fcFs[fcs - 1]) == 4:
                    xpts.append(iVx)
                    if active == 0 and np.any(
                            self.cvReg[self._cells_of_vertex(iVx) - 1] == 1):
                        active = len(xpts)
        self.Xpt = np.array(xpts, int)
        self.nXpt = len(xpts)
        freg = None
        if self.nXpt:
            if active:
                for iFc in self._faces_of_vertex(self.Xpt[active - 1]):
                    iFs = self.fcFs[iFc - 1]
                    if iFs == 0:
                        continue
                    if self.iFssep == 0:
                        self.iFssep = int(iFs)
                    if self.iFssep2 == 0 and iFs != self.iFssep:
                        self.iFssep2 = int(iFs)
            strikes, starts = [], []
            for iVx in self.Xpt:
                starts.append(len(strikes) + 1)
                # the (at most two) flux surfaces through the X-point
                fs = [int(f) for f in self.fcFs[self._faces_of_vertex(iVx)
                                                 - 1] if f]
                surfaces = fs[:1] + [f for f in fs if f != fs[0]][:1] \
                    if fs else []
                for iFs in surfaces:
                    strikes += self._surface_ends(iFs)
            self.strVx = np.array(strikes, int)
            self.nStr = len(strikes)
            counts = np.diff(starts + [len(strikes) + 1])
            self.strVxP = np.stack([starts, counts], axis=1)
            freg = [1, 4, 5, 8]
            self.strDiv = np.zeros(self.nStr, int)
            # strike points on the face regions 1, 4, 5, 8: targets 1, 2
            # and, with two X-points, 3, 4 (else 1, 2)
            number = {1: 1, 4: 2, 5: 1 if self.nXpt == 1 else 3,
                      8: 2 if self.nXpt == 1 else 4}
            for i, iVx in enumerate(self.strVx):
                for iFc in self._faces_of_vertex(iVx):
                    r = int(self.fcReg[iFc - 1])
                    if r in number:
                        self.strDiv[i] = number[r]
                        freg[number[r] - 1] = r
                        break
        elif self.nreg == 2:
            self.iFssep = self._separatrix_by_regions(False)
            tg = []
            for iFc in self._faces_of_surface(self.iFssep):
                for iVx in self.fcVx[iFc - 1]:
                    if iVx not in tg and np.any(
                            self.fcLbl[self._faces_of_vertex(iVx) - 1] != 0):
                        tg.append(int(iVx))
            self.tgVx = np.array(tg, int)
            self.strDiv = np.array([1, 2])
            freg = [1, 2]
        self.divFcP = np.zeros((0, 2), int)
        self.divFc = np.zeros(0, int)
        self.nDiv = 0
        if self.strDiv is not None and self.strDiv.size and \
                self.strDiv.max() > 0:
            self.nDiv = int(self.strDiv.max())
            self._gather_targets(freg[:self.nDiv])
        self.divFcOr = np.zeros(len(self.divFc))
        self.ifdiv = np.zeros(self.nDiv, int)

    def _surface_ends(self, iFs):
        """Vertices of the faces of surface iFs that touch only one face
        of that surface (its ends), in face order."""
        k = kernels.load("mesh")
        if k is not None:
            ends, n = k.surface_ends(iFs, self.fsFcP, self.fsFc, self.fcVx,
                                     self.vxFcP, self.vxFc, self.fcFs)
            return [int(v) for v in ends[:n]]
        ends = []
        for iFc in self._faces_of_surface(iFs):
            for iVx in self.fcVx[iFc - 1]:
                fcs = self._faces_of_vertex(iVx)
                if np.count_nonzero(self.fcFs[fcs - 1] == iFs) == 1:
                    ends.append(int(iVx))
        return ends

    # ---- cells on closed flux surfaces
    def _closed_surfaces(self):
        if self.topo is not None and self.topoID == 0:
            ft = self.cvFt
            closed = np.zeros(self.nCv, bool)
            ok = ft > 0
            closed[ok] = self.ftReg[ft[ok] - 1] == 1
        elif self.nreg in (2, 4, 5, 8):
            closed = self.cvReg % 4 == 1
        else:
            closed = self.cvReg == 1
        closed[self.nCi:] = False                 # guard cells never
        self.cvOnClosedSurface = closed

    # ---- direction in which psi grows radially
    def _five_point_stencil(self):
        """With b2mndr_use_9pt_stencil 0 (classical grids only) B2.5
        drops the cross terms: fcQalf(:,1) and fcQgam(:,1) of the
        poloidal faces, fcQgam(:,1) and fcQbet(:,0) of the radial ones."""
        if self.b2mn.get_int("b2mndr_use_9pt_stencil", 1) != 0:
            return
        if self.isClassicalGrid != 1:
            raise MeshError("5-point stencil option not supported for "
                            "unstructured grids")
        nfx = int(self.imapFcx.max())
        self.fcQalf = self.fcQalf.copy()
        self.fcQalf[:nfx, 1] = 0.0
        gam, bet = self.fcQgam.copy(), self.fcQbet.copy()
        gam[:, 1] = 0.0
        bet[nfx:, 0] = 0.0
        self._extra["fcQgam"], self._extra["fcQbet"] = gam, bet

    def _psi_direction(self):
        self.psi_increasing = True
        if self.topo is not None and self.topoID == 0:
            return
        flat = np.max(np.abs(self.fsPsi)) == 0.0 if self.nFs else True
        if self.nreg == 2 and self.tgVx.size:
            t = self.tgVx[0]
            for iFc in self._faces_of_vertex(t):
                if np.all(self.cvReg[self.fcCv[iFc - 1] - 1] == 1):
                    a, b = self.fcVx[iFc - 1]
                    iVx = b if a == t else a
                    self.psi_increasing = bool(
                        self._psi(iVx) < self._psi(t) or flat)
            return
        x = 0
        if self.nreg in (4, 5) and self.nXpt >= 1:
            x = 1
        elif self.nreg >= 7 and self.nXpt >= 1:
            if np.any(self.cvReg[self._cells_of_vertex(self.Xpt[0]) - 1]
                      == 1):
                x = 1
            elif self.nXpt >= 2:
                x = 2
        if x == 0:
            return
        X = self.Xpt[x - 1]
        for iCv in self._cells_of_vertex(X):
            if self.cvReg[iCv - 1] != 1:
                continue
            start, count = self.cvVxP[iCv - 1]
            for iVx in self.cvVx[start - 1:start - 1 + count]:
                if self.vxFs[iVx - 1] == self.vxFs[X - 1]:
                    continue
                self.psi_increasing = bool(self._psi(iVx) < self._psi(X)
                                           or flat)
                return

    def _psi(self, iVx):
        iFs = self.vxFs[iVx - 1]
        if iFs <= 0:
            raise MeshError("vertex %d without flux surface" % iVx)
        return self.fsPsi[iFs - 1]

    # ---- target faces from the private region to the SOL, strike faces
    def _orient_targets(self):
        if self.topo is not None and self.geometryID == 4 and \
                self.nDiv == 2 and len(self.Opt) >= 1:
            primary = [x for x, p in zip(self.Xpt, self.isPrimaryXpt)
                       if p == 1]
            if primary and self.vxY[primary[-1] - 1] > \
                    self.vxY[self.Opt[0] - 1]:
                self.divFcP = self.divFcP[::-1].copy()
                for a in (self.strDiv, self.tgDiv):
                    a[:] = np.where(a == 1, 2, np.where(a == 2, 1, a))
        if self.topo is not None and self.topoID == 0:
            self._orient_by_records()
        elif self.strDiv is not None and self.nStr > 0 and self.nDiv > 0:
            self._orient_by_strikes()

    def _target(self, i):
        start, count = self.divFcP[i - 1]
        return slice(start - 1, start - 1 + count)

    def _reverse_if(self, i, psi1, psi2):
        if (self.psi_increasing and psi1 > psi2) or \
                (not self.psi_increasing and psi2 > psi1):
            s = self._target(i)
            self.divFc[s] = self.divFc[s][::-1]

    def _orient_by_records(self):
        """Topology records: the strike point of the primary X-point
        (else the first) marks the strike face; the list runs to growing
        psi of the surfaces nearest its ends."""
        primary = set(int(x) for x, p in zip(self.Xpt, self.isPrimaryXpt)
                      if p == 1)
        for i in range(1, self.nDiv + 1):
            mine = np.flatnonzero(self.strDiv == i)
            points = list(self.strVx[mine]) + list(self.tgVx[self.tgDiv == i])
            if not points:
                continue
            ivdiv = points[0]
            if len(points) > 1:
                for k in mine:
                    if int(self.strXpt[k]) in primary:
                        ivdiv = self.strVx[k]
                        break
            faces = self.divFc[self._target(i)]
            surf = [int(self.vxFs[self.fcVx[f - 1] - 1].max()) for f in faces]
            first = next((s for s in surf if s), 0)
            last = next((s for s in surf[::-1] if s), 0)
            if first > 0 and last > 0:
                self._reverse_if(i, self.fsPsi[first - 1],
                                 self.fsPsi[last - 1])
            faces = self.divFc[self._target(i)]
            for k in range(len(faces) - 1):
                if ivdiv in self.fcVx[faces[k] - 1] and \
                        ivdiv in self.fcVx[faces[k + 1] - 1]:
                    self.ifdiv[i - 1] = k + 2
                    break
            else:
                raise MeshError("no target face for strike point")

    def _end_psi(self, faces):
        """psi of the first face with a vertex on a flux surface (the
        mean when both are), 0 if none."""
        for iFc in faces:
            fs = self.vxFs[self.fcVx[iFc - 1] - 1]
            if np.all(fs != 0):
                return 0.5 * (self.fsPsi[fs[0] - 1] + self.fsPsi[fs[1] - 1])
            if np.any(fs != 0):
                return self.fsPsi[fs[fs != 0][0] - 1]
        return 0.0

    def _orient_by_strikes(self):
        """Without records: the list runs to growing psi; the strike face
        is the one whose strike vertex is its lower-psi end (the strike
        point of a separatrix when a target has two)."""
        strikes = set()
        for k in range(min(max(1, self.nXpt), len(self.strVxP))):
            start, count = self.strVxP[k]
            strikes.update(int(v) for v in self.strVx[start - 1:
                                                      start - 1 + count])
        for i in range(1, int(self.strDiv.max()) + 1):
            faces = self.divFc[self._target(i)]
            self._reverse_if(i, self._end_psi(faces),
                             self._end_psi(faces[::-1]))
            found = False
            for j, iFc in enumerate(self.divFc[self._target(i)], 1):
                v1, v2 = self.fcVx[iFc - 1]
                for v, w in ((v1, v2), (v2, v1)):
                    if v not in strikes:
                        continue
                    pv, pw = self.vxFpsi[v - 1], self.vxFpsi[w - 1]
                    if not (pv <= pw if self.psi_increasing else pv > pw):
                        continue
                    if self.ifdiv[i - 1] == 0:
                        found = True
                        self.ifdiv[i - 1] = j
                    elif self.vxFs[v - 1] == self.iFssep or (
                            self.iFssep2 > 0 and
                            self.vxFs[v - 1] == self.iFssep2):
                        self.ifdiv[i - 1] = j
            if not (found or self.nXpt == 0):
                raise MeshError("no matching face for a strike point")

    # ---- boundary conditions of the faces (b2.boundary.parameters)
    def _boundary_conditions(self, folder):
        """fcBcNo: the boundary condition of each face (0 for none);
        bcRanges: the range of the face labels of each boundary condition
        (mesh.specs); divFcOr: +1 where a target face's first cell has the
        lower number, -1 where it has the higher, for faces under a
        boundary condition."""
        self.fcBcNo = np.zeros(self.nFc, int)
        self.bcRanges = []
        if self.b2mn.get_int("b2stbc_boundary_namelist", 0) != 1:
            return
        specs = boundary_specs(folder)
        if specs is None:
            raise MeshError("No b2.boundary.parameters")
        try:
            self.bcRanges = label_ranges(self, specs)
        except ValueError as err:
            raise MeshError(str(err))
        under = np.zeros(self.nFc, bool)
        for ib, (lo, hi) in enumerate(self.bcRanges, 1):
            sel = (self.fcLbl >= lo) & (self.fcLbl <= hi)
            if not np.any(sel):
                raise MeshError("No faces found for boundary condition "
                                "= %3d" % ib)
            self.fcBcNo[sel] = ib
            under |= sel
        if self.divFc.size:
            cv = self.fcCv[self.divFc - 1]
            sign = np.sign(cv[:, 1] - cv[:, 0]).astype(float)
            self.divFcOr = np.where(under[self.divFc - 1], sign, 0.0)


def reverse_classical(mesh):
    """The classical indices (ix, iy) of every cell ("cv"), x-face
    ("fcx"), y-face ("fcy") and vertex ("vx"); -2 where there is none
    (all of them on an unstructured grid)."""
    out = {}
    for key, n in (("cv", mesh.nCv), ("fcx", mesh.nFc), ("fcy", mesh.nFc),
                   ("vx", mesh.nVx)):
        out[key] = (np.full(n, -2, np.int32), np.full(n, -2, np.int32))
    if mesh.isClassicalGrid != 1:
        return out
    for key, name in (("cv", "imapCv"), ("fcx", "imapFcx"),
                      ("fcy", "imapFcy"), ("vx", "imapVx")):
        imap = getattr(mesh, name)            # (nx + 2, ny + 2), from -1
        ix, iy = out[key]
        jx, jy = np.meshgrid(np.arange(-1, mesh.nx + 1),
                             np.arange(-1, mesh.ny + 1), indexing="ij")
        # the last (ix, iy) of a number counts, iy outer and ix inner
        order = np.lexsort((jx.ravel(), jy.ravel()))[::-1]
        k = imap.ravel()[order]
        k, first = np.unique(k, return_index=True)
        keep = k > 0
        ix[k[keep] - 1] = jx.ravel()[order][first[keep]]
        iy[k[keep] - 1] = jy.ravel()[order][first[keep]]
    return out


def load(folder, grid=None):
    """Mesh of the run in folder."""
    return Mesh(folder, grid)
