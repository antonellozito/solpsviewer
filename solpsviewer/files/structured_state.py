"""The plasma state of a structured run (b2fstate or b2fstati, b2fplasma
of versions 3.0 and 3.1) in the layout of 3.2, as B2.5 converts it
(b2us: b2rups reads the state, prep_plasma maps it to the unstructured
grid).

Structured arrays are (-1:nx, -1:ny, ...). The maps of the converted grid
(imapCv, imapFcx, imapFcy of b2fgmtry, (nx+2, ny+2), 0 where there is no
cell or face) give the 3.2 cell and face numbers:
- cell arrays: cell (ix, iy) goes to imapCv(ix, iy), the four corner guard
  cells are dropped;
- face arrays (..., 0:1 face, 0:1 component, ...): the x-face of (ix, iy),
  ix 0..nx, iy 0..ny-1, goes to imapFcx(ix, iy) with both components of
  face 0, the y-face, ix 0..nx-1, iy 0..ny, to imapFcy(ix, iy) with both
  components of face 1. A 3.0 face array (..., 0:1, ...) holds one value
  per face: the poloidal component on x-faces, the radial component on
  y-faces, the other component is zero;
- cell values used on faces (chvemx, fllime, fllimvisc, ...): x- and
  y-face of (ix, iy) both take the value of (ix, iy).
No sign changes. Every result is the flat Fortran-order array of the 3.2
record (cells nCv, faces nFc), or None."""

import numpy as np

# 3.0 and 3.1 face arrays: the face index (0 x-face, 1 y-face) follows
# the two cell indices
FACE = set("""uadia fna fhe fhi fhn fch fch_32 fch_52 fch_p fhm fkt fzt
    fna_mdf fhe_mdf fhi_mdf fna_fcor fna_nodrift fna_he fnaPSch fhePSch
    fhiPSch fna_eir fne_eir fhe_eir fhi_eir fna_32 fna_52 fni_32 fni_52
    fne_32 fne_52 fchdia fchin fchvispar fchvisper fchvisq fchviskt
    fchinert fchanml vaecrb vadia wadia veecrb vedia floe_noc floi_noc
    fch0 fchp fhe0 fhep fhet fhi0 fhip fhit fna0 fnap fne fni fmo fht fhj
    fhp calf cdna cdpa cddi cdkt cdzt chce chci chve chvi csig csigin cvla
    cvsa cvsa_cl fllim0fna fllim0fhi csig_an calf_an""".split())
# cell arrays (any trailing dimensions)
CELL = set("""na ne ua te ti tn po kt zt kinrgy na0 nap ne0 ne2 nep ni ni0
    pb po0 pop te0 tep ti0 tip ua0 uap resco reshe reshi resmo resmt respo
    reskt reszt sch she shi smo smq sna sne rsana rsahi rsamo rrana rrahi
    rramo rqahe rqrad rqbrm rcxna rcxhi rcxmo b2stbr_sna b2stbr_smo
    b2stbr_she b2stbr_shi b2stbr_sch b2stbr_sne b2stbc_sna b2stbc_smo
    b2stbc_she b2stbc_shi b2stbc_sch b2stbc_sne b2stbm_sna b2stbm_smo
    b2stbm_she b2stbm_shi b2stbm_sch b2stbm_sne b2sihs_divue b2sihs_divua
    b2sihs_exbe b2sihs_exba b2sihs_visa b2sihs_joule b2sihs_fraa b2sihs_str
    b2npmo_smaf b2npmo_smag b2npmo_smav smpr smpt smfr smcf ext_sna ext_smo
    ext_she ext_shi ext_sch ext_sne ceqp cthe cthi fllim_al_c sig0 hce0
    alf0 hci0 hcib dpa0 dna0 vsa0 vla0 dkt0 dzt0""".split())
# cell arrays B2.5 keeps on the faces in 3.2
CELL_ON_FACES = set("""chvemx chvimx fllime fllimi fllimvisc facdrift
    fac_ExB fac_vis f_luc_ke f_luc_ki f_luc_et f_luc_sg f_luc_al fllim_ke
    fllim_ki fllim_al""".split())
# records without grid dimensions, read as they are
PLAIN = set("""label zamin zamax zn am time nstra sclstra
    sclrtio""".split())
# the geometry records of a structured b2fplasma: the 3.2 geometry is that
# of the converted b2fgmtry, they are not mapped here
GEOMETRY = set("bb crx cry ffbz fpsi gs hx hy qz qc qs vol pbs".split())

# state records b2rups gives when the file has none: a copy of another
# record, or zeros
STATE_COPY = {"tn": "ti"}
STATE_ZERO = set("kt zt fhn fhm fkt fzt fchviskt".split())
# state records 3.0 files older than 03.000.005 lack (b2rups)
OLD_COPY = {"fna_mdf": "fna", "fhe_mdf": "fhe", "fhi_mdf": "fhi",
            "fna_fcor": "fna", "fna_nodrift": "fna", "fna_he": "fna",
            "fna_eir": "fna", "fhe_eir": "fhe", "fhi_eir": "fhi"}
OLD_ZERO = set("""fnaPSch fhePSch fhiPSch fchdia fchin fchvispar fchvisper
    fchvisq fchinert vaecrb vadia wadia veecrb vedia floe_noc
    floi_noc""".split())
# the records of zeros above that are per species
PER_SPECIES = set("fhm uadia fnaPSch vaecrb vadia wadia".split())


def is_structured(cf):
    """True for a cf file (CfFile) of a structured run: VERSION before
    03.002.000."""
    return cf.version < "03.002.000"


class StructuredMap:
    """Maps the records of a structured state or plasma file to the 3.2
    layout. imapCv, imapFcx, imapFcy: (nx+2, ny+2) arrays of the 3.2 cell
    and face numbers of (ix+1, iy+1), 0 for none; nCv, nFc, ns the 3.2
    sizes."""

    def __init__(self, imapCv, imapFcx, imapFcy, nCv, nFc, ns):
        self.nCv, self.nFc, self.ns = int(nCv), int(nFc), int(ns)
        shape = np.shape(imapCv)
        self.nx, self.ny = shape[0] - 2, shape[1] - 2
        self.n2 = shape[0] * shape[1]
        ix, iy = np.meshgrid(np.arange(-1, self.nx + 1),
                             np.arange(-1, self.ny + 1), indexing="ij")
        inx = (ix >= 0) & (ix < self.nx)
        iny = (iy >= 0) & (iy < self.ny)
        # the cells and faces prep_plasma fills
        self.cells = self._pairs(imapCv, inx | iny)
        self.xfaces = self._pairs(imapFcx, (ix >= 0) & iny)
        self.yfaces = self._pairs(imapFcy, inx & (iy >= 0))

    @staticmethod
    def _pairs(imap, where):
        """(3.2 numbers from 0, flat structured indices) of the entries
        of imap that are set inside where."""
        m = np.asarray(imap).ravel(order="F")
        k = np.flatnonzero(where.ravel(order="F") & (m != 0))
        return m[k] - 1, k

    # ------------------------------------------------------------ kinds
    def cell(self, a):
        """A cell array (n2, ...) as (nCv, ...)."""
        a = np.asarray(a, float).reshape(-1, self.n2)
        dst, src = self.cells
        out = np.zeros((a.shape[0], self.nCv))
        out[:, dst] = a[:, src]
        return out.ravel()

    def face(self, a, components):
        """A face array as (nFc, 0:1, ...). components 2: a 3.1 array
        (n2, 0:1 face, 0:1 component, ...); 1: a 3.0 array (n2, 0:1 face,
        ...), the x-face value is the poloidal component, the y-face
        value the radial one."""
        a = np.asarray(a, float)
        out = np.zeros((a.size // (self.n2 * 2 * components), 2, self.nFc))
        (xd, xs), (yd, ys) = self.xfaces, self.yfaces
        if components == 2:
            a = a.reshape(-1, 2, 2, self.n2)
            out[:, :, xd] = a[:, :, 0, xs]
            out[:, :, yd] = a[:, :, 1, ys]
        else:
            a = a.reshape(-1, 2, self.n2)
            out[:, 0, xd] = a[:, 0, xs]
            out[:, 1, yd] = a[:, 1, ys]
        return out.ravel()

    def cell_on_faces(self, a):
        """A cell array (n2, ...) as a face array (nFc, ...): both faces
        of (ix, iy) take its value."""
        a = np.asarray(a, float).reshape(-1, self.n2)
        out = np.zeros((a.shape[0], self.nFc))
        for dst, src in (self.xfaces, self.yfaces):
            out[:, dst] = a[:, src]
        return out.ravel()

    # ------------------------------------------------------------ records
    def plasma(self, cf, label):
        """The record label of a structured file (CfFile) in the 3.2
        layout, None when the file has none or it is not mapped here
        (geometry, unknown names)."""
        if label == "nCv,nFc,ns":
            return np.array([self.nCv, self.nFc, self.ns])
        a = cf.get(label)
        if a is None or label in PLAIN:
            return a
        if label in CELL:
            self._check(a, 1, label)
            return self.cell(a)
        if label in CELL_ON_FACES:
            self._check(a, 1, label)
            return self.cell_on_faces(a)
        if label in FACE:
            k = 2 if cf.version >= "03.001.000" else 1
            if label == "fch_p" and a.size == self.n2:
                a = np.concatenate([a, np.zeros(self.n2)])  # x-faces only
            self._check(a, 2 * k, label)
            return self.face(a, k)
        return None

    def _check(self, a, k, label):
        if a.size % (self.n2 * k):
            raise ValueError("%s: %d values, not a multiple of %d" % (
                label, a.size, self.n2 * k))

    def state(self, cf, label):
        """The record label of a structured b2fstate or b2fstati as B2.5
        holds it after the conversion: what the file has, mapped, and for
        what it has not the values b2rups gives (tn = ti; kt, zt, fhn,
        fhm, fkt, fzt, fchviskt zero; for older files ne from the mean
        charges, uadia zero, fch_32/fch_52 from fch, time 0, fch_p from
        fch, the records added in 03.000.005 copied or zero). The fluxes
        older files derive from geometry and rates (fni_32, fni_52,
        fne_32, fne_52, fne_eir before 03.000.005, kinrgy before
        01.001.009) are None."""
        a = self.plasma(cf, label)
        if a is not None:
            return a
        v = cf.version
        if label in STATE_COPY:
            return self.state(cf, STATE_COPY[label])
        if label in STATE_ZERO:
            return self._zeros(label)
        if label == "ne":
            na, lo, hi = (cf.get(n) for n in ("na", "zamin", "zamax"))
            rza = (np.asarray(lo) + np.asarray(hi)) / 2
            ne = np.asarray(na, float).reshape(-1, self.n2).T @ rza
            return self.cell(ne)
        if label == "time":
            return np.zeros(1)
        if label in ("uadia", "fch_32", "fch_52", "fch_p"):
            out = self._zeros(label).reshape(-1, 2, self.nFc)
            if label != "uadia":
                fch = self.state(cf, "fch").reshape(2, self.nFc)
                d = 1 if label == "fch_52" else 0
                f = (self.xfaces, self.yfaces)[d][0]
                out[0, d, f] = fch[d, f]
            return out.ravel()
        if v < "03.000.005":
            if label in OLD_COPY:
                return self.state(cf, OLD_COPY[label])
            if label in OLD_ZERO:
                return self._zeros(label)
            if label in ("fna_32", "fna_52"):
                fna = self.state(cf, "fna").reshape(-1, 2, self.nFc)
                out = np.zeros_like(fna)
                d = 0 if label == "fna_32" else 1
                out[:, d] = fna[:, d]
                return out.ravel()
        return None

    def _zeros(self, label):
        n = self.nCv if label in ("kt", "zt") else 2 * self.nFc
        return np.zeros(n * (self.ns if label in PER_SPECIES else 1))
