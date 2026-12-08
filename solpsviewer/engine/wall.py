"""The wall stack of the request language: fields on the wall elements
(the B2.5 wall elements first, those of the EIRENE wall after them), the
wall labels and guiwfld, which sends the top field. The B2.5 wall
elements are the boundary faces of the open flux tubes in their order
along the boundary (mesh.wall); a face flux on them is its value on the
face divided by the face area, positive into the wall."""

import numpy as np

from ..mesh import messages
from ..mesh.wall import guard_places, init_wall_elements
from .stack import OPS, WORD, clip4
from .texts import plot_label


class WField:
    """A wall stack entry: values (n, nz), component names, label."""

    def __init__(self, values, texts, label=""):
        self.values = np.asarray(values, float)
        if self.values.ndim == 1:
            self.values = self.values[:, None]
        self.texts = list(texts)[:self.values.shape[1]]
        while len(self.texts) < self.values.shape[1]:
            self.texts.append(" ")
        self.label = label

    @property
    def nz(self):
        return self.values.shape[1]


def wall(r):
    """The wall elements of run r (mesh.wall.Wall), made once."""
    if "_wall" not in r.__dict__:
        r.__dict__["_wall"] = init_wall_elements(r.mesh)
    return r.__dict__["_wall"]


def wword(*names, needs=None):
    """A wall word: f(m) pushes its field with push() or answers."""
    def deco(f):
        f.needs = needs
        for n in names:
            key = n[:WORD]
            if key in OPS:
                raise RuntimeError("wall word %s taken" % key)
            OPS[key] = f
        return f
    return deco


def push(m, values, texts, desc):
    """values (nbnd, nz) on the wall stack with the label of desc."""
    r = m.run
    m.wwork.append(WField(values, texts, plot_label(desc, r.time,
                                                    r.run_label)))


def label(desc, texts, source):
    """A wall label: source(m) gives the values (nbnd, nz), or None when
    the label pushes nothing; texts a name of engine.texts.Texts or a
    function of the run."""
    def f(m):
        v = source(m)
        if v is None:
            return
        t = texts(m.run) if callable(texts) else getattr(m.run.texts, texts)
        push(m, v, t, desc)
    return f


def wall_texts(r):
    """textwl: the species, then the EIRENE atoms, molecules and test
    ions of a coupled run."""
    from .eirene import neutrals
    out = list(r.texts.species)
    nt = neutrals(r) if r.b2mn.get_int("b2mndr_eirene", 0) else None
    if nt is not None:
        for k in range(3):
            out += list(nt.names[k][:nt.n[k]])
    return out


# ---------------------------------------------------------------- guiwfld
@wword("guiwfld")
def _guiwfld(m):
    m.need(wfields=1)
    t = m.wwork.pop()
    m.out.append(messages.message(
        74, label=t.label.rstrip(), location=3, n=len(t.values), ncol=t.nz,
        columns=[s.rstrip() for s in t.texts],
        values=clip4(t.values.T.ravel()), nvx=0, vertex=np.zeros(0)))


# ---------------------------------------------------------------- geometry
def _ends(m):
    w = wall(m.run)
    n = w.nbnd
    return w.r1[:n], w.z1[:n], w.r2[:n], w.z2[:n]


def _length(m):
    r1, z1, r2, z2 = _ends(m)
    return np.sqrt((r2 - r1) ** 2 + (z2 - z1) ** 2)


def _distance(m):
    r1, z1, r2, z2 = _ends(m)
    ln = _length(m)
    d = np.zeros(len(ln))
    for i in range(len(ln)):
        if i == 0:
            d[i] = 0.5 * ln[i]
        else:
            d[i] = d[i - 1] + 0.5 * (ln[i - 1] + ln[i]) + \
                np.sqrt((r1[i] - r2[i - 1]) ** 2 + (z1[i] - z2[i - 1]) ** 2)
    return d


def _area(m):
    w = wall(m.run)
    return m.run.mesh.fcS[w.imapfc - 1]


for _n, _d, _f in (
        ("wallarea", "Wall area (m^{2})", _area),
        ("r1", "Wall start R position (m)", lambda m: _ends(m)[0]),
        ("r2", "Wall end R position (m)", lambda m: _ends(m)[2]),
        ("z1", "Wall start Z position (m)", lambda m: _ends(m)[1]),
        ("z2", "Wall end Z position (m)", lambda m: _ends(m)[3]),
        ("ibnd", "ibnd", lambda m: np.arange(1.0, wall(m.run).nbnd + 1)),
        ("walldist", "Distance along wall (m)", _distance),
        ("wallngth", "Wall length (m)", _length)):
    wword(_n)(label(_d, "blank", _f))


def _classical(m):
    if m.run.mesh.isClassicalGrid != 1:
        m.console.append(" Option only available if the base grid is "
                         "classical! Skipping...\n")
        return False
    return True


def _places(m):
    r = m.run
    w = wall(r)
    if "places" not in w.__dict__:
        w.places = guard_places(r.mesh, w)
    return w.places


_SIDES = {"north": ("North boundary", 1, lambda me: me.ny),
          "south": ("South boundary", 1, lambda me: -1),
          "west": ("West boundary", 0, lambda me: -1),
          "east": ("East boundary", 0, lambda me: me.nx)}


def _side(name):
    desc, k, at = _SIDES[name]

    def f(m):
        if not _classical(m):
            return None
        return np.where(_places(m)[k] == at(m.run.mesh), 1.0, 0.0)
    return label(desc, "blank", f)


def _place(k):
    def f(m):
        if not _classical(m):
            return None
        return _places(m)[k].astype(float)
    return f


for _n in _SIDES:
    wword(_n)(_side(_n))
wword("imapx")(label("imapx", "blank", _place(0)))
wword("imapy")(label("imapy", "blank", _place(1)))


# ------------------------------------------------------------------ masks
def _popped(m, name, k):
    m.ints.pop()
    m.console.append(' "%s" option with %12d\n' % (name, k))


@wword("nseg")
def _nseg(m):
    m.need(ints=1)
    w = wall(m.run)
    k = m.ints[-1]
    if abs(k) > w.nsegments:
        m.console.append(" No such wall segment\n")
        return
    d = np.zeros(w.nbnd)
    if k == 0:
        for i in range(w.nsegments):
            d[w.begin[i] - 1:w.end[i]] = float(i + 1)
    elif k > 0:
        d[w.begin[k - 1] - 1:w.end[k - 1]] = 1.0
    else:
        d[:] = 1.0
        d[w.begin[-k - 1] - 1:w.end[-k - 1]] = 0.0
    _popped(m, "nseg", k)
    push(m, d, m.run.texts.blank, "Wall segment")


# element masks: 1 where the element number (from 1) compares true with
# the integer; component masks: the same with the component (from 0)
_COMPARE = {"lt": np.less, "le": np.less_equal, "eq": np.equal,
            "ne": np.not_equal, "gt": np.greater, "ge": np.greater_equal}


def _mask(name, comp):
    cmp = _COMPARE[name[-2:]]

    def f(m):
        m.need(ints=1)
        r = m.run
        k = m.ints[-1]
        if comp:
            t = wall_texts(r)
            nz = len(t)
            v = np.repeat(cmp(np.arange(nz), k)[None, :], wall(r).nbnd, 0)
        else:
            v = cmp(np.arange(1, wall(r).nbnd + 1), k)
        _popped(m, name, k)
        push(m, v.astype(float), wall_texts(r) if comp else r.texts.blank,
             name)
    return f


for _c in _COMPARE:
    wword("iw" + _c)(_mask("iw" + _c, False))
    wword("isw" + _c)(_mask("isw" + _c, True))


# ------------------------------------------------------------ face fluxes
def face_flux(r, f):
    """sg (f(face, 0) + f(face, 1)) / face area on the elements: f
    (nFc, 2) or (nFc, 2, nz); sg +1 when the guard cell is the second
    cell of the face."""
    w = wall(r)
    me = r.mesh
    fc = w.imapfc - 1
    cv = me.fcCv[fc]
    sg = np.where(cv[:, 1] == cv.max(axis=1), 1.0, -1.0)
    f = np.asarray(f, float)
    s = f[fc, 0] + f[fc, 1]
    if s.ndim == 1:
        s = s[:, None]
    return sg[:, None] * s / me.fcS[fc][:, None]


def _fnt(r):
    """fht less its other terms (as fntx), divided by 1 - BoRiS."""
    w = r.fht - r.fhe - r.fhi - r.fhn - r.fhj
    for s in range(r.ns):
        w = w - r.fhp[:, :, s] - r.fhm[:, :, s] * (1.0 - r.BoRiS)
    if r.BoRiS != 1.0:
        return w / (1.0 - r.BoRiS)
    return np.zeros_like(w)


_FLUXES = (
    ("wallfne", "fne", "Wall electron flux (m^{-2}.s^{-1})"),
    ("wallfmo", "fmo", "Wall flux of parallel momentum (N.m^{-2})"),
    ("wallfhe", "fhe", "Wall electron energy flux (W.m^{-2})"),
    ("wallfhi", "fhi", "Wall ion energy flux (W.m^{-2})"),
    ("wallfhn", "fhn", "Wall fluid neutral energy flux (W.m^{-2})"),
    ("wallfhj", "fhj", "Wall electrostatic energy flux (W.m^{-2})"),
    ("wallfhp", "fhp", "Wall potential energy flux (W.m^{-2})"),
    ("wallfhm", "fhm", "Wall parallel kinetic energy flux (W.m^{-2})"),
    ("wallfnt", _fnt, "Wall pressure work energy flux (W.m^{-2})"),
    ("wallfkt", "fkt", "Wall E\\mU\\dB turbulent energy flux (W.m^{-2})"),
    ("wallfch", "fch", "Wall current density (A.m^{-2})"),
    ("wnapll", "fna_pll", "Wall parallel particle flux (m^{-2}.s^{-1})"),
    ("wnananm", "fna_nanom",
     "Wall density diffusion particle flux (m^{-2}.s^{-1})"),
    ("wnapanm", "fna_panom",
     "Wall pressure diffusion particle flux (m^{-2}.s^{-1})"),
    ("wnapnch", "fna_pinch", "Wall pinch particle flux (m^{-2}.s^{-1})"),
    ("wnaecrb", "fna_ecrb", "Wall ExB drift particle flux (m^{-2}.s^{-1})"),
    ("wnadia", "fna_dia", "Wall grad-B drift particle flux (m^{-2}.s^{-1})"),
    ("wnach", "fna_ch",
     "Wall particle flux carried by currents (m^{-2}.s^{-1})"),
    ("wmoflua", "fmo_flua", "Wall convected momentum flux (N.m^{-2})"),
    ("wmocvsa", "fmo_cvsa", "Wall viscous momentum flux (N.m^{-2})"),
    ("wmohybr", "fmo_hybr",
     "Wall hybrid correction of momentum flux (N.m^{-2})"),
    ("wheconv", "fhe_conv", "Wall convective electron heat flux (W.m^{-2})"),
    ("whecond", "fhe_cond", "Wall conductive electron heat flux (W.m^{-2})"),
    ("whethj", "fhe_thermj",
     "Wall thermoelectric electron heat flux (W.m^{-2})"),
    ("whedia", "fhe_dia", "Wall diamagnetic electron heat flux (W.m^{-2})"),
    ("whestr", "fhe_strange",
     "Wall anomalous convective el. heat flux (W.m^{-2})"),
    ("whiconv", "fhi_conv", "Wall convective ion heat flux (W.m^{-2})"),
    ("whicond", "fhi_cond", "Wall conductive ion heat flux (W.m^{-2})"),
    ("whidia", "fhi_dia", "Wall diamagnetic ion heat flux (W.m^{-2})"),
    ("whistr", "fhi_strange",
     "Wall anomalous convective ion heat flux (W.m^{-2})"),
    ("whiinrt", "fhi_inert",
     "Wall ion heat flux by inertia current (W.m^{-2})"),
    ("whivspa", "fhi_vispar",
     "Wall ion heat flux by par. visc. current (W.m^{-2})"),
    ("whivspe", "fhi_visper",
     "Wall ion heat flux by perp. visc. current (W.m^{-2})"),
    ("whivisq", "fhi_visq",
     "Wall ion heat flux by q visc. current (W.m^{-2})"),
    ("whianml", "fhi_anml",
     "Wall ion heat flux by anomalous current (W.m^{-2})"),
    ("whivskt", "fhi_viskt",
     "Wall ion heat flux by kt-model current (W.m^{-2})"),
    ("whivzh", "fhi_vzh", "Wall Zhdanov viscous ion heat flux (W.m^{-2})"),
    ("wchp", lambda r: r.fch_p[:, 0],
     "Wall parallel current, poloidal part (A.m^{-2})"),
    ("wchdia", "fchdia", "Wall diamagnetic current (A.m^{-2})"),
    ("wchanml", "fchanml", "Wall anomalous current (A.m^{-2})"),
    ("wchinrt", "fchinert", "Wall inertia and gyroviscosity current "
     "(A.m^{-2})"),
    ("wchvspa", "fchvispar", "Wall parallel viscosity current (A.m^{-2})"),
    ("wchvspe", "fchvisper",
     "Wall perpendicular viscosity current (A.m^{-2})"),
    ("wchvisq", "fchvisq", "Wall heat flux viscosity current (A.m^{-2})"),
    ("wchvskt", "fchviskt",
     "Wall kt-model Reynolds stress current (A.m^{-2})"),
    ("wchn", "fchin", "Wall current of the neutrals (A.m^{-2})"))


def _flux_label(source, desc):
    def values(m):
        r = m.run
        if callable(source):
            f = source(r)
            if f.ndim == 1:                 # wchp: the poloidal part only
                g = np.zeros((len(f), 2))
                g[:, 0] = f
                f = g
        else:
            f = getattr(r, source)
        return face_flux(r, f)

    def texts(r):
        f = source if isinstance(source, str) else None
        if f is not None and getattr(r, f).ndim == 3:
            return r.texts.species
        return r.texts.blank
    return label(desc, texts, values)


def _absent(source):
    """The needs of a wall flux part: its record absent from the run."""
    if callable(source):
        return None
    return lambda r: r.absent(source)


for _n, _s, _d in _FLUXES:
    wword(_n, needs=_absent(_s))(_flux_label(_s, _d))


# ------------------------------------------------- the wall model values
def phi_applied(r):
    """The applied potential at the face of each element: of the first
    boundary condition of kind S, N, E, W or A whose faces hold it
    (bcpot 1, 4, 21, 22: potpar(1); 3, 11: potpar(2); 7: the boundary
    value, 0 after a run), 0 without the boundary namelist."""
    from ..files.inputs import boundary_potentials
    w = wall(r)
    out = np.zeros(w.nbnd)
    if r.b2mn.get_int("b2stbc_boundary_namelist", 0) != 1:
        return out
    pots = boundary_potentials(r.folder) or []
    ranges = r.mesh.bcRanges
    lbl = r.mesh.fcLbl[w.imapfc - 1]
    done = np.zeros(w.nbnd, bool)
    for (ch, bcpot, p1, p2), (lo, hi) in zip(pots, ranges):
        if ch not in "SNEWA" or ch == " ":
            continue
        hit = ~done & (lbl >= lo) & (lbl <= hi)
        if bcpot in (1, 4, 21, 22):
            out[hit] = p1
        elif bcpot in (3, 11):
            out[hit] = p2
        done |= hit
    return out


def model_values(r):
    """{incident_energy (nbnd, ns), wall_flux (nbnd, ns), wall_heatflux
    (nbnd,)}: Ti and the charges on the face (weighted with the
    cell-to-face distances), the potential of the guard cell; the ions
    at 2 Ti + Z e (phi_guard - phi_applied) (2 Ti the mean energy the
    ions of a Maxwellian flux bring to the wall), the neutrals at Ti,
    those of the EIRENE atoms at the mean energy of the atoms EIRENE has
    hitting the element where it has them (engine.impact); the fluxes
    into the wall, negative values taken as 0."""
    if "_wallmodel" in r.__dict__:
        return r.__dict__["_wallmodel"]
    from .impact import atom_energies
    from .run import EV
    w = wall(r)
    me = r.mesh
    fc = w.imapfc - 1
    cv = me.fcCv[fc]
    icv = cv.max(axis=1) - 1
    sg = np.where(cv[:, 1] - 1 == icv, 1.0, -1.0)
    c1, c2 = cv[:, 0] - 1, cv[:, 1] - 1
    h1, h2 = me.fcHc[fc, 0], me.fcHc[fc, 1]
    hs = h1 + h2
    zaf = (r.rza[c1] * h2[:, None] + r.rza[c2] * h1[:, None]) / hs[:, None]
    tif = (r.ti[c1] * h2 + r.ti[c2] * h1) / hs
    phi = phi_applied(r)
    ti = np.where(np.asarray(r.zamin) != 0.0, 2.0, 1.0)
    ei = atom_energies(r, np.maximum(0.0, (tif / EV)[:, None] * ti +
                                     (r.po[icv] - phi)[:, None] * zaf))
    s = me.fcS[fc]
    fna = r.fna[fc, 0] + r.fna[fc, 1]
    flux = np.maximum(0.0, sg[:, None] * fna) / s[:, None]
    q = r.fht[fc, 0] + r.fht[fc, 1] - r.fhj[fc, 0] - r.fhj[fc, 1]
    heat = np.maximum(0.0, sg * q) / s
    out = dict(incident_energy=ei, wall_flux=flux, wall_heatflux=heat)
    r.__dict__["_wallmodel"] = out
    return out


wword("ei")(label("Incident energy (eV)", "species",
                  lambda m: model_values(m.run)["incident_energy"]))
wword("wallflux")(label("Wall particle flux (m^{-2}.s^{-1})", "species",
                        lambda m: model_values(m.run)["wall_flux"]))
wword("wallhflx")(label("Wall total energy flux (W.m^{-2})", "blank",
                        lambda m: model_values(m.run)["wall_heatflux"]))


# -------------------------------------------------------------- materials
# the materials are those of the wall heat elements (engine.wallheat):
# the surface material of the EIRENE surface of each element, or the one
# set in the wall heat settings
def _heat(m):
    from .wallheat import elements
    return elements(m.run)


_POWER = {1: "", 2: "^{2}", 3: "^{3}", 4: "^{4}", 5: "^{5}"}
_MATERIALS = [
    ("kappa_a", "b", "Kappa_KA", "Bulk Kappa A factor (1/AT+B) (m/W)"),
    ("kappa_b", "b", "Kappa_KB", "Bulk Kappa B factor (1/AT+B) (m.K/W)"),
    ("tgdns", "b", "target_density", "Bulk mass density (kg/m^{3})"),
    ("cp_b1", "b", "Cp_B1", "Bulk heat capacity B1 factor (J/kg/K)"),
    ("cp_b2", "b", "Cp_B2", "Bulk heat capacity B2 factor (J/kg/K^{2})"),
    ("cp_b4", "b", "Cp_B4", "Bulk heat capacity B4 factor (J/kg/K^{4})"),
    ("erel", "s", "chemsput_erel", "Chemical sputtering factor erel"),
    ("bbdyemis", "s", "blackbody_emiss", "Blackbody emissivity"),
    ("vapprs_a", "s", "vapprs_A", "Vapor pressure A factor (K)"),
    ("vapprs_b", "s", "vapprs_B", "Vapor pressure B factor"),
    ("stckcoef", "s", "stick_coef", "Sticking coefficient"),
    ("sublheat", "s", "heat_sublim", "Heat of sublimation (J/kg)"),
    ("vaprtemp", "s", "vapor_temp", "Vaporisation temperature (K)")]
for _k in range(1, 6):
    _MATERIALS += [
        ("kappa_a%d" % _k, "b", "Kappa_A%d" % _k,
         "Bulk Kappa A%d polynomial factor (W/m/K%s)" % (_k, _POWER[_k])),
        ("kappapa%d" % _k, "b", "Kappa_perp_A%d" % _k,
         "Bulk Kappa_perp A%d polynomial factor (W/m/K%s)" % (_k,
                                                              _POWER[_k]))]


def _material(kind, key):
    def f(m):
        h = _heat(m)
        return h.bulk_value(key) if kind == "b" else h.surface_value(key)
    return f


for _n, _kind, _key, _d in _MATERIALS:
    wword(_n)(label(_d, "blank", _material(_kind, _key)))


@wword("cp_b3")
def _cp_b3(m):
    h = _heat(m)
    fmt = h.bulk_value("format")
    desc = "Bulk heat capacity B3 factor"
    if fmt.max() == 0:
        desc += " (J.K/kg)"
    elif fmt.min() == 1:
        desc += " (J/kg/K^{3})"
    else:
        m.console.append(" Warning: inconsistent units for cp_b3 !\n")
    push(m, h.bulk_value("Cp_B3"), m.run.texts.blank, desc)


# the coatings: none without a coating thickness, which the wall heat
# elements do not have
_COATINGS = [("ctgdns", "Coating mass density (kg/m^{3})"),
             ("ckappa_a", "Coating Kappa A factor (1/AT+B) (m/W)"),
             ("ckappa_b", "Coating Kappa B factor (1/AT+B) (m.K/W)"),
             ("c_cp_b1", "Coating heat capacity B1 factor (J/kg/K)"),
             ("c_cp_b2", "Coating heat capacity B2 factor (J/kg/K^{2})"),
             ("c_cp_b4", "Coating heat capacity B4 factor (J/kg/K^{4})")]
for _k in range(1, 6):
    _COATINGS += [
        ("ckappaa%d" % _k, "Coating Kappa A%d polynomial factor (W/m/K%s)"
         % (_k, _POWER[_k])),
        ("ckapppa%d" % _k,
         "Coating Kappa_perp A%d polynomial factor (W/m/K%s)" % (
             _k, _POWER[_k]))]
for _n, _d in _COATINGS:
    wword(_n)(label(_d, "blank", lambda m: np.zeros(_heat(m).n)))


@wword("c_cp_b3")
def _c_cp_b3(m):
    push(m, np.zeros(_heat(m).n), m.run.texts.blank,
         "Coating heat capacity B3 factor (J.K/kg)")


wword("plathick")(label("Plate thickness (m)", "blank",
                        lambda m: _heat(m).thickness))
wword("coathick")(label("Coating thickness (m)", "blank",
                        lambda m: _heat(m).coating))
wword("cooltemp")(label("Backplate temperature (K)", "blank",
                        lambda m: _heat(m).tback))


# ------------------------------------------------- estimates and layers
# the wall interaction estimated from the plasma (engine.estimates); the
# surface temperature of the layer labels is the estimated one, their
# materials those of the wall heat elements; no layer grows on the
# materials (no B2.5 wall model), so layer and material are the same
def _est(m):
    from .estimates import estimates
    est = estimates(m.run)
    if not m.run.__dict__.get("_estimates_told"):
        m.console.extend(est.console)
        m.run.__dict__["_estimates_told"] = True
    return est


wword("walltemp")(label("Wall surface temperature (K)", "blank",
                        lambda m: _est(m).temperature))


def _sputter(key, desc):
    def f(m):
        r = m.run
        dst = r.b2mn.get_int("b2stbr_sput_dst", -1)
        d = desc
        if dst < 0:
            d += " of the wall by"
        elif r.b2mn.get_int("b2stbr_sput_frac_flag", 0) == 0:
            if dst >= len(r.zn):
                _est(m)
                return
            d += " of" + r.texts.species[dst].rstrip() + " by"
        else:
            d += " of wall materials by"
        push(m, _est(m).yields[key], r.texts.species, d)
    return f


wword("sput")(_sputter("sput", "Physical sputtering yield"))
wword("sput2")(_sputter("sput2", "Physical sputtering energy yield"))
for _n, _d in (("sputchem", "Chemical sputtering yield"),
               ("sputres", "RES sputtering yield"),
               ("backscat", "Backscattering fraction"),
               ("backscae", "Backscattering energy fraction")):
    wword(_n)(label(_d, "species", lambda m, k=_n: _est(m).yields[k]))
wword("impdepth")(label("Mean implantation depth (m)", "species",
                        lambda m: _est(m).depth))
# thermal evaporation, erosion and deposition, plate time and the
# layers come from the B2.5 wall model: none here
wword("thermev")(label("Thermal evaporation fluxes (/m^{2}/s)", "species",
                       lambda m: np.zeros((wall(m.run).nbnd,
                                           len(m.run.zn)))))


def _targets(r):
    return [k for k in (r.b2mn.get_int(n, -1) for n in (
        "b2stbr_sput_dst", "b2stbr_sput_dst2", "b2stbr_sput_dst3"))
        if 0 <= k < len(r.zn)]


for _n, _d in (("erosion", "Gross erosion"),
               ("deposit", "Gross deposition"),
               ("ero_ml", "Monolayer erosion"),
               ("depo_ml", "Monolayer deposition")):
    wword(_n)(label(_d, lambda r: [" "] * len(_targets(r)),
                    lambda m: np.zeros((wall(m.run).nbnd,
                                        len(_targets(m.run))))))
for _n, _d in (("time", "Plate time (s)"),
               ("lrho", "Layer mass density (kg/m^{3})"),
               ("lthick", "Layer thickness (m)"),
               ("ldepth", "Layer depth (m)")):
    wword(_n)(label(_d, "blank", lambda m: np.zeros(wall(m.run).nbnd)))


@wword("sputfrac")
def _sputfrac(m):
    r = m.run
    n, nt = wall(r).nbnd, len(_targets(r))
    v = np.zeros((n, nt + 1))
    v[:, 0] = 1.0
    if r.b2mn.get_int("b2stbr_sput_frac_flag", 0) != 0:
        alpha = r.b2mn.get_real("b2stbr_sput_mixed_alpha", 1.0)
        beta = r.b2mn.get_real("b2stbr_sput_mixed_beta", 1.0)
        with np.errstate(all="ignore"):
            dep = np.power(np.zeros((n, nt)), beta)
            w0 = alpha + dep.sum(axis=1)
            v[:, 1:] = dep / w0[:, None]
            v[:, 0] = 1.0 - v[:, 1:].sum(axis=1)
    push(m, v, [" Bulk"] + [" Deposited"] * nt, "Layer fraction")


def _surface_temperature(m):
    return _est(m).temperature


def _bulk_at(m, f):
    """f(bulk properties, temperature in the unit of the material) at
    the surface temperature of each element, 0 without a material."""
    h = _heat(m)
    t = _surface_temperature(m)
    out = np.zeros(h.n)
    for e, p in enumerate(h.bulk_props):
        if p is None:
            continue
        x = t[e] - 273.15 if p["temp_unit"].strip() == "C" else t[e]
        out[e] = f(p, x)
    return out


def _kappa(p, x):
    a = [p["Kappa_A%d" % k] for k in range(1, 6)]
    return a[0] + (a[1] + (a[2] + (a[3] + a[4] * x) * x) * x) * x


def _cp(p, x):
    b = [p["Cp_B%d" % k] for k in range(1, 5)]
    if p["format"] == 1:
        return b[0] + (b[1] + (b[2] + b[3] * x) * x) * x
    with np.errstate(all="ignore"):
        return float(b[0] + b[1] * x - np.float64(b[2]) / np.float64(x) ** 2)


wword("lkappa")(label("Layer heat conductivity (W/m/K)", "blank",
                      lambda m: _bulk_at(m, _kappa)))
wword("lcp")(label("Layer heat capacity (J/kg/K)", "blank",
                   lambda m: _bulk_at(m, _cp)))
wword("lemis")(label("Layer blackbody emissivity", "blank",
                     lambda m: _heat(m).surface_value("blackbody_emiss")))


@wword("vapprs")
def _vapprs(m):
    h = _heat(m)
    t = _surface_temperature(m)
    with np.errstate(all="ignore"):
        v = 10.0 ** (h.surface_value("vapprs_A") / t +
                     h.surface_value("vapprs_B"))
    push(m, v, m.run.texts.blank, "Vapor pressure (Pa)")


@wword("qrad")
def _qrad(m):
    from .run import C, KBOLT, PI
    h = _heat(m)
    t = _surface_temperature(m)
    sb = PI ** 5 * (2.0 / 15.0) * (KBOLT / 6.62607015e-34) ** 3 * \
        KBOLT / C ** 2
    v = h.surface_value("blackbody_emiss") * sb * (t ** 4 - h.tback ** 4)
    push(m, v, m.run.texts.blank,
         "Energy lost by blackbody radiation (J/m^{2}/s)")


@wword("qevap")
def _qevap(m):
    from ..files.walldata import incatm
    from .run import KBOLT, MP, PI
    r = m.run
    h = _heat(m)
    t = _surface_temperature(m)
    out = np.zeros(h.n)
    evap = r.b2mn.get_real("b2stbr_therm_evap", 0.0)
    if evap != 0.0:
        atm = incatm(r.folder)
        for e, p in enumerate(h.surf_props):
            for s in range(len(r.zn)):
                if r.zamin[s] != 0.0:
                    continue
                ts, tv0 = t[e], (p["vapor_temp"] if p else 0.0)
                tv = min(tv0, ts)
                if ts > tv0:
                    m.console.append("Input error; Correct so that Ts <= "
                                     "Vapor_temp%s\n" % _e12(ts, tv0))
                if p is None or int(round(r.zn[s])) not in p["z"]:
                    continue
                z = int(round(r.zn[s]))
                with np.errstate(all="ignore"):
                    vap = 10.0 ** (p["vapprs_A"] / np.float64(tv) +
                                   p["vapprs_B"])
                    flx = p["stick_coef"] * vap / np.sqrt(
                        2.0 * PI * atm.get(z, (0.0,))[0] * MP * tv * KBOLT)
                flx = max(float(flx), 0.0)
                out[e] = out[e] + flx * r.am[s] * MP * p["heat_sublim"] * \
                    evap
    push(m, out, r.texts.blank, "Energy lost by vaporisation (J/m^{2}/s)")


def _e12(*v):
    """Numbers as the Fortran format 1p,2e12.5 writes them."""
    return "".join("%12.5E" % x for x in v)


# ------------------------------------------------------ EIRENE wall fields
_EFIELDS = {
    "wldna": "Incident atom flux (m^{-2}.s^{-1})",
    "wldnm": "Incident molecule flux (m^{-2}.s^{-1})",
    "wldra": "Backscattered atom flux (m^{-2}.s^{-1})",
    "wldrm": "Backscattered molecule flux (m^{-2}.s^{-1})",
    "ewlda": "Incident atom energy flux (W.m^{-2})",
    "ewldm": "Incident molecule energy flux (W.m^{-2})",
    "ewldea": "Energy re-emitted by backscattered atoms (W.m^{-2})",
    "ewldem": "Energy re-emitted by backscattered molecules (W.m^{-2})",
    "ewldt": "Net neutral energy load (W.m^{-2})",
    "ewldk": "Net kinetic energy load of the neutrals (W.m^{-2})",
    "ewldp": "Potential energy of molecules formed at the wall (W.m^{-2})",
    "wldpa": "Atoms released by backscattered and thermally re-emitted "
             "ions (m^{-2}.s^{-1})",
    "wldpm": "Molecules released by backscattered and thermally "
             "re-emitted ions (m^{-2}.s^{-1})",
    "ewldrp": "Energy released by backscattered and thermally re-emitted "
              "ions (W.m^{-2})",
    "wldspta": "Sputtered atoms (m^{-2}.s^{-1})",
    "wldsptm": "Sputtered molecules (m^{-2}.s^{-1})",
    "wlpump": "Pumped flux (m^{-2}.s^{-1})"}


def _ewall(m):
    from .ewall import ewall
    ew = ewall(m.run)
    if ew is None:
        m.console.append(" No EIRENE wall data (fort.44)\n")
    return ew


def _stratum(m):
    """The stratum wstrat chose for the next EIRENE wall field (read
    once, it stays set until then)."""
    return m.run.__dict__.pop("_wstrat", 0)


@wword("wstrat")
def _wstrat(m):
    m.need(ints=1)
    m.run.__dict__["_wstrat"] = int(m.ints.pop())


def _efield(key):
    def f(m):
        ew = _ewall(m)
        if ew is None:
            return
        v, console = ew.field(key, _stratum(m))
        m.console.extend(console)
        if v.shape[1] <= 0:
            m.console.append(" No EIRENE species for %s\n" % key)
            return
        from .eirene import neutrals
        from .ewall import GROUP
        g = GROUP[key]
        nt = neutrals(m.run)
        if g == 1:
            t = list(nt.names[0][:nt.n[0]])
        elif g == 2:
            t = list(nt.names[1][:nt.n[1]])
        elif g == 4:
            t = wall_texts(m.run)[len(m.run.zn):]
        else:
            t = m.run.texts.blank
        push(m, v, t, _EFIELDS[key])
    return f


for _k in _EFIELDS:
    wword(_k)(_efield(_k))


@wword("ewsurf")
def _ewsurf(m):
    ew = _ewall(m)
    if ew is None:
        return
    w = ew.wall
    push(m, w.srf[:w.n_ewall].astype(float), m.run.texts.blank,
         "Eirene surface of the element")
