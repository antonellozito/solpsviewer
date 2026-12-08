"""Spectra with the shapes of the lines and the continua along a line of
sight (a chord, the central ray of a camera pixel), from the plasma at
points along it.

Each line of the quantity shown (an npec window, a hydrogen line of
Eirene's model) is split by its emitters (emission.RunEmission: zparts,
hparts), each with a profile at every point:
- Doppler: a Gaussian of the emitter temperature and mass: the excitation
  of the atoms at the Eirene atom temperature of the element, the
  excitation of the ions and every recombination and charge exchange (the
  emitter born from the ion above) at the ion temperature; the hydrogen
  atoms made by the molecules at assumed fragment energies (FRAGMENT);
  for the hydrogen Balmer alpha and beta lines widened by their fine
  structure (Blom and Jupen 2002: FINE_STRUCTURE);
- shift by the flow along the sight: the parallel velocity of the ion
  (none for the atoms and fragments);
- Zeeman: the normal triplet (pi unshifted, sigma at +- e B lambda^2 / (4
  pi m_e c), for the hydrogen Balmer alpha and beta lines at the
  separation of FINE_STRUCTURE), its weights by the angle between the
  sight and B;
- Stark: for the hydrogen Balmer and Paschen lines from n = 9 down, a
  modified Lorentzian (wings falling as the power 5/2) of the electron
  density and temperature (Lomanowski et al. 2015: STARK);
- the instrument: a Gaussian of the full width given;
the Gaussians combined, the Lorentzian with them as the pseudo-Voigt
profile of the same work (its width and weight fits). Each line keeps its
integral (the stick of the spectrum without shapes). The hydrogen lines
are centred at their measured wavelengths (NIST: air from 2000 to 20000
A, vacuum outside), shifted to the isotope.

The continua: bremsstrahlung (free-free, all ions, the Maxwellian-averaged
Gaunt factor of de Avillez and Breitschwerdt 2015, the Born approximation
below its range) and recombination (free-bound onto each level of the
hydrogenic ion of the charge of the recombining ion: its edges, the Balmer
edge at 364.6 nm), from the electron density and temperature and the ion
densities."""

import json
import os

import numpy as np

C = 299792458.0
QE = 1.602176634e-19
AMU = 1.66053906660e-27
HC_EVA = 12398.41984            # h c (eV A)
HC = 6.62607015e-34 * C         # J m
RY = 13.605693                  # eV
ZEEMAN = 4.6686e-9              # A per T and A^2: e / (4 pi m_e c)
# bremsstrahlung per unit frequency over 4 pi: 6.8e-51 W m^3 Hz^-1 K^0.5
# Z^2 ne ni Te^-1/2 g exp(-h nu / kTe), Te in eV here
FF = 6.8e-51 / np.sqrt(QE / 1.380649e-23)
# Stark full widths (nm) of the hydrogen lines, c ne^a / Te^b (ne m^-3, Te
# eV), by (upper, lower) level (Lomanowski et al. 2015, Nucl. Fusion 55
# 123028, table 1; the same for every isotope)
STARK = {(3, 2): (3.71e-18, 0.7665, 0.064), (4, 2): (8.425e-18, 0.7803, 0.050),
         (5, 2): (1.31e-15, 0.6796, 0.030), (6, 2): (3.954e-16, 0.7149, 0.028),
         (7, 2): (6.258e-16, 0.712, 0.029), (8, 2): (7.378e-16, 0.7159, 0.032),
         (9, 2): (8.947e-16, 0.7177, 0.033), (4, 3): (1.33e-16, 0.7449, 0.045),
         (5, 3): (6.64e-16, 0.7356, 0.044), (6, 3): (2.481e-15, 0.7118, 0.016),
         (7, 3): (3.27e-15, 0.7137, 0.029), (8, 3): (4.343e-15, 0.7133, 0.032),
         (9, 3): (5.588e-15, 0.7165, 0.033)}
# pseudo-Voigt of a Gaussian and the Stark profile (the same work): the
# full width over the larger width as a polynomial of the ratio of the
# smaller to the larger (Lorentzian larger: VOIGT_L, Gaussian larger:
# VOIGT_G), the Lorentzian weight exp(sum c_n ln(fl / fv)^n)
VOIGT_L = (1.0, 0.0, 0.57575, 0.37902, -0.42519, -0.31525, 0.31718)
VOIGT_G = (1.0, 0.15882, 1.04388, -1.38281, 0.46251, 0.82325, -0.58026)
WEIGHT = (5.14820e-04, 1.38821e+00, -9.60424e-02, -3.83995e-02,
          -7.40042e-03, -5.47626e-04)
# Zeeman effect of the hydrogen Balmer alpha and beta lines with their fine
# structure (Blom and Jupen 2002, Plasma Phys. Control. Fusion 44 1229):
# separation of the sigma components (nm per T) and the Doppler width
# times sqrt(1 + beta^2 T^(2 gamma)) (T eV)
FINE_STRUCTURE = {("H", 3, 2): (0.0402267, 0.3415, -0.5247),
                  ("H", 4, 2): (0.0220724, 0.2837, -0.5346),
                  ("D", 3, 2): (0.0402068, 0.4384, -0.5015),
                  ("D", 4, 2): (0.022061, 0.3702, -0.5132)}
# measured wavelengths (A) of the lines of the H atom by (upper, lower)
# level (NIST Atomic Spectra Database: vacuum below 2000 A and above 20000
# A, air between); D where measured (NIST_D), else shifted from H by the
# reduced mass, dlambda / lambda = -(m_e / m_H) (1 - m_H / m)
NIST_H = {(2, 1): 1215.67, (3, 1): 1025.73, (3, 2): 6562.79, (4, 1): 972.52,
          (4, 2): 4861.35, (4, 3): 18751.3, (5, 1): 949.74, (5, 2): 4340.47,
          (5, 3): 12818.07, (5, 4): 40522.79, (6, 1): 937.81,
          (6, 2): 4101.73, (6, 3): 10938.17, (6, 4): 26258.71,
          (6, 5): 74599.0, (7, 1): 930.75, (7, 2): 3970.08, (7, 3): 10049.8,
          (7, 4): 21661.18, (7, 5): 46537.8, (7, 6): 123719.12,
          (8, 1): 926.25, (8, 2): 3889.06, (8, 3): 9546.2, (8, 4): 19445.58,
          (8, 5): 37405.76, (8, 6): 75024.4, (8, 7): 190619.6,
          (9, 1): 923.15, (9, 2): 3835.4, (9, 3): 9229.7, (9, 4): 18174.24,
          (9, 5): 32969.8, (9, 6): 59082.2, (9, 7): 113086.81,
          (9, 8): 278035.0, (10, 1): 920.95, (10, 2): 3797.91,
          (10, 3): 9015.3, (10, 4): 17362.14, (10, 5): 30392.02,
          (10, 6): 51286.5, (10, 7): 87600.64, (10, 8): 162090.9,
          (10, 9): 388697.9, (11, 1): 919.34, (11, 2): 3770.63,
          (11, 3): 8862.89, (11, 4): 16806.51, (11, 5): 28729.96,
          (11, 6): 46725.12, (11, 7): 75081.07, (11, 8): 123871.53,
          (11, 9): 223404.2, (11, 10): 525348.0, (12, 1): 918.13,
          (12, 2): 3750.15, (12, 3): 8750.46, (12, 4): 16406.88,
          (12, 5): 27582.68, (12, 6): 43764.58, (12, 7): 67719.92,
          (12, 8): 105035.07, (12, 9): 168806.1, (12, 10): 298394.9,
          (12, 11): 690717.0}
NIST_D = {(2, 1): 1215.34, (4, 2): 4860.0, (5, 2): 4339.28, (6, 2): 4100.62,
          (7, 2): 3968.99, (8, 2): 3887.99, (9, 2): 3834.34}
ME = 5.48579909e-4              # electron mass (u)
ISOTOPE = {"H": 1.00782503, "D": 2.01410178, "T": 3.01604928}   # u
AIR = 1.000277                  # refractive index of air (to match lines)
MATCH = 5e-4                    # a line within this of a hydrogen line
GAUNT = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                     "resources", "gaunt_ff.json")
EULER = 0.5772156649015329
FRAGMENT = {"molecule": 0.3, "molecular ion": 2.0}  # eV per atom
MASSES = {"H": 1.008, "D": 2.014, "T": 3.016, "He": 4.003, "Li": 6.94,
          "Be": 9.012, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999,
          "F": 18.998, "Ne": 20.18, "Ar": 39.95, "Fe": 55.85, "Kr": 83.8,
          "Mo": 95.95, "Xe": 131.29, "W": 183.84}
HYDROGEN = ("H", "D", "T")
COARSE = 2000                   # points of the continua over the range
FINE = 8                        # points per full width of a line at least
WIDE = 10.0                     # a line drawn over +- WIDE full widths
LORENTZ = 40.0                  # +- this many Lorentzian widths


def mass(element, neutrals=()):
    """Atomic mass (amu) of an element: that of the Eirene atom of the
    run, else of the table."""
    for n in neutrals:
        if n.stack == "a" and n.name == element and n.mass > 0:
            return float(n.mass)
    return MASSES.get(element, 2.0 * max(1, len(element)))


def segment(q0, q1, n=401):
    """Points (n, 3) from q0 to q1 (x, y, z) and the unit sight from q0."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    t = np.linspace(0.0, 1.0, n)
    d = q1 - q0
    length = float(np.linalg.norm(d))
    return q0 + t[:, None] * d, d / max(length, 1e-300), t * length


def weights(s, inside):
    """Trapezoid weights along s, only over the steps with both ends
    inside (as measure.chord_weights)."""
    ds = np.diff(s) * (inside[1:] & inside[:-1])
    w = np.zeros(len(s))
    w[1:] += 0.5 * ds
    w[:-1] += 0.5 * ds
    return w


def sight_parts(points, d):
    """The sight d in the local R, Z, toroidal unit vectors at points."""
    phi = np.arctan2(points[:, 1], points[:, 0])
    c, s = np.cos(phi), np.sin(phi)
    return d[0] * c + d[1] * s, np.full(len(points), d[2]), \
        -d[0] * s + d[1] * c


def transition(element, wl):
    """(upper, lower) level of the hydrogen line of an isotope at
    wavelength wl (A: air or vacuum, of any isotope, within MATCH, the
    next line at least twice as far), else None."""
    if element not in HYDROGEN:
        return None
    best = []
    for key, lam in NIST_H.items():
        air = 2000.0 < lam < 20000.0
        for m in ISOTOPE.values():
            x = lam * (1.0 - ME / ISOTOPE["H"] * (1.0 - ISOTOPE["H"] / m))
            for y in (x, x * AIR if air else x / AIR):
                best.append((abs(wl - y) / wl, key))
    best.sort()
    d, key = best[0]
    other = next((e for e, k in best if k != key), np.inf)
    return key if d < MATCH and other > 2.0 * d else None


def centre(element, wl):
    """Wavelength (A) the line at wl is drawn at: a hydrogen line at its
    measured wavelength for the isotope, any other line at wl."""
    key = transition(element, wl)
    if key is None:
        return wl
    if element == "D" and key in NIST_D:
        return NIST_D[key]
    return NIST_H[key] * (1.0 - ME / ISOTOPE["H"] * (
        1.0 - ISOTOPE["H"] / ISOTOPE[element]))


def stark_fwhm(element, wl, ne, te):
    """Stark full width (A) of a hydrogen Balmer or Paschen line at the
    electron densities ne (m^-3) and temperatures te (eV), else 0."""
    c = STARK.get(transition(element, wl))
    if c is None:
        return np.zeros_like(ne)
    ne, te = np.nan_to_num(ne), np.nan_to_num(te)
    ok = (ne > 0) & (te > 0)
    return np.where(ok, 10.0 * c[0] * np.where(ok, ne, 1.0) ** c[1] /
                    np.where(ok, te, 1.0) ** c[2], 0.0)


def _poly(c, x):
    return sum(a * x ** k for k, a in enumerate(c))


def stark_voigt(x, fg, fl):
    """Normalised profile at offsets x of a Gaussian of full width fg and
    a Stark profile of full width fl (same units): the pseudo-Voigt of
    Lomanowski et al. 2015, its Lorentzian part the modified one,
    1 / (|x|^5/2 + (w/2)^5/2)."""
    fg, fl = np.broadcast_arrays(np.asarray(fg, float), np.asarray(fl, float))
    big = np.maximum(fg, fl)
    small = np.minimum(fg, fl) / np.maximum(big, 1e-300)
    fv = big * np.where(fg <= fl, _poly(VOIGT_L, small), _poly(VOIGT_G, small))
    q = fl / np.maximum(fv, 1e-300)
    eta = np.where(q < 0.01, 0.0, np.where(q > 0.999, 1.0, np.exp(_poly(
        WEIGHT, np.log(np.clip(q, 0.01, 0.999))))))
    h = 0.5 * fv
    # 1 / (|x|^2.5 + h^2.5) integrates to 2 h^-1.5 pi / (2.5 sin(pi / 2.5))
    lor = 2.5 * np.sin(0.4 * np.pi) / (2.0 * np.pi) * h ** 1.5 / (
        np.abs(x) ** 2.5 + h ** 2.5)
    gau = np.sqrt(np.log(2.0) / np.pi) / h * np.exp(-np.log(2.0) *
                                                     (x / h) ** 2)
    return eta * lor + (1.0 - eta) * gau


def _spline(x, y):
    """Second derivatives of the natural cubic spline through (x, y) along
    the first axis of y."""
    n = len(x)
    h = np.diff(x)
    a = np.zeros((n, n))
    b = np.zeros((n,) + y.shape[1:])
    a[0, 0] = a[-1, -1] = 1.0
    for i in range(1, n - 1):
        a[i, i - 1:i + 2] = h[i - 1], 2.0 * (h[i - 1] + h[i]), h[i]
        b[i] = 6.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    return np.linalg.solve(a, b)


def _gaunt_table():
    """The Gaunt table on a fine grid of log10 u (cubic splines along u,
    9 points a decade apart), its log10 gamma2 axis as given."""
    with open(GAUNT) as fh:
        d = json.load(fh)
    lu, lg = np.log10(d["u"]), np.log10(d["gamma2"])
    g = np.asarray(d["g"], float)                   # (u, gamma2)
    m = _spline(lu, g)
    fine = np.linspace(lu[0], lu[-1], 801)
    k = np.clip(np.searchsorted(lu, fine) - 1, 0, len(lu) - 2)
    h = lu[k + 1] - lu[k]
    a, b = (lu[k + 1] - fine) / h, (fine - lu[k]) / h
    tab = (a[:, None] * g[k] + b[:, None] * g[k + 1] + ((a ** 3 - a)[:, None]
           * m[k] + (b ** 3 - b)[:, None] * m[k + 1]) * (h ** 2)[:, None] /
           6.0)
    return fine, lg, tab


_TABLE = []


def gaunt_ff(z, hnu, te):
    """Maxwellian-averaged free-free Gaunt factor of charge z at photon
    energies hnu and electron temperatures te (eV; broadcast): the table
    of de Avillez and Breitschwerdt 2015 (u = hnu / te, gamma2 = z^2 Ry /
    te), the Born approximation sqrt3/pi (ln(4/u) - gamma_E) below it, 1
    above it."""
    if not _TABLE:
        _TABLE.append(_gaunt_table())
    lu0, lg0, tab = _TABLE[0]
    te = np.maximum(te, 1e-3)
    u = np.maximum(hnu / te, 1e-30)
    g2 = z * z * RY / te
    lu, lg = np.broadcast_arrays(np.log10(u), np.log10(g2))
    fu = (lu - lu0[0]) / (lu0[1] - lu0[0])
    i = np.clip(fu.astype(int), 0, len(lu0) - 2)
    j = np.clip(np.searchsorted(lg0, lg) - 1, 0, len(lg0) - 2)
    tu = np.clip(fu - i, 0.0, 1.0)
    tg = np.clip((lg - lg0[j]) / (lg0[j + 1] - lg0[j]), 0.0, 1.0)
    val = ((1 - tu) * (1 - tg) * tab[i, j] + tu * (1 - tg) * tab[i + 1, j] +
           (1 - tu) * tg * tab[i, j + 1] + tu * tg * tab[i + 1, j + 1])
    born = np.sqrt(3.0) / np.pi * (np.log(4.0 / u) - EULER)
    below = (lu < lu0[0]) | (lg < lg0[0])
    above = (lu >= lu0[-1]) | (lg >= lg0[-1])
    return np.where(above, 1.0, np.where(below, born, val))


def continua(lam, ne, te, ions, w, each=False):
    """Bremsstrahlung and recombination (W m^-2 A^-1 over 4 pi: the
    emissivity integrated with the weights w along the sight) at the
    wavelengths lam (A); ions: {charge: densities (m^-3)} at the points
    (ne, te in m^-3, eV). each: those of every point (n, len(lam)) in
    place of their sum, zero where w, ne or te give none."""
    keep = (w > 0) & np.isfinite(ne) & np.isfinite(te) & (te > 0)
    ne, te, w = ne[keep], te[keep], w[keep]
    ions = {z: np.nan_to_num(n[keep]) for z, n in ions.items() if z > 0}
    hnu = HC_EVA / lam                                  # (G,)
    per_a = C / (lam * 1e-10) ** 2 * 1e-10              # per Hz -> per A
    base = FF * ne / np.sqrt(te)                        # (S,)
    boltz = np.exp(-hnu[None, :] / te[:, None])         # (S, G)

    def add(total, amp, kernel):        # amp (S,), kernel (S, G)
        if each:
            total += amp[:, None] * kernel
        else:
            total += amp @ kernel
    shape = (len(ne), len(lam)) if each else len(lam)
    ff = np.zeros(shape)
    for z, n in ions.items():
        if np.any(n > 0):
            add(ff, w * base * z * z * n, gaunt_ff(
                z, hnu[None, :], te[:, None]) * boltz)
    fb = np.zeros(shape)
    for z, n in ions.items():
        if not np.any(n > 0):
            continue
        amp = w * base * n * z * z                      # (S,)
        nmin = np.maximum(np.ceil(z * np.sqrt(RY / hnu)), 1.0)  # (G,)
        top = int(min(nmin.max(), 400)) + 30
        tot = np.zeros((len(ne), len(lam)))
        for k in range(1, top + 1):
            chi = z * z * RY / k ** 2
            ok = hnu >= chi
            if not ok.any():
                continue
            tot[:, ok] += 2.0 * chi / (k * te[:, None]) * np.exp(
                (chi - hnu[None, ok]) / te[:, None])
        tail = top + 0.5                                # the levels above
        tot += z * z * RY / (te[:, None] * tail ** 2) * boltz
        add(fb, amp, tot)
    if not each:
        return ff * per_a, fb * per_a
    out = np.zeros((2, keep.size, len(lam)))
    out[0, keep], out[1, keep] = ff * per_a, fb * per_a
    return out[0], out[1]


def edges(charges, lo, hi):
    """Wavelengths (A) of the recombination edges within lo to hi."""
    out = []
    for z in charges:
        for k in range(1, 60):
            lam = HC_EVA / (z * z * RY / k ** 2)
            if lam > hi:
                break
            if lam >= lo:
                out.append(lam)
    return np.array(out)


def profiles(rows, b, cos, instrument):
    """Per line: (centre, Gaussian full widths, Stark full widths, shifts
    and the weights at the points of each emitter); rows: (lambda A,
    element, [(emission x weight at the points, T eV, mass amu, line of
    sight velocity m/s, ne, te)]); a hydrogen line centred at its measured
    wavelength (centre)."""
    sig_i = instrument / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    zw = np.stack(((1.0 + cos ** 2) / 4.0, (1.0 - cos ** 2) / 2.0,
                   (1.0 + cos ** 2) / 4.0), axis=1)           # (S, 3)
    out = []
    for wl, element, parts in rows:
        comps = []
        lam = centre(element, wl)
        key = transition(element, wl)
        fine = FINE_STRUCTURE.get((element,) + key) if key else None
        for e, t, m, v, ne, te in parts:
            keep = np.flatnonzero(np.nan_to_num(e) != 0.0)
            if not len(keep):
                continue
            tk = np.maximum(np.nan_to_num(t[keep]), 0.0)
            sig = lam * np.sqrt(tk * QE / (m * AMU * C * C))
            if fine is not None:        # fine structure
                sig = sig * np.sqrt(1.0 + fine[1] ** 2 * np.where(
                    tk > 0, tk, 1.0) ** (2.0 * fine[2]) * (tk > 0))
            fg = 2.0 * np.sqrt(2.0 * np.log(2.0)) * np.sqrt(
                sig ** 2 + sig_i ** 2)
            fl = stark_fwhm(element, wl, ne[keep], te[keep])
            dz = np.nan_to_num(b[keep]) * (5.0 * fine[0] if fine is not
                                           None else ZEEMAN * lam ** 2)
            moved = lam * (1.0 + np.nan_to_num(v[keep]) / C)
            cen = moved[:, None] + dz[:, None] * np.array([-1.0, 0.0, 1.0])
            comps.append((e[keep], zw[keep], cen, np.maximum(fg, 1e-6),
                          fl))
        out.append(comps)
    return out


def grid(lines, lo, hi, extra=()):
    """Wavelengths: COARSE over lo to hi, FINE per width near each line
    (lines: profiles()), and both sides of the edges extra."""
    pts = [np.geomspace(lo, hi, COARSE)]
    for comps in lines:
        for e, zw, cen, fg, fl in comps:
            f = np.maximum(fg, fl)
            a = cen.min() - WIDE * f.max() - LORENTZ * fl.max()
            b = cen.max() + WIDE * f.max() + LORENTZ * fl.max()
            step = max(min(f.min() / FINE, (b - a) / 40.0), (b - a) / 1500.0)
            pts.append(np.arange(a, b + step, step))
    for x in extra:
        pts.append(x * np.array([1.0 - 1e-6, 1.0 + 1e-6]))
    g = np.unique(np.concatenate(pts))
    return g[(g > 0)]


def line_curves(lines, lam):
    """The profiles of the lines summed on lam, and the integral of each
    line (trapezoid on lam: each profile normalised there, so that a line
    keeps its integral)."""
    tw = np.zeros(len(lam))
    dl = np.diff(lam)
    tw[1:] += 0.5 * dl
    tw[:-1] += 0.5 * dl
    curve = np.zeros(len(lam))
    for comps in lines:
        for e, zw, cen, fg, fl in comps:
            f = np.maximum(fg, fl)
            a = np.searchsorted(lam, cen.min() - WIDE * f.max() -
                                LORENTZ * fl.max())
            b = np.searchsorted(lam, cen.max() + WIDE * f.max() +
                                LORENTZ * fl.max(), "right")
            x = lam[None, None, a:b] - cen[:, :, None]          # (S, 3, G)
            p = stark_voigt(x, fg[:, None, None], fl[:, None, None])
            norm = p @ tw[a:b]
            p = p / np.where(norm > 0, norm, 1.0)[:, :, None]
            curve[a:b] += np.einsum("s,sk,skg->g", e, zw, p)
    return curve
