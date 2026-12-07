"""The impact energy of the B2.5 neutrals of the EIRENE atoms on the
B2.5 wall elements with an EIRENE wall surface of their own: the mean
energy of the atoms EIRENE has hitting the element in each stratum
(incident atom energy flux over incident atom flux, scaled as the
EIRENE wall fields), the yields and depths the mean over the strata
weighted with the atom flux of each, the incident energy the mean
energy. A stratum with no positive atom flux and energy flux on an
element is left out there; an element without any, or without a wall
surface of its own (a face of the grid edge facing the wall, where
EIRENE tallies the net flux across), keeps the energy of the plasma
(Ti)."""

import numpy as np

from .run import EV


class Strata:
    """The atoms of each stratum on the n B2.5 wall elements of run r:
    cols, the B2.5 neutral species of the EIRENE atoms; flux (nstrat, n,
    ns) and energy (eV, same) of the strata kept (0 elsewhere); total,
    the flux of the strata kept; console, the lines telling it."""

    def __init__(self, r, n):
        from .estimates import eirene_faces
        from .ewall import ewall
        ns = len(r.zn)
        self.cols = []
        self.flux = np.zeros((0, n, ns))
        self.energy = np.zeros((0, n, ns))
        self.total = np.zeros((n, ns))
        self.console = []
        ew = ewall(r)
        if ew is None:
            self.console.append(" Impact energy of the neutrals: no "
                                "EIRENE wall data (fort.44), Ti\n")
            return
        own = eirene_faces(r).own[:n] > 0
        atoms = []
        for ia in range(1, ew.natm + 1):
            s = ew.rec.eb2atcr[ia] if ia < len(ew.rec.eb2atcr) else -1
            if 0 <= s < ns and r.zamin[s] == 0.0:
                atoms.append((ia, s))
        self.cols = [s for _, s in atoms]
        self.flux = np.zeros((ew.ns, n, ns))
        self.energy = np.zeros((ew.ns, n, ns))
        for k in range(1, ew.ns + 1):
            g = ew.field("wldna", k)[0][:n]
            q = ew.field("ewlda", k)[0][:n]
            for ia, s in atoms:
                on = own & (g[:, ia - 1] > 0.0) & (q[:, ia - 1] > 0.0)
                self.flux[k - 1, on, s] = g[on, ia - 1]
                self.energy[k - 1, on, s] = q[on, ia - 1] / g[on, ia - 1] \
                    / EV
        self.total = self.flux.sum(axis=0)
        for ia, s in atoms:
            got = int(np.count_nonzero(self.total[:, s] > 0.0))
            self.console.append(
                " Impact energy of%s: EIRENE atom %d on %d of %d B2.5 wall "
                "elements (%d with a wall surface of their own), Ti on the "
                "others\n" % (r.texts.species[s].rstrip(), ia, got, n,
                              int(np.count_nonzero(own))))

    def mean(self):
        """(n, ns) the flux-weighted mean energy, 0 without flux."""
        with np.errstate(all="ignore"):
            return np.where(self.total > 0.0, (self.flux * self.energy).sum(
                axis=0) / self.total, 0.0)

    def average(self, f, base):
        """base (n, ns) with the B2.5 neutral columns replaced by the
        flux-weighted mean over the strata of f(ei) where they have flux;
        f(ei) gives a dict of (n, ns) arrays (or one array) for incident
        energies ei, those of the stratum in the neutral columns (0, no
        value, where the stratum has no flux), 0 in the others (their
        values not used)."""
        one = not isinstance(base, dict)
        base = {None: base} if one else base
        acc = {key: np.zeros_like(v) for key, v in base.items()}
        for k in range(len(self.flux)):
            if not np.any(self.flux[k][:, self.cols] > 0.0):
                continue
            got = f(self.energy[k])
            got = {None: got} if one else got
            for key in acc:
                acc[key][:, self.cols] += self.flux[k][:, self.cols] * \
                    got[key][:, self.cols]
        on = self.total > 0.0
        out = {}
        for key, v in base.items():
            v = v.copy()
            with np.errstate(all="ignore"):
                m = np.where(on, acc[key] / np.where(on, self.total, 1.0),
                             0.0)
            for s in self.cols:
                v[on[:, s], s] = m[on[:, s], s]
            out[key] = v
        return out[None] if one else out


def strata(r, n):
    """The Strata of run r on its n B2.5 wall elements, made once."""
    if "_impact_strata" not in r.__dict__:
        r.__dict__["_impact_strata"] = Strata(r, n)
    return r.__dict__["_impact_strata"]


def atom_energies(r, ei):
    """ei (n, ns) with the B2.5 neutrals of the EIRENE atoms at their
    flux-weighted mean energy where EIRENE has them."""
    st = strata(r, len(ei))
    on = st.total > 0.0
    out = np.array(ei, float)
    out[on] = st.mean()[on]
    return out
