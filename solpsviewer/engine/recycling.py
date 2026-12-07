"""The recycling settings of b2.neutrals.parameters as B2.5 takes them
(b2mod_neutrals_namelist with its defaults): recyc of each species and
stratum, recyceir of each stratum, the species each stratum launches
(species_start), the atoms the molecules and test ions scale with
(lmolscl, lionscl), the nuclear sequence of each species (b2espcr), the
first species of each sequence (eb2atcr, eb2spcr), the sequence the
atoms scale with (latmscl), the number of sequences (nspecies) and of
the charged species of each (nfluids); arrays from 0 as B2.5 declares
them from 0, else from 1 (index 0 then unused)."""

import re

import numpy as np

from ..balances.neutrals import _namelist, _sequence


def _fill(nl, name, shape, low, out):
    """The values of namelist entries name, name(i) and name(i,j) put
    into out (Fortran order, lower bounds low) from their place on."""
    strides = [1]
    for d in shape[:-1]:
        strides.append(strides[-1] * d)
    flat = out.reshape(-1, order="F")
    pat = re.compile(re.escape(name) + r"(?:\(([-\d,]+)\))?$")
    for key in nl:
        m = pat.match(key.lower())
        if m is None:
            continue
        idx = [int(v) for v in m.group(1).split(",")] if m.group(1) \
            else list(low)
        idx += list(low[len(idx):])
        start = sum((i - lo) * s for i, lo, s in zip(idx, low, strides))
        for n, v in enumerate(_sequence(nl, key)):
            if 0 <= start + n < flat.size:
                flat[start + n] = v
    out[...] = flat.reshape(shape, order="F")


def seq_start(zn, am):
    """The first species of each nuclear sequence (runs of the same
    charge and mass)."""
    out, i0 = [], 0
    while i0 < len(zn):
        out.append(i0)
        i = i0
        while i < len(zn) and zn[i] == zn[i0] and abs(am[i] - am[i0]) < \
                1.0e-3:
            i += 1
        i0 = i
    return out


class Recycling:
    """The settings of run r for ns strata and the EIRENE species of
    fort.44 (natm, nmol, nion)."""

    def __init__(self, r, ns, natm, nmol, nion):
        nl = _namelist(r.folder)
        nsp = len(r.zn)
        zn = [int(round(z)) for z in r.zn]
        self.use_recyceir = r.b2mn.get_int("eirene_use_recyceir", 1)
        recyc = np.zeros((nsp, ns))
        for i in range(1, nsp):
            if r.zamin[i] != 0.0 and zn[i] != 6:
                recyc[i] = 1.0
        _fill(nl, "recyc", recyc.shape, (0, 1), recyc)
        self.recyc = recyc
        self.recyceir = np.ones(ns)
        _fill(nl, "recyceir", (ns,), (1,), self.recyceir)
        start = np.zeros(ns)
        _fill(nl, "species_start", (ns,), (1,), start)
        self.species_start = start.astype(int)
        starts = seq_start(zn, r.am)
        k = len(starts)
        seq = np.zeros(nsp)
        for n, i0 in enumerate(starts):
            seq[i0:] = n + 1
        eb2 = np.full(max(natm, 1), -1.0)
        eb2[:min(k, len(eb2))] = starts[:len(eb2)]
        _fill(nl, "b2espcr", (nsp,), (0,), seq)
        _fill(nl, "eb2atcr", (len(eb2),), (1,), eb2)
        self.b2espcr = seq.astype(int)
        self.eb2atcr = np.concatenate([[-1], eb2]).astype(int)   # from 1
        self.nspecies = k
        spc = np.array(starts, float)
        _fill(nl, "eb2spcr", spc.shape, (1,), spc)
        self.eb2spcr = np.concatenate([[-1], spc]).astype(int)   # from 1
        lat = np.zeros(max(natm, 1))
        lat[:min(k, len(lat))] = np.arange(1, min(k, len(lat)) + 1)
        _fill(nl, "latmscl", lat.shape, (1,), lat)
        self.latmscl = np.concatenate([[0], lat]).astype(int)    # from 1
        self.nfluids = np.zeros(k + 1, int)                      # from 1
        for i in range(nsp):
            if r.zamin[i] != 0.0 and 1 <= self.b2espcr[i] <= k:
                self.nfluids[self.b2espcr[i]] += 1
        mol, ion = np.zeros(max(nmol, 1)), np.zeros(max(nion, 1))
        _fill(nl, "lmolscl", mol.shape, (1,), mol)
        _fill(nl, "lionscl", ion.shape, (1,), ion)
        self.lmolscl = np.concatenate([[0], mol]).astype(int)    # from 1
        self.lionscl = np.concatenate([[0], ion]).astype(int)    # from 1
