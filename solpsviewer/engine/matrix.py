"""The data labels of the request language: each pushes one field (cell
values, one column per component) with its component names and the
description its graph label is written from. Most read a plasma record,
a grid array or a start-up quantity of the run (READ); the others
compute their field (formulas)."""

import collections

import numpy as np

from .run import EV

NS = -1                     # as many components as species
NS_EL = -2                  # species and electrons
PAIRS = -3                  # pairs of species and electrons
ONE_EV = 1.0 / EV
SIGNMF = "signmf"           # the sign of the poloidal field (per run)


# what a formula may return instead of the values alone: other component
# names (a list) or another description
Out = collections.namedtuple("Out", "values texts desc", defaults=(None,
                                                                    None))


class Label:
    """A data label: names (the first 8 characters of each word that
    asks for it), the number of components, a function of the run giving
    the values (None: zeros), the description, the component names (an
    attribute of engine.texts.Texts) and a scale."""

    def __init__(self, names, nz, source, desc, texts, scale=1.0,
                 needs=None, stack=False):
        self.names = names.split()
        self.stack = stack
        self.nz, self.source, self.desc = nz, source, desc
        self.texts, self.scale, self.needs = texts, scale, needs

    def available(self, r):
        """'' when the run can answer it here, else why not."""
        return self.needs(r) if self.needs else ""

    def __call__(self, r, m=None):
        """(values (nCv, nz), component names, description) of the label
        in run r for the machine m (whose integer stack a few labels
        use), or None when the label pushes nothing."""
        n = r.mesh.nCv
        nz = {NS: r.ns, NS_EL: r.ns + 1, PAIRS: (r.ns + 1) ** 2}.get(
            self.nz, self.nz)
        texts, desc = None, self.desc
        if self.source is None:
            v = np.zeros((n, nz))
        else:
            v = self.source(r, m) if self.stack else self.source(r)
            if v is None:
                return None
            if isinstance(v, Out):
                v, texts, desc = v.values, v.texts, v.desc or desc
            v = np.asarray(v, float).reshape(n, -1)
        if texts is None:
            texts = getattr(r.texts, self.texts)
        scale = r.geo.signmf if self.scale == SIGNMF else self.scale
        if scale != 1.0:
            v = v * scale
        return v[:, :nz], list(texts[:nz]), desc


def read(names, nz, source, desc, texts, scale=1.0, needs=None):
    return Label(names, nz, source, desc, texts, scale, needs)


FORMULAS = []


def formula(names, nz, texts, desc, scale=1.0, needs=None, stack=False):
    """A label computed by the decorated function of the run (and of the
    machine with stack=True)."""
    def deco(f):
        FORMULAS.append(Label(names, nz, f, desc, texts, scale, needs,
                              stack))
        return f
    return deco


READ = [
    read('bx bpol', 1, lambda r: r.mesh.cvBb[:, 0],
         'b_{x} (T) (poloidal)', 'blank', SIGNMF),
    read('by brad', 1, lambda r: r.mesh.cvBb[:, 1],
         'b_{y} (T)', 'blank'),
    read('bb', 1, lambda r: r.mesh.cvBb[:, 3],
         'bb (T)', 'blank'),
    read('b', 4, lambda r: r.mesh.cvBb,
         'B (T) (components)', 'components'),
    read('na', NS, lambda r: r.na,
         'Ion density (m^{-3})', 'species'),
    read('nh', 1, lambda r: r.nh,
         'Hydrogenic atom density (m^{-3})', 'blank', needs=lambda r:
         "EIRENE atoms" if r.b2mn.get_int("b2mndr_eirene", 0) else ""),
    read('ni', 2, lambda r: r.ni,
         'Total density (m^{-3})', 'heavies'),
    read('ua', NS, lambda r: r.ua,
         'Parallel velocity (u_{a}) (m.s^{-1})', 'species'),
    read('ue', 1, lambda r: r.ue,
         'Parallel electron velocity (u_{e}) (m.s^{-1})', 'blank'),
    read('vv', NS, lambda r: r.vv,
         'Radial velocity (vv) (m.s^{-1})', 'species'),
    read('te', 1, lambda r: r.te,
         'Electron temperature (eV)', 'blank', ONE_EV),
    read('ti', 1, lambda r: r.ti,
         'Ion temperature (eV)', 'blank', ONE_EV),
    read('tn', 1, lambda r: r.tn,
         'Fluid neutral temperature (eV)', 'blank', ONE_EV),
    read('kt', 1, lambda r: r.kt,
         'E\\mU\\dB turbulent kinetic energy (eV)', 'blank', ONE_EV),
    read('zt', 1, lambda r: r.zt,
         'E\\mU\\dB turbulent enstrophy (s^{-2}?)', 'blank'),
    read('pr', 1, lambda r: r.pr,
         'Static pressure (Pa)', 'blank'),
    read('pz', 1, lambda r: r.pz,
         'Plasma pressure (Pa)', 'blank'),
    read('ne', 1, lambda r: r.ne,
         'Electron density (m^{-3})', 'blank'),
    read('po', 1, lambda r: r.po,
         'Electric potential (V)', 'blank'),
    read('dfhe', 1, lambda r: r.div_fhe,
         '\\mtD\\dfhe (W)', 'blank'),
    read('dfhi', 1, lambda r: r.div_fhi,
         '\\mtD\\dfhi (W)', 'blank'),
    read('dfhn', 1, lambda r: r.div_fhn,
         '\\mtD\\dfhn (W)', 'blank'),
    read('dhet dfhet', 1, lambda r: r.div_fhet,
         '\\mtD\\dfhet (W)', 'blank'),
    read('dhit dfhit', 1, lambda r: r.div_fhit,
         '\\mtD\\dfhit (W)', 'blank'),
    read('dfhj', 1, lambda r: r.div_fhj,
         '\\mtD\\dfhj (W)', 'blank'),
    read('dfch', 1, lambda r: r.div_fch,
         '\\mtD\\dfch (A)', 'blank'),
    read('dfkt', 1, lambda r: r.div_fkt,
         '\\mtD\\dfkt (W)', 'blank'),
    read('dfzt', 1, lambda r: r.div_fzt,
         '\\mtD\\dfzt (?)', 'blank'),
    read('dfna', NS, lambda r: r.div_fna,
         '\\mtD\\dfna (particles/s)', 'species'),
    read('dfmo', NS, lambda r: r.div_fmo,
         '\\mtD\\dfmo (N.s)', 'species'),
    read('dfhm', NS, lambda r: r.div_fhm,
         '\\mtD\\dfhm (W)', 'species'),
    read('dfhp', NS, lambda r: r.div_fhp,
         '\\mtD\\dfhp (W)', 'species'),
    read('zeff', 1, lambda r: r.zeff,
         'Z_{eff}', 'blank'),
    read('up', NS, lambda r: r.up,
         'Poloidal velocity (up) (m.s^{-1})', 'species'),
    read('fnax', NS, lambda r: r.fnax,
         'Poloidal particle flux (s^{-1})', 'species'),
    read('fnay', NS, lambda r: r.fnay,
         'Radial particle flux (s^{-1})', 'species'),
    read('fmox', NS, lambda r: r.fmox,
         'Poloidal flux of parallel momentum (N)', 'species'),
    read('fmoy', NS, lambda r: r.fmoy,
         'Radial flux of parallel momentum (N)', 'species'),
    read('fhmx', NS, lambda r: r.fhmx,
         'Poloidal parallel kinetic energy flux (W)', 'species'),
    read('fhmy', NS, lambda r: r.fhmy,
         'Radial parallel kinetic energy flux (W)', 'species'),
    read('fhpx', NS, lambda r: r.fhpx,
         'Poloidal potential energy flux (W)', 'species'),
    read('fhpy', NS, lambda r: r.fhpy,
         'Radial potential energy flux (W)', 'species'),
    read('nflfnax', NS, lambda r: r.fllim0fna_x,
         'Poloidal neutral particle flux limit factor', 'species'),
    read('nflfnay', NS, lambda r: r.fllim0fna_y,
         'Radial neutral particle flux limit factor', 'species'),
    read('nflfhix', NS, lambda r: r.fllim0fhi_x,
         'Poloidal neutral ion energy flux limit factor', 'species'),
    read('nflfhiy', NS, lambda r: r.fllim0fhi_y,
         'Radial neutral ion energy flux limit factor', 'species'),
    read('cvsx', NS, lambda r: r.cvsa_cl_x,
         'cvsa_cl_x', 'species'),
    read('cvsy', NS, lambda r: r.cvsa_cl_y,
         'cvsa_cl_y', 'species'),
    read('ebld', 1, lambda r: r.energy_balance,
         'Energy balance (-divergence of fluxes) (W)', 'blank'),
    read('ebls', 1, lambda r: r.energy_balance2,
         'Energy balance (sources) (W)', 'blank'),
    read('ebal', 1, lambda r: r.energy_balance + r.energy_balance2,
         'Energy balance (W)', 'blank'),
    read('pbal', NS, lambda r: r.particle_balance,
         'Particle balance (particles)', 'species'),
    read('hx', 1, lambda r: r.mesh.cvHx,
         'hx (m)', 'blank'),
    read('sz', 1, lambda r: r.mesh.cvSz,
         'sz (m^{2})', 'blank'),
    read('vol', 1, lambda r: r.mesh.cvVol,
         'vol (m^{3})', 'blank'),
    read('qz0', 1, lambda r: r.mesh.cvQgam[:, 0],
         'qz0', 'blank'),
    read('qz1', 1, lambda r: r.mesh.cvQgam[:, 1],
         'qz1', 'blank'),
    read('rqae', NS, lambda r: r.rqahe,
         'Electron cooling rate (W) [rqahe]', 'species'),
    read('b2ra', NS, lambda r: r.rqrad,
         'Line radiation rate (W)', 'species'),
    read('b2br', NS, lambda r: r.rqbrm,
         'Bremsstrahlung radiation rate (W)', 'species'),
    read('rsai', NS, lambda r: r.rsahi,
         'Ionisation ion energy losses (W) [rsahi]', 'species'),
    read('rsan', NS, lambda r: r.rsana,
         'Ionisation particle losses (s^{-1}) [rsana]', 'species'),
    read('rsam', NS, lambda r: r.rsamo,
         'Ionisation parallel momentum losses (N}) [rsamo]', 'species'),
    read('rran', NS, lambda r: r.rrana,
         'Recombination particle losses (s^{-1}) [rrana]', 'species'),
    read('rrai', NS, lambda r: r.rrahi,
         'Recombination ion energy losses (W) [rrahi]', 'species'),
    read('rram', NS, lambda r: r.rramo,
         'Recombination parallel momentum losses (N) [rramo]', 'species'),
    read('rcxn', NS, lambda r: r.rcxna,
         'Particle neutral losses (s^{-1}) [rcxna]', 'species'),
    read('rcxi', NS, lambda r: r.rcxhi,
         'Ion energy neutral losses (W) [rcxhi]', 'species'),
    read('rcxm', NS, lambda r: r.rcxmo,
         'Ion parallel momentum neutral losses (N) [rcxmo]', 'species'),
    read('ro', NS, lambda r: r.ro,
         'Mass density (kg.m^{-3})', 'species'),
    read('zi za', NS, lambda r: r.rza,
         'Ion charge (e)', 'species'),
    read('za2', NS, lambda r: r.rz2,
         'Squared ion charge (e^{2})', 'species'),
    read('conn', 1, lambda r: r.geo.cvConn,
         'Connection length (m)', 'blank'),
    read('na0', NS, None,
         'na at previous time step (m^{-3})', 'species'),
    read('ne0', 1, None,
         'ne at previous time step (m^-3)', 'blank'),
    read('ni0', 2, None,
         'ni at previous time step (m^-3)', 'heavies'),
    read('te0', 1, None,
         'te at previous time step (eV)', 'blank', ONE_EV),
    read('ti0', 1, None,
         'ti at previous time step (eV)', 'blank', ONE_EV),
    read('tn0', 1, None,
         'tn at previous time step (eV)', 'blank', ONE_EV),
    read('ua0', NS, None,
         'ua at previous time step (m.s^{-1})', 'species'),
    read('po0', 1, None,
         'po at previous time step (V)', 'blank'),
    read('kt0', 1, None,
         'kt at previous time step (eV)', 'blank', ONE_EV),
    read('zt0', 1, None,
         'zt at previous time step (s^{-2}?)', 'blank'),
    read('smpr', NS, lambda r: r.smpr,
         'Thermal force (proportional to exhp) (N)', 'species'),
    read('smpt', NS, lambda r: r.smpt,
         'Thermal force (proportional to T_{i} and T_{e} gradients) (N)', 'species'),
    read('smfr', NS, lambda r: r.smfr,
         'Friction force (N)', 'species'),
    read('smcf', NS, lambda r: r.smcf,
         'Centrifugal force (N)', 'species'),
    read('snapapl', NS, lambda r: r.sna0_eir_papl,
         'Eirene particle source, atoms (s^{-1})', 'species'),
    read('snapmpl', NS, lambda r: r.sna0_eir_pmpl,
         'Eirene particle source, molecules (s^{-1})', 'species'),
    read('snapipl', NS, lambda r: r.sna0_eir_pipl,
         'Eirene particle source, test ions (s^{-1})', 'species'),
    read('snapppl', NS, lambda r: r.sna0_eir_pppl,
         'Eirene particle source, recombination (s^{-1})', 'species'),
    read('snacore', NS, lambda r: r.sna0_eir_core,
         'Eirene particle source, core (s^{-1})', 'species'),
    read('smomapl', NS, lambda r: r.smo0_eir_mapl,
         'Eirene momentum source, atoms (N)', 'species'),
    read('smommpl', NS, lambda r: r.smo0_eir_mmpl,
         'Eirene momentum source, molecules (N)', 'species'),
    read('smomipl', NS, lambda r: r.smo0_eir_mipl,
         'Eirene momentum source, test ions (N)', 'species'),
    read('smomppl', NS, lambda r: r.smo0_eir_mppl,
         'Eirene momentum source, recombination (N)', 'species'),
    read('sheeael', 1, lambda r: r.she0_eir_eael,
         'Eirene electron energy source, atoms (W)', 'blank'),
    read('sheemel', 1, lambda r: r.she0_eir_emel,
         'Eirene electron energy source, molecules (W)', 'blank'),
    read('sheeiel', 1, lambda r: r.she0_eir_eiel,
         'Eirene electron energy source, test ions (W)', 'blank'),
    read('sheepel', 1, lambda r: r.she0_eir_epel,
         'Eirene electron energy source, recomb. (W)', 'blank'),
    read('shieapl', 1, lambda r: r.shi0_eir_eapl,
         'Eirene ion energy source, atoms (W)', 'blank'),
    read('shiempl', 1, lambda r: r.shi0_eir_empl,
         'Eirene ion energy source, molecules (W)', 'blank'),
    read('shieipl', 1, lambda r: r.shi0_eir_eipl,
         'Eirene ion energy source, test ions (W)', 'blank'),
    read('shieppl', 1, lambda r: r.shi0_eir_eppl,
         'Eirene ion energy source, recombination (W)', 'blank'),
    read('shei', 1, lambda r: r.b2npht_shei,
         'Electron-ion equipartition power (W)', 'blank'),
    read('pot', NS, lambda r: r.rpt,
         'Potential energy (eV) (cum. ionisation energy)', 'species'),
    read('poti', NS, lambda r: r.rpi,
         'Ionisation energy (eV)', 'species'),
    read('rco', NS, lambda r: r.resco,
         'RESCO', 'species'),
    read('rmo', NS, lambda r: r.resmo,
         'RESMO', 'species'),
    read('rmt', 1, lambda r: r.resmt,
         'RESMT', 'blank'),
    read('ree', 1, lambda r: r.reshe,
         'RESEE', 'blank'),
    read('rei', 1, lambda r: r.reshi,
         'RESEI', 'blank'),
    read('ren', 1, lambda r: r.reshn,
         'RESEN', 'blank'),
    read('rpo', 1, lambda r: r.respo,
         'RESPO', 'blank'),
    read('rkt', 1, lambda r: r.reskt,
         'RESKT', 'blank'),
    read('rzt', 1, lambda r: r.reszt,
         'RESZT', 'blank'),
    read('cpa', NS, lambda r: r.corpa,
         'CORPA', 'species'),
    read('cua', NS, lambda r: r.corua,
         'CORUA', 'species'),
    read('cut', 1, lambda r: r.corut,
         'CORUT', 'blank'),
    read('cte', 1, lambda r: r.corte,
         'CORTE', 'blank', ONE_EV),
    read('cti', 1, lambda r: r.corti,
         'CORTI', 'blank', ONE_EV),
    read('ctn', 1, lambda r: r.cortn,
         'CORTN', 'blank', ONE_EV),
    read('cpo', 1, lambda r: r.corpo,
         'CORPO', 'blank'),
    read('ckt', 1, lambda r: r.corkt,
         'CORKT', 'blank', ONE_EV),
    read('czt', 1, lambda r: r.corzt,
         'CORZT', 'blank'),
    read('d', NS, lambda r: r.dna0,
         'D (m^{2}.s^{-1})', 'species'),
    read('bvis', NS, lambda r: r.bas_vis_piece,
         'Braams viscosity piece (m.kg^{-1}.s^{-1})', 'species'),
    read('brna', NS, lambda r: r.b2stbr_sna,
         'Recycling particle source (#.s^{-1})', 'species'),
    read('brne', 1, lambda r: r.b2stbr_sne,
         'Recycling electron source (e.s^{-1})', 'blank'),
    read('brmo', NS, lambda r: r.b2stbr_smo,
         'Recycling parallel momentum source (N)', 'species'),
    read('brhe', 1, lambda r: r.b2stbr_she,
         'Recycling electron heat source (W)', 'blank'),
    read('brhi', 1, lambda r: r.b2stbr_shi,
         'Recycling ion heat source (W)', 'blank'),
    read('brhn', 1, lambda r: r.b2stbr_shn,
         'Recycling fluid neutral heat source (W)', 'blank'),
    read('brch', 1, lambda r: r.b2stbr_sch,
         'Recycling charge source (A)', 'blank'),
    read('brkt', 1, lambda r: r.b2stbr_skt,
         'Recycling E\\mU\\dB turbulent energy source (W)', 'blank'),
    read('brzt', 1, lambda r: r.b2stbr_szt,
         'Recycling E\\mU\\dB turbulent enstrophy source (s^{-3}?)', 'blank'),
    read('bcna', NS, lambda r: r.b2stbc_sna,
         'Boundary particle source (#.s^{-1})', 'species'),
    read('bcne', 1, lambda r: r.b2stbc_sne,
         'Boundary electron source (e.s^{-1})', 'blank'),
    read('bcmo', NS, lambda r: r.b2stbc_smo,
         'Boundary parallel momentum source (N)', 'species'),
    read('bche', 1, lambda r: r.b2stbc_she,
         'Boundary electron heat source (W)', 'blank'),
    read('bchi', 1, lambda r: r.b2stbc_shi,
         'Boundary ion heat source (W)', 'blank'),
    read('bchn', 1, lambda r: r.b2stbc_shn,
         'Boundary fluid neutral heat source (W)', 'blank'),
    read('bcch', 1, lambda r: r.b2stbc_sch,
         'Boundary charge source (A)', 'blank'),
    read('bckt', 1, lambda r: r.b2stbc_skt,
         'Boundary E\\mU\\dB turbulent energy source (W)', 'blank'),
    read('bczt', 1, lambda r: r.b2stbc_szt,
         'Boundary E\\mU\\dB turbulent enstrophy source (s^{-3}?)', 'blank'),
    read('bmna', NS, lambda r: r.b2stbm_sna,
         'Additional particle source (#.s^{-1})', 'species'),
    read('bmne', 1, lambda r: r.b2stbm_sne,
         'Additional electron source (e.s^{-1})', 'blank'),
    read('bmmo', NS, lambda r: r.b2stbm_smo,
         'Additional parallel momentum source (N)', 'species'),
    read('bmhe', 1, lambda r: r.b2stbm_she,
         'Additional electron heat source (W)', 'blank'),
    read('bmhi', 1, lambda r: r.b2stbm_shi,
         'Additional ion heat source (W)', 'blank'),
    read('bmch', 1, lambda r: r.b2stbm_sch,
         'Additional charge source (A)', 'blank'),
    read('exna', NS, None,
         'External particle source (#.s^{-1})', 'species'),
    read('exne', 1, None,
         'External electron source (e.s^{-1})', 'blank'),
    read('exmo', NS, None,
         'External parallel momentum source (N)', 'species'),
    read('exhe', 1, None,
         'External electron heat source (W)', 'blank'),
    read('exhi', 1, None,
         'External ion heat source (W)', 'blank'),
    read('exch', 1, None,
         'External charge source (A)', 'blank'),
    read('dvue', 1, lambda r: r.b2sihs_divue,
         'b2sihs_divue (phm0)', 'blank'),
    read('dvua', 1, lambda r: r.b2sihs_divua,
         'b2sihs_divua (phm1)', 'blank'),
    read('exbe', 1, lambda r: r.b2sihs_exbe,
         'b2sihs_exbe (phm5)', 'blank'),
    read('exba', 1, lambda r: r.b2sihs_exba,
         'b2sihs_exba (phm6)', 'blank'),
    read('visa', 1, lambda r: r.b2sihs_visa,
         'b2sihs_visa (phm2)', 'blank'),
    read('joul', 1, lambda r: r.b2sihs_joule,
         'b2sihs_joule (phm3)', 'blank'),
    read('fraa', 1, lambda r: r.b2sihs_fraa,
         'b2sihs_fraa (phm4)', 'blank'),
    read('str', 1, lambda r: r.b2sihs_str,
         'b2sihs_str (style)', 'blank'),
    read('ke', NS, lambda r: r.kinrgy,
         'Parallel kinetic energy (J)', 'species'),
    read('facdrift', 1, lambda r: r.facdrift,
         'facdrift', 'blank'),
    read('fac_exb', 1, lambda r: r.fac_ExB,
         'fac_ExB', 'blank'),
    read('fac_vis', 1, lambda r: r.fac_vis,
         'fac_vis', 'blank'),
    read('ne_ext', 1, None,
         'External species associated electron density (m^{-3})', 'blank'),
]

from . import cellsets, collisions, formulas  # noqa: E402,F401
from . import neoclassical, neutralcells  # noqa: E402,F401

LABELS = {}
for _lab in READ + FORMULAS:
    for _n in _lab.names:
        LABELS[_n[:8]] = _lab
