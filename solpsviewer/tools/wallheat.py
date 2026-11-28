"""Wall heat of the run: the plate temperatures of the B2.5 wall elements
(the contour of the grid, all its faces, is the wall) under the loads of
the final state, computed by b2plot with the plate model of B2.5 (wall
labels wth*): steady, or the load held for a time from a start
temperature, then a cool-down without load; the toroidal tiles of the
elements (TILE_SECTORS, TILE_TILT, TILE_GAP of the wall model) in two
dimensions; the IR radiance of a grey body in a band from the surface
temperatures and emissivities. The options and the element data go to
b2plot and back in a text file (b2plot wthget writes it, wthset reads
it); after a computation it also holds the summary of the powers.
Elements with a material are computed, the others not. Two quantities
are shown, from the Wall heat section only: the surface temperature and
the IR radiance, their mean over the tile tops in 2D (wthmean, wthirmn),
resolved along the tiles in the 3D view (wthtor, wthirtor)."""

from dataclasses import dataclass, field
import os
import tempfile

import numpy as np

from .. import catalog

# IR bands (micrometres): name, lambda1, lambda2
PRESETS = (("MWIR 3-5 µm", 3.0, 5.0), ("LWIR 8-12 µm", 8.0, 12.0),
           ("SWIR 0.9-1.7 µm", 0.9, 1.7),
           ("Broadband 1-14 µm", 1.0, 14.0))
CLASSES = {1: "wall", 0: "no material"}
# the material files of the B2.5 database (Bulk_properties and
# Surface_properties both)
MATERIALS = ("W", "C", "CFC", "Be", "Be2C", "Mo", "Cu", "SS", "Ti", "TiC",
             "Al", "WC")
# cooling of the back: inertial (cond_coef: 100 W m^-2 K^-1), insulated
# (conductance 0), active (the conductance given, 80000 by default)
COOLING = ("inertial", "insulated", "active")
INERTIAL, ACTIVE = 100.0, 8.0e4         # W m^-2 K^-1
# the gap between toroidal tiles (m): at least GAP_MIN, GAP_DEFAULT when
# tiles are set on elements without a gap
GAP_MIN, GAP_DEFAULT = 1.0e-4, 1.0e-3
# the summary powers of wall_heat_write, in this order
SUMMARY = ("radiation emitted", "radiation on the wall", "plasma on the "
           "wall", "neutrals on the wall (net)", "plasma into the grid "
           "through the core boundary", "additional core radiation "
           "(param.dg)", "total on the computed elements")
# the labels asked for after a computation (the 3D view)
RESULTS = ("wthtor", "wthirtor", "wthdir", "wthsect")
# the two quantities shown (2D: the mean over the tile tops), their
# labels along the tile period (the 3D view) and their texts there
GROUP = "Wall heat"
TEMPERATURE = catalog.Quantity(
    "wthmean", "Surface temperature, toroidal mean (K)", GROUP, "wall")
RADIANCE = catalog.Quantity(
    "wthirmn", "IR radiance, toroidal mean (W.m^{-2}.sr^{-1})", GROUP,
    "wall")
RESOLVED = {"wthmean": ("wthtor", "Surface temperature (K)"),
            "wthirmn": ("wthirtor", "IR radiance (W.m^{-2}.sr^{-1})")}


@dataclass
class Options:
    mode: int = 0               # 0 steady, 1 held
    show: int = 0               # 0 at the end of the load, 1 of the cool-down
    hold: float = 5.0           # s
    tstart: float = 300.0       # K (0: the backplate temperature)
    cool: float = 0.0           # s
    lambda1: float = 3.0        # um
    lambda2: float = 5.0        # um
    gyro: int = 1
    nsamp: int = 16384


@dataclass
class Element:
    i: int
    surface: int
    kind: int
    cls: int
    material: str
    thickness: float
    tback: float
    conductance: float
    inertial: int
    sectors: int
    tilt: float
    gap: float

    @property
    def cooling(self):
        """inertial, insulated or active."""
        if self.conductance == 0:
            return "insulated"
        if self.inertial and self.conductance < 0:
            return "inertial"
        return "active"

    @property
    def contact(self):
        """The conductance of the back used (W m^-2 K^-1)."""
        if self.conductance >= 0:
            return self.conductance
        return INERTIAL if self.inertial else ACTIVE


@dataclass
class Settings:
    options: Options = field(default_factory=Options)
    elements: list = field(default_factory=list)
    summary: np.ndarray = None
    peak: tuple = None          # (temperature, element (1-based), position)

    @classmethod
    def read(cls, path):
        """The file b2plot wthget wrote."""
        with open(path) as f:
            lines = f.read().splitlines()
        o = lines[2].split()
        opts = Options(*(t(v) for t, v in zip(
            (int, int, float, float, float, float, float, int, int), o)))
        n = int(lines[3].split()[1])
        els = []
        for line in lines[5:5 + n]:
            w = line.split()
            els.append(Element(int(w[0]), int(w[1]), int(w[2]), int(w[3]),
                               "" if w[4] == "none" else w[4], float(w[5]),
                               float(w[6]), float(w[7]), int(w[8]),
                               int(w[9]), float(w[10]), float(w[11])))
        out = cls(opts, els)
        rest = lines[5 + n:]
        for k, line in enumerate(rest[:-1]):
            if line.startswith("summary"):
                out.summary = np.array([float(v) for v in rest[k + 1].split()])
            elif line.startswith("peak"):
                w = rest[k + 1].split()
                out.peak = (float(w[0]), int(w[1]), float(w[2]))
        return out

    def write(self, path):
        """The file for b2plot wthset (the layout it reads)."""
        o = self.options
        rows = ["b2plot wall heat 1",
                "mode show hold tstart cool lambda1 lambda2 gyro nsamp",
                "%d %d %.8e %.8e %.8e %.8e %.8e %d %d" % (
                    o.mode, o.show, o.hold, o.tstart, o.cool, o.lambda1,
                    o.lambda2, o.gyro, o.nsamp),
                "elements %8d" % len(self.elements),
                "i surface type class material thickness tback conductance "
                "inertial sectors tilt gap"]
        for e in self.elements:
            rows.append("%6d %6d %4d %3d %-6s %.8e %.8e %.8e %d %d %.8e "
                        "%.8e" % (e.i, e.surface, e.kind, e.cls,
                                  e.material or "none", e.thickness,
                                  e.tback, e.conductance, e.inertial,
                                  e.sectors, e.tilt, e.gap))
        with open(path, "w") as f:
            f.write("\n".join(rows) + "\n")


def paths():
    """Two scratch files for the exchange with b2plot (the one sent, the
    one it writes back)."""
    d = tempfile.mkdtemp(prefix="solpsviewer_wallheat_")
    return os.path.join(d, "set.txt"), os.path.join(d, "get.txt")


def tokens_get(path):
    """b2plot tokens writing the settings to path, leaving the classes of
    the elements on the wall stack (a field to send back)."""
    return "'%s' wthget wthclass" % path


def tokens_apply(sent, back):
    """b2plot tokens taking the settings of sent, computing (wthsurf) and
    writing the settings with the summary to back."""
    return "'%s' wthset wthsurf '%s' wthget" % (sent, back)


def groups(settings, by):
    """{key: [element indices (0-based)]} of the elements by EIRENE surface
    ("surface") or one each ("element"), in the order of their first
    element."""
    out = {}
    els = settings.elements
    if by == "element":
        return {e.i: [k] for k, e in enumerate(els)}
    for k, e in enumerate(els):
        out.setdefault(e.surface, []).append(k)
    return out


def set_value(settings, members, name, value):
    """The element data name (a field of Element, or cooling) of the
    elements members set to value."""
    for k in members:
        e = settings.elements[k]
        if name == "cooling":
            if value == "inertial":
                e.inertial, e.conductance = 1, -1.0
            elif value == "insulated":
                e.inertial, e.conductance = 0, 0.0
            elif e.cooling != "active":
                e.inertial, e.conductance = 0, ACTIVE
        elif name == "gap":
            e.gap = max(float(value), GAP_MIN) if e.sectors > 0 else \
                float(value)
        else:
            setattr(e, name, type(getattr(e, name))(value))
            if name == "sectors" and e.sectors > 0 and e.gap < GAP_MIN:
                e.gap = GAP_DEFAULT


def tile_problem(settings, seg):
    """Why the tiles of an element cannot be computed (b2plot would stop:
    sources/wall_tiles.F tile_shape), None if they all can: the period on
    the mid radius of the element (seg, its ends) less the gap must stay
    positive, the tilt below 45 degrees, and a tilted top must not reach
    over the gap into the next tile."""
    seg = np.asarray(seg, float).reshape(-1, 4)
    for k, e in enumerate(settings.elements[:len(seg)]):
        if e.sectors <= 0:
            continue
        per = np.pi * (seg[k, 0] + seg[k, 2]) / e.sectors
        a = np.radians(e.tilt)
        dl = per - e.gap
        if e.gap < GAP_MIN:
            return "element %d: the gap is below %g mm" % (e.i,
                                                          GAP_MIN * 1e3)
        if dl <= 0:
            return "element %d: the gap (%g mm) is not below the tile " \
                "period (%.4g mm)" % (e.i, e.gap * 1e3, per * 1e3)
        if abs(e.tilt) >= 45.0:
            return "element %d: the tilt is not below 45 degrees" % e.i
        if e.gap * np.cos(a) < dl * np.tan(a) * np.sin(a):
            need = dl * np.tan(a) * np.sin(a) / np.cos(a)
            return "element %d: the tilted tiles overlap (gap at least " \
                "%.3g mm for a tilt of %g degrees)" % (e.i, need * 1e3,
                                                       e.tilt)
        if e.thickness <= 0:
            return "element %d: no thickness" % e.i
    return None


def common(settings, members, name):
    """The value of name shared by the elements members, else None."""
    vals = {getattr(settings.elements[k], name) for k in members}
    return vals.pop() if len(vals) == 1 else None
