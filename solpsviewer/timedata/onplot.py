"""What the 2D plot shows for the quantity chosen on the Run tracing page:
the same quantity of the movie files (b2movies.nc) at the frames shown on
the page, never the final state: the state of the plasma and of the
neutrals, the transport coefficients of a profile or a chord, the state
and sources of a volume tally on its volume region alone; a flux as its
component through the faces of its place (poloidal along a target, radial
through the wall and private flux region boundaries and at a midplane)
with the vector of both components over it; the vector alone for a face
tally. The frames of the movie file are those at exactly the times of the
frames shown (movie_source): none when it was not written at one of them
or was written between them."""

import numpy as np

from .traces import FLUXES, NEUTRALS, RADIAL, STATE

TOL = 1e-9                          # relative: the same time step
STATE_NAMES = {k: k for k in STATE + ("ua",)}
NEUTRAL_NAMES = {k: k + "2" for k in NEUTRALS}
NEUTRAL_NAMES.update((k + "2", k + "2") for k in NEUTRALS)  # chords
# transport coefficients of b2time.nc and of the chords -> movie names
COEFFICIENTS = {"dn": "dna", "dp": "dpa", "vx": "vlax", "vy": "vlay",
                "vs": "vsa", "ke": "hce", "ki": "hci", "dna": "dna",
                "dpa": "dpa", "vlax": "vlax", "vlay": "vlay", "vsa": "vsa",
                "hce": "hce", "hci": "hci"}
# fluxes of b2time.nc (time traces: integrated; profiles: along the
# targets) -> the movie name without its component; fo3d (fni, summed
# over the ions) as the ion particle flux of the species chosen; the total
# energy flux and the electron flux are not in the movie files
FLUX_BASES = {"fni": "fna", "fee": "fhe", "fei": "fhi", "fch": "fch",
              "fn": "fna", "fo": "fna", "fe": "fhe", "fi": "fhi",
              "fc": "fch"}
NO_MOVIE = ("fet", "pw", "fl", "ft")
VOLUME_TALLIES = {
    "nereg": "ne", "nareg": "na", "tereg": "te", "tireg": "ti",
    "poreg": "po", "rsanareg": "rsana", "rranareg": "rrana",
    "rcxnareg": "rcxna", "rsahireg": "rsahi", "rrahireg": "rrahi",
    "rcxhireg": "rcxhi", "rqahereg": "rqahe", "rqradreg": "rqrad"}
FACE_TALLIES = {"fnareg": "fna", "fhereg": "fhe", "fhireg": "fhi",
                "fchreg": "fch"}


def _flux(base, side):
    """(component plotted, vector) of the flux base through faces of
    side "x" (poloidal) or "y" (radial)."""
    return base + side, "%sx %sy" % (base, base)


def _plain(base, coefficients=False):
    """The movie name of a state (or transport coefficient) name."""
    return STATE_NAMES.get(base) or NEUTRAL_NAMES.get(base) or (
        COEFFICIENTS.get(base) if coefficients else None)


def what(key, item, place=None):
    """(plasma name, vector name, volume regions) of the movie files the
    2D plot shows for the item of the Run tracing tab key ("trace",
    "profile", "chord", "vtally", "stally"); place: the region of a tally
    ("v0" the whole plasma); None where it shows nothing."""
    if item is None:
        return None, None, None
    if key == "trace":
        base = item.parts[0][0]
        for end in ("sepm", "sepi", "sepa", "mxip", "mxap", "xip", "xap",
                    "yip", "yap"):
            if base.endswith(end):
                base = base[:-len(end)]
                break
        if base in FLUX_BASES and base in FLUXES:
            return _flux(FLUX_BASES[base],
                         "y" if item.place in RADIAL else "x") + (None,)
        return (None if base in NO_MOVIE else _plain(base)), None, None
    if key == "profile":
        base, letter = item.name.split("3d")[0], item.name.split("3d")[-1]
        if base in FLUX_BASES:
            return _flux(FLUX_BASES[base],
                         "y" if letter in ("a", "i") else "x") + (None,)
        return _plain(base, True), None, None
    if key == "chord":
        name = item.name
        if name[:-1] in ("fna", "fhe", "fhi", "fch") and name[-1] in "xy":
            return _flux(name[:-1], name[-1]) + (None,)
        return _plain(name, True), None, None
    if key == "vtally":
        name = VOLUME_TALLIES.get(item.name)
        region = None if not place or place == "v0" else \
            (int(place[1:]),)
        return name, None, region if name else None
    if key == "stally":
        base = FACE_TALLIES.get(item.name)
        return None, _flux(base, "x")[1] if base else None, None
    return None, None, None


def _frames_at(times, at):
    """(first, last, step) (1-based) of the frames of times at exactly the
    times at, one step apart; None if one is missing or the steps
    differ."""
    times = np.asarray(times, float)
    at = np.asarray(at, float)
    if not len(times) or not len(at):
        return None
    k = np.clip(np.searchsorted(times, at), 0, len(times) - 1)
    near = np.where(np.abs(times[np.maximum(k - 1, 0)] - at) <
                    np.abs(times[k] - at), np.maximum(k - 1, 0), k)
    if np.any(np.abs(times[near] - at) > TOL * np.maximum(np.abs(at),
                                                          1e-30)):
        return None
    steps = np.unique(np.diff(near))
    if len(steps) > 1 or (len(steps) and steps[0] < 1):
        return None
    return int(near[0]) + 1, int(near[-1]) + 1, int(steps[0]) if \
        len(steps) else 1


def movie_source(movie, times, frames, std=False, ref=None):
    """The source (b2plot request) of the movie file number movie with
    frame times times at exactly the times of frames: (movie, first,
    last) for their mean, with the statistic ("std": their standard
    deviation, ("step", n): every n-th frame) and the reference subtracted
    (the mean of the frames at the times ref) where needed; None when the
    file has no frame at one of them or has others between them."""
    got = _frames_at(times, frames)
    if got is None:
        return None
    k1, k2, step = got
    if std and step != 1:
        return None
    r = None
    if ref:
        back = _frames_at(times, ref)
        if back is None or back[2] != 1:
            return None
        r = back[:2]
    stat = "std" if std else "mean" if step == 1 else ("step", step)
    return (movie, k1, k2) if stat == "mean" and r is None else \
        (movie, k1, k2, stat, r)
