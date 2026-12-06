"""The plasma state file of a run as b2pl.exe opens it (open_b2fstate):
b2fstate when it holds a plasma state, else b2fstati (a run stopped by
an error leaves b2fstate without one)."""

import os

from ..tools.cellfiles import GeometryFile
from .find import find_file


def state_file(folder):
    """Path of the file b2pl.exe reads the species and the state from."""
    path = os.path.join(folder, "b2fstate")
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        with open(path, errors="replace") as f:
            for k, line in enumerate(f):
                if k >= 10000:
                    break
                if line[:4] == "*cf:" and " na " in line[4:]:
                    return path
    rel = find_file(folder, "b2fstati")
    if rel is None:
        raise FileNotFoundError("b2fstate without plasma state, and no "
                                "b2fstati")
    return os.path.normpath(os.path.join(folder, rel))


class StateHeader:
    """Sizes, species charges and masses, label and time of the state."""

    def __init__(self, folder):
        f = GeometryFile(state_file(folder))
        self.nCv, self.nFc, self.ns = (f.scalar(n) for n in
                                       ("nCv", "nFc", "ns"))
        self.zamin, self.zamax, self.zn, self.am = (
            f.get(n) for n in ("zamin", "zamax", "zn", "am"))
        t = f.get("time")
        self.time = float(t[0]) if t is not None else 0.0
