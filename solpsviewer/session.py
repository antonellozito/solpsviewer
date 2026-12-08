"""The SOLPS-ITER installation of the GUI: which folders are run
directories, the runs opened with the installation ($SOLPSTOP), and the
installation folder chosen in the window when SOLPSTOP is not set. Every
solpsviewer started with the same installation shares one list of runs,
kept in a file of the temporary folder; the folder chosen is kept beside
it."""

import getpass
import os
import re
import tempfile

RUN_FILES = ("b2mn.dat", "b2fstate", "b2fstati")
STATE = ("b2fstate", "b2fplasma")   # written at the end of a run
SLACK = 600.0               # seconds between a file of a run and its state


def is_run(path):
    """A run directory: b2mn.dat or a plasma state file in it."""
    return bool(path) and any(os.path.exists(os.path.join(path, f))
                              for f in RUN_FILES)


def of_state(rundir, path):
    """"" if the file at path was written by the run of the present state
    (within SLACK of the newer of b2fstate and b2fplasma), else why not."""
    name = os.path.basename(path)
    times = [os.path.getmtime(p) for p in (os.path.join(rundir, n)
                                           for n in STATE)
             if os.path.isfile(p)]
    if not times:
        return "No b2fstate or b2fplasma next to %s" % name
    gap = abs(os.path.getmtime(path) - max(times))
    if gap > SLACK:
        return "%s is %s older or newer than b2fstate and b2fplasma: it " \
            "is not from the run of this state" % (name, _age(gap))
    return ""


def _age(seconds):
    for unit, size in (("days", 86400.0), ("hours", 3600.0),
                       ("minutes", 60.0)):
        if seconds >= 2 * size:
            return "%.0f %s" % (seconds / size, unit)
    return "%.0f seconds" % seconds


def runs_folder():
    """Where the runs of the session are ($SOLPSWORK, else
    $SOLPSTOP/runs), or None."""
    if os.environ.get("SOLPSWORK"):
        return os.environ["SOLPSWORK"]
    if os.environ.get("SOLPSTOP"):
        return os.path.join(os.environ["SOLPSTOP"], "runs")
    return None


def shown(path):
    """The run directory as the run line shows it: without the runs
    folder of the session when it is in there."""
    top = runs_folder()
    if top:
        for f in (os.path.abspath, os.path.realpath):
            base, p = f(top), f(path)
            if p.startswith(base + os.sep):
                return p[len(base) + 1:]
    return path


def _folder():
    """The folder of the files of the GUI in the temporary folder."""
    return os.path.join(tempfile.gettempdir(),
                        "solpsviewer-" + getpass.getuser())


def _key(text):
    return re.sub(r"[^\w.-]", "_", text)


def _write(path, text):
    try:
        os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
        part = "%s.%d" % (path, os.getpid())
        with open(part, "w") as f:
            f.write(text)
        os.replace(part, path)
    except OSError:
        pass


def remembered_solpstop():
    """The SOLPS-ITER folder chosen in the window before, or ""."""
    try:
        with open(os.path.join(_folder(), "solpstop")) as f:
            path = f.read().strip()
    except OSError:
        return ""
    return path if is_solpstop(path) else ""


def remember_solpstop(path):
    _write(os.path.join(_folder(), "solpstop"), path + "\n")


# SOLPSTOP of a SOLPS-ITER session (solpsviewer installed in a SOLPS-ITER
# tree), as it was when solpsviewer started; "" in standalone use
SESSION_SOLPSTOP = os.environ.get("SOLPSTOP", "")


def installation_of(path):
    """The SOLPS-ITER installation a run folder lies in (the first folder
    above it with setup.csh or setup.ksh), or ""."""
    path = os.path.abspath(path)
    while True:
        up = os.path.dirname(path)
        if up == path:
            return ""
        path = up
        if is_solpstop(path):
            return path


def follow_run(rundir):
    """In standalone use (no SOLPSTOP of a session) the data of a run
    (atomic data, ADAS, EIRENE databases) come from the SOLPS-ITER
    installation the run lies in, as B2.5 and EIRENE took them: SOLPSTOP
    set to it; a run outside any keeps the SOLPSTOP chosen before."""
    if SESSION_SOLPSTOP:
        return
    top = installation_of(rundir)
    if top:
        os.environ["SOLPSTOP"] = top


def is_solpstop(path):
    """A SOLPS-ITER installation folder: setup.csh (or setup.ksh) in it."""
    return bool(path) and any(os.path.isfile(os.path.join(path, f))
                              for f in ("setup.csh", "setup.ksh"))


class Recent:
    """The runs opened with the SOLPS-ITER installation ($SOLPSTOP), newest
    first. The list of a SOLPS-ITER session (SOLPS_SESSION) of earlier
    versions is taken over once."""

    def __init__(self):
        self.mine = []
        top = os.environ.get("SOLPSTOP", "")
        self.path = os.path.join(_folder(), "runs-" + _key(
            os.path.realpath(top) if top else "none"))
        sid = os.environ.get("SOLPS_SESSION", "")
        if sid and not os.path.exists(self.path):
            try:
                with open(os.path.join(_folder(), "runs-" + _key(sid))) as f:
                    _write(self.path, f.read())
            except OSError:
                pass

    def runs(self):
        try:
            with open(self.path) as f:
                return [p.rstrip("\n") for p in f if p.strip()]
        except OSError:
            pass
        return list(self.mine)

    def add(self, path):
        self.mine = [path] + [p for p in self.runs() if p != path]
        _write(self.path, "".join(p + "\n" for p in self.mine))
