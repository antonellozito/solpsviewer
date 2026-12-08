"""The data engine of the GUI: it reads the files of a run and answers
the requests of the client (data.Run) with the decoded messages b2plot
answers them with (values in double precision). It serves runs with a
3.2 b2fgmtry and runs of 3.0 and 3.1 (a structured b2fgmtry and state,
converted as b2us does: mesh.structured, files.structured_state). The
sources a b2fplasma older than 03.002.001 lacks, or all of them without
b2fplasma (a run in progress), are computed from the state as b2pl.exe
computes them (engine.recompute).
"""

import os
import queue
import re
import threading
import time
import traceback

import numpy as np

from .engine import catalogue
from .engine.run import Run
from .engine.stack import Machine
from .engine.texts import ELEMENTS, NUCLEAR_MASS
from .files import eirene as eirene_files
from .files import geometry
from .files import movies
from .files.find import find_file
from .files.inputs import B2mn
from .files.plasma import StateHeader
from .mesh import derive, messages, wall as wall_mod

INIT = "help\nguigeom\nguimvinf"
MESH = (INIT, "guifgeom", "guitface")
# depths of the seven stacks of b2plot after a request (SYNC)
CLEAN = (0, 0, 0, 0, 0, 0, 1)


def supported(folder):
    """(True, "") when the engine reads the grid of the run in folder,
    else (False, why)."""
    rel = find_file(folder, "b2fgmtry")      # as cfopen finds it
    if rel is None:
        return False, "no b2fgmtry"
    path = os.path.join(folder, rel)
    try:
        with open(path, errors="replace") as f:
            head = f.readline()
    except OSError:
        return False, "no b2fgmtry"
    m = re.match(r"VERSION(\d\d)\.(\d\d\d)", head)
    if not m:
        return False, "b2fgmtry without a version"
    try:
        grid = derive.read_grid(folder)
    except (OSError, ValueError, geometry.GridError) as err:
        return False, "b2fgmtry not read: %s" % err
    _GRIDS[os.path.realpath(folder)] = grid
    return True, ""


# the grid read by supported(), used once by the engine of that folder
_GRIDS = {}


class RunError(RuntimeError):
    """A run the engine cannot read (its grid)."""


# ---------------------------------------------------------------- species
def _nint(x):
    return int(np.sign(x) * np.floor(abs(x) + 0.5))


def species_name(zn, zamin, zamax, am, decorate=True):
    """The species label of b2plot (species.F), e.g. ' D^{+1}'."""
    izn, izmin, izmax, imi = (_nint(v) for v in (zn, zamin, zamax, am))
    s = ""
    if izn == 0:
        s = " n"
    elif izn == 1:
        s = {1: " H", 2: " D", 3: " T"}.get(imi, "")
    elif imi != NUCLEAR_MASS[izn - 1]:
        s = " " + ("^{" if decorate else "") + str(imi) + \
            ("}" if decorate else "") + ELEMENTS[izn - 1]
    else:
        s = " " + ELEMENTS[izn - 1]
    s = s.rstrip() + ("^{" if decorate else "")
    if izmin > 0:
        s += "+"
    elif izmin < 0:
        s += "-"
    s += str(abs(izmin))
    if izmax != izmin:
        s += "_" + ("+" if izmax > 0 else "-" if izmax < 0 else "") + \
            str(abs(izmax))
    return s + ("}" if decorate else "")


def run_label(b2mn_label):
    """lblmn of b2pl.exe: the program id (b2xxid: program, version, date,
    time and user of this start) and the label of b2mn.dat."""
    import getpass
    try:
        user = getpass.getuser()
    except Exception:              # noqa: BLE001 (no user name: blank)
        user = ""
    job = (time.strftime("%Y-%m-%d  %H:%M") + " " + "%-16s" % user[:16])
    lbl0 = "%-8s %s%s %s" % ("b2mn", "B2.5 bjb99/7", " SOLPS-ITER ",
                              "%-26s" % job[:26])
    return (lbl0 + "%-60s" % b2mn_label[:60]).rstrip()


# ----------------------------------------------------------------- engine
class LocalEngine:
    """The requests of the GUI the local engine answers, on the files of
    the run in folder."""

    def __init__(self, folder):
        self.folder = folder
        self._loaded = False
        self._lock = threading.Lock()
        # netCDF4 turns off the HDF5 error printing of the thread that
        # imports it: import it here (GUI thread), not first in the worker,
        # or every netCDF file the GUI writes prints HDF5 diagnostics
        try:
            import netCDF4                      # noqa: F401
        except ImportError:
            pass

    def answers(self, body):
        if body in MESH:
            return True
        try:
            self._load()
        except Exception:                       # noqa: BLE001 (the init
            return False                        # request says why)
        return self.run is not None and Machine(self.run).supported(body)

    def refused(self, body):
        """Why body is not answered: the reason of a data label of this
        run, else the general line."""
        why = Machine(self.run).refused(body) if self.run is not None \
            else ""
        if why and why != "unknown":
            return why + "\n"
        return "solpsviewer: no data for: %s\n" % body[:200]

    def _load(self):
        with self._lock:
            if self._loaded:
                return
            f = self.folder
            ok, why = supported(f)
            if not ok:
                raise RunError("cannot read the run in %s: %s" % (f, why))
            self.header = StateHeader(f)
            self.b2mn = B2mn(f)
            self.mesh = derive.load(f, _GRIDS.pop(os.path.realpath(f),
                                                  None))
            if self.mesh.structured:            # the sizes after b2us
                self.header.nCv = self.mesh.nCv
                self.header.nFc = self.mesh.nFc
            self.console = list(self.mesh.console)
            self.use_eirene = self.b2mn.get_int("b2mndr_eirene", 0)
            self.f44 = eirene_files.fort44(f) if self.use_eirene else None
            self.tri = eirene_files.triangles(f) if self.use_eirene \
                else None
            self.label = run_label(self.b2mn.label)
            self.run = self._plasma_run()
            self._loaded = True

    def _plasma_run(self):
        """The run of the requests on the plasma state (b2fstate, and
        b2fplasma when there is one)."""
        h = self.header
        species = [species_name(h.zn[i], h.zamin[i], h.zamax[i], h.am[i])
                   for i in range(h.ns)]
        return Run(self.folder, self.mesh, self.b2mn, h, species,
                   self.label)

    def answer(self, body):
        """(messages, console lines) of a request."""
        self._load()
        m = self.mesh
        if body == "guifgeom":
            return [messages.facegeom(m)], []
        if body == "guitface":
            offset = self.b2mn.get_int("b2mwti_target_offset", 1)
            return [messages.target_faces(m, offset)], []
        if body == INIT:
            return self._init()
        return Machine(self.run).execute(body)

    def _init(self):
        m, f, out = self.mesh, self.folder, []
        console = list(self.console)
        rev = derive.reverse_classical(m)
        wall = wall_mod.init_wall_elements(m)
        console.append(" Wall:%6d elements in%4d segments\n" % (
            wall.nbnd, wall.nsegments))
        line = wall_mod.eirene_wall(m, wall, self.f44)
        if line:
            console.append(line + "\n")
        out.append(self._runinfo(wall))
        out.append(messages.message(5, categories=catalogue.categories()))
        out.append(messages.geometry(m, rev))
        ves, c = messages.vessel(f)
        out += ves
        console += c
        out += messages.separatrices(m)
        out += messages.boundary(m)
        st, c = messages.structure(f)
        out += st
        console += c
        out += messages.wall_overlay(wall)
        ch, c = messages.chords(f)
        out += ch
        console += c
        out += messages.targets(m)
        pm, c = messages.psimap(m, f)
        if pm is not None:
            out.append(pm)
        console += c
        if self.tri is not None:
            out.append(messages.trimesh(self.tri))
        ns = self.header.ns
        nsw = max(ns + 3, (ns + 1) * (ns + 1) - 1)
        eir = None
        if self.tri is not None:
            dims = eirene_files.dimensions(f, self.f44)
            eir = (len(self.tri.corners), max(1, *dims))
        mv, c = movies.movie_messages(f, m.nCv, m.nFc, nsw + 1, eir,
                                      messages.message)
        out += mv
        console += c
        return out, console

    def _runinfo(self, wall):
        h, m = self.header, self.mesh
        if self.use_eirene and (find_file(self.folder, "fort.1") or
                                find_file(self.folder, "input.dat")):
            natm, nmol, nion = eirene_files.dimensions(self.folder,
                                                       self.f44)
        else:
            natm, nmol, nion = 6, 3, 3      # DEF_NATM, DEF_NMOL, DEF_NION
        species = [species_name(h.zn[i], h.zamin[i], h.zamax[i], h.am[i])
                   for i in range(h.ns)]
        ntrii = len(self.tri.corners) if self.tri is not None else 0
        return messages.message(
            2, nCv=m.nCv, nCi=m.nCi, nFc=m.nFc, nVx=m.nVx,
            isClassicalGrid=m.isClassicalGrid, nx=m.nx, ny=m.ny, ns=h.ns,
            natm=natm, nmol=nmol, nion=nion, ntrii=ntrii, nbnd=wall.nbnd,
            with_eirene=self.use_eirene, time=h.time,
            label=self.label, nsp=h.ns, species=species)


# ----------------------------------------------------------------- backend
class Backend:
    """The data channel of data.Run: the requests answered one after the
    other by the local engine in a worker thread; their events (console
    lines, decoded messages, the SYNC that ends each) in the queue
    events."""

    def __init__(self, engine, rundir):
        self.engine = engine
        self.rundir = rundir
        self.events = queue.Queue()
        self._work = queue.Queue()
        self._worker = None

    def start(self):
        self._worker = threading.Thread(target=self._serve, daemon=True)
        self._worker.start()

    def stop(self, timeout=5.0):
        self._work.put(None)
        self.events.put(("exit", 0))

    def send(self, text):
        """A request: its lines, the last one "<id> sync"."""
        lines = text.rstrip("\n").split("\n")
        m = re.fullmatch(r"\s*(\d+)\s+sync\s*", lines[-1])
        if m is not None:
            self._work.put((int(m.group(1)),
                            "\n".join(lines[:-1]).strip()))
        return True

    def _serve(self):
        while True:
            item = self._work.get()
            if item is None:
                return
            ident, body = item
            try:
                if self.engine.answers(body):
                    msgs, console = self.engine.answer(body)
                else:
                    msgs, console = [], [self.engine.refused(body)]
            except Exception as err:            # noqa: BLE001
                msgs = []
                console = ["solpsviewer: error: %s\n" % err] + \
                    traceback.format_exc().splitlines(True)[-6:]
            for c in console:
                self.events.put(("console", c))
            for msg in msgs:
                self.events.put(("decoded", msg))
            self.events.put(("decoded", messages.message(
                3, id=ident, depth=np.array(CLEAN), toplabel="",
                top_nz=0)))


def make_backend(folder):
    """The backend of data.Run on the files of folder."""
    return Backend(LocalEngine(folder), folder)
