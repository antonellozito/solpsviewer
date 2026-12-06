"""The local data engine and its place beside b2plot.

SOLPSVIEWER_ENGINE chooses the source of the data: "b2plot" (b2pl.exe
only), "mixed" (the default: the local engine answers what it can, b2pl.exe
the rest) or "local" (no b2pl.exe; what the local engine cannot answer
returns no data). The local engine serves runs with a 3.2 b2fgmtry; other
runs go to b2pl.exe whole. Requests on the plasma state are answered here
only when the run has a b2fplasma of version 03.002.001 or later (older
ones lack sources b2pl.exe computes again). It answers with the decoded
messages b2pl.exe would send (values in double precision), so the client
(data.Run) reads both alike.
"""

import collections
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
from .files import eirene as eirene_files
from .files import geometry
from .files import movies
from .files.find import find_file
from .files.inputs import B2mn
from .files.plasma import StateHeader
from .mesh import derive, messages, wall as wall_mod

ENGINES = ("b2plot", "mixed", "local")
INIT = "help\nguigeom\nguimvinf"
MESH = (INIT, "guifgeom", "guitface")
# the first b2fplasma version holding all the sources of the run
PLASMA_VERSION = "03.002.001"
# depths of the seven stacks of b2plot after a request (SYNC)
CLEAN = (0, 0, 0, 0, 0, 0, 1)


def engine_name():
    name = os.environ.get("SOLPSVIEWER_ENGINE", "mixed").strip().lower()
    return name if name in ENGINES else "mixed"


def supported(folder):
    """(True, "") when the local engine serves the run in folder, else
    (False, why)."""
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
    if not m or (int(m.group(1)), int(m.group(2))) < (3, 2):
        return False, "b2fgmtry older than 3.2"
    try:
        grid = geometry.read(folder)
        why = derive.unsupported(grid, B2mn(folder))
    except (OSError, ValueError, geometry.GridError) as err:
        return False, "b2fgmtry not read: %s" % err
    if why:
        return False, why
    _GRIDS[os.path.realpath(folder)] = grid
    return True, ""


# the grid read by supported(), used once by the engine of that folder
_GRIDS = {}


# ---------------------------------------------------------------- species
ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe "
    "Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In "
    "Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf "
    "Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U").split()
NUCLEAR_MASS = (
    1, 4, 7, 9, 11, 12, 14, 16, 18, 20, 23, 24, 27, 28, 31, 32, 35, 40, 39,
    40, 45, 48, 51, 52, 55, 56, 59, 58, 63, 64, 70, 73, 75, 80, 80, 84, 85,
    88, 89, 90, 93, 96, 98, 100, 103, 106, 108, 112, 115, 118, 122, 128,
    127, 132, 133, 138, 139, 140, 141, 144, 145, 152, 152, 156, 159, 162,
    165, 167, 169, 174, 175, 180, 181, 184, 187, 192, 193, 195, 197, 200,
    205, 208, 209, 209, 210, 222, 223, 226, 227, 232, 231, 238)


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
    the run in folder (where b2pl.exe would run)."""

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
        except Exception:                       # noqa: BLE001 (b2pl.exe
            return False                        # answers; init says why)
        return self.run is not None and Machine(self.run).supported(body)

    def _load(self):
        with self._lock:
            if self._loaded:
                return
            f = self.folder
            self.header = StateHeader(f)
            self.b2mn = B2mn(f)
            self.mesh = derive.load(f, _GRIDS.pop(os.path.realpath(f),
                                                  None))
            self.console = list(self.mesh.console)
            self.use_eirene = self.b2mn.get_int("b2mndr_eirene", 0)
            self.f44 = eirene_files.fort44(f) if self.use_eirene else None
            self.tri = eirene_files.triangles(f) if self.use_eirene \
                else None
            self.label = run_label(self.b2mn.label)
            self.run = self._plasma_run()
            self._loaded = True

    def _plasma_run(self):
        """The run of the requests on the plasma state, or None when
        b2pl.exe answers them (no b2fplasma, or an older one)."""
        h = self.header
        path = os.path.join(self.folder, "b2fplasma")
        if not os.path.isfile(path):
            return None
        species = [species_name(h.zn[i], h.zamin[i], h.zamax[i], h.am[i])
                   for i in range(h.ns)]
        run = Run(self.folder, self.mesh, self.b2mn, h, species, self.label)
        if run.plasma.version < PLASMA_VERSION:
            return None
        return run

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
        if self.use_eirene and find_file(self.folder, "fort.1") is not None:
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


# ---------------------------------------------------------------- backends
class _Request:
    def __init__(self, ident, owner, body):
        self.ident, self.owner, self.body = ident, owner, body
        self.events = []
        self.synced = False


class MixedBackend:
    """The interface of b2plot's Backend (start, stop, send, events,
    rundir) over the local engine and, unless engine is "local", one
    b2pl.exe for the requests the local engine does not answer. Events
    go out in the order of the requests, as from one b2pl.exe."""

    def __init__(self, inner, engine, rundir):
        self.inner = inner                      # None: local only
        self.engine = engine
        self.rundir = rundir
        self.events = queue.Queue()
        self._lock = threading.Lock()
        self._order = collections.deque()       # _Request in send order
        self._work = queue.Queue()
        self._worker = None

    # -------------------------------------------------------- interface
    def start(self):
        if self.inner is not None:
            self.inner.start()
            threading.Thread(target=self._pump, daemon=True).start()
        self._worker = threading.Thread(target=self._serve, daemon=True)
        self._worker.start()

    def stop(self, timeout=5.0):
        self._work.put(None)
        if self.inner is not None:
            self.inner.stop(timeout)
        else:
            self.events.put(("exit", 0))

    def send(self, text):
        lines = text.rstrip("\n").split("\n")
        m = re.fullmatch(r"\s*(\d+)\s+sync\s*", lines[-1])
        if m is None:                           # not a request: b2plot's
            return self._to_b2plot(text)
        ident = int(m.group(1))
        body = "\n".join(lines[:-1]).strip()
        local = self.engine.answers(body)
        with self._lock:
            req = _Request(ident, "local" if local or self.inner is None
                           else "b2plot", body)
            self._order.append(req)
        if req.owner == "local":
            self._work.put(req)
            return True
        return self._to_b2plot(text)

    def close_input(self):
        if self.inner is not None:
            self.inner.close_input()

    # ---------------------------------------------------------- inside
    def _to_b2plot(self, text):
        return self.inner.send(text) if self.inner is not None else True

    def _serve(self):
        while True:
            req = self._work.get()
            if req is None:
                return
            try:
                if self.engine.answers(req.body):
                    msgs, console = self.engine.answer(req.body)
                else:
                    msgs, console = [], [
                        "solpsviewer: the local engine has no data for: "
                        "%s\n" % req.body[:200]]
            except Exception as err:            # noqa: BLE001
                msgs = []
                console = ["solpsviewer: local engine error: %s\n" % err] + \
                    traceback.format_exc().splitlines(True)[-6:]
            events = [("console", c) for c in console] + \
                [("decoded", msg) for msg in msgs] + \
                [("decoded", messages.message(3, id=req.ident,
                                              depth=np.array(CLEAN),
                                              toplabel="", top_nz=0))]
            with self._lock:
                req.events.extend(events)
                req.synced = True
                self._flush()

    def _pump(self):
        """Events of b2pl.exe: those of its requests kept in order, the
        rest passed on; its RUNINFO dropped (the local engine sends it
        with the init request)."""
        from solpspy.b2plot import protocol
        for event in self.inner.iter_events():
            if event[0] == "message" and event[1] == 2:
                continue
            with self._lock:
                req = next((r for r in self._order if r.owner == "b2plot"
                            and not r.synced), None)
                if req is None or event[0] in ("eof", "console_eof",
                                               "exit", "error"):
                    self.events.put(event)
                    continue
                req.events.append(event)
                if event[0] == "message" and event[1] == 3 and                         protocol.decode(3, event[2]).id == req.ident:
                    req.synced = True
                self._flush()

    def _flush(self):
        """Pass on the events of the first requests (all of a request
        before the next one's)."""
        while self._order:
            req = self._order[0]
            for event in req.events:
                self.events.put(event)
            req.events = []
            if not req.synced:
                return
            self._order.popleft()


def make_backend(cmd, folder, rundir, record=None):
    """The backend of data.Run for the engine of SOLPSVIEWER_ENGINE."""
    from solpspy.b2plot import backend
    name = engine_name()
    ok = name != "b2plot" and supported(folder)[0]
    if not ok:
        return backend.Backend(cmd, folder, record)
    inner = None if name == "local" else backend.Backend(cmd, folder,
                                                         record)
    mixed = MixedBackend(inner, LocalEngine(folder), folder)
    return mixed
