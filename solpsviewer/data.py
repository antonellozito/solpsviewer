"""Data client of the GUI: raw grid, overlays and fields from b2pl.exe.

The GUI sends only the data commands of b2plot (guigeom, guifield,
guiefld, guivect, each request ended by "<id> sync") and receives raw
arrays. Reading the run and computing the quantities stay in Fortran;
this module only decodes and caches what b2plot sends.
"""

import os
import queue
import re
import struct
from dataclasses import dataclass, field

import numpy as np

from solpspy.b2plot import protocol
from . import local
from .model import (MovieFile, MovieVar, PsiMap, TriMesh, make_face_field,
                    make_target_faces,
                    make_faces, make_field, make_geometry, make_vector,
                    set_psin)

MOVIE_FILES = (1, 2)    # b2movies.nc, eirenemovies.nc (not b2tallies.nc)
CACHE_BYTES = 512 * 2 ** 20     # fields kept (movie frames add up)

OP = protocol.OPCODES
# overlay roles of b2plot: 1 mesh.extra, 4 structure.dat
LAYER_ROLES = {1: "vessel", 2: "separatrices", 3: "boundary",
               4: "structure", 5: "wall"}
NAMED = {6: "chords: ", 8: "target: "}  # overlay roles sent per name


@dataclass
class Request:
    ident: int
    kind: str                   # "init", "field", "efield", "vector",
    name: str                   # "evector", "overlay", "faces", "face"
    ops: tuple = ()
    result: object = None
    console: list = field(default_factory=list)
    paths: list = field(default_factory=list)   # files of an export
    source: tuple = None        # movie (file, first, last frame)
    per: tuple = ()             # tokens after the label(s), not in the
    #                             name and ops of the result (densities)

    @property
    def key(self):
        return (self.kind, self.name, self.ops, self.source) + (
            (self.per,) if self.per else ())


# b2plot reads 500 characters per line: a word ending in the last one would
# run into the first word of the next line
LINE = 499


def lines(text):
    """Command text in lines b2plot reads whole: longer lines broken
    between tokens (the stacks carry over from line to line)."""
    out = []
    for line in text.split("\n"):
        cur = ""
        for word in line.split():
            if cur and len(cur) + 1 + len(word) > LINE:
                out.append(cur)
                cur = word
            else:
                cur = cur + " " + word if cur else word
        out.append(cur)
    return "\n".join(out)


class Run:
    """One b2pl.exe serving the data of one run directory."""

    def __init__(self, cmd, rundir, record=None, cwd=None):
        """cwd: where b2plot runs (default the run directory)."""
        self.backend = local.make_backend(cmd, cwd or rundir, rundir,
                                          record)
        self.rundir = rundir
        self.state = ("finished", "")   # runstate.state of the run
        self.info = None
        self.catalog = []
        self.geometry = None
        self.layers = {}            # role name -> (n, 4) segments
        self.trimesh = None
        self.eirene = True          # b2plot has EIRENE data (_no_eirene)
        self.left_out = []          # movie files left out for want of it
        self.psimap = None
        self.movies = {}            # 1, 2 -> MovieFile
        self.cache = {}             # request key -> Field or Vector
        self.pending = []           # requests in flight, in order
        self.next_id = 0
        self.ended = set()
        self.bye = False
        self.exit_status = None
        self.console = []
        self._layer = None
        self._segments = []
        self._result = None
        self._levels = None

    # ------------------------------------------------------------ control
    def start(self):
        self.backend.start()
        # the catalogue first: there even if an older b2pl.exe stops at a
        # command made for solpsviewer (app.MainWindow._too_old)
        return self._request("init", "", "help\nguigeom\nguimvinf\n")

    def stop(self):
        self.backend.stop()

    def alive(self):
        return not self.bye and "exit" not in self.ended

    def _request(self, kind, name, text, ops=(), source=None, per=()):
        self.next_id += 1
        req = Request(self.next_id, kind, name, tuple(ops), source=source,
                      per=tuple(per))
        self.pending.append(req)
        self.backend.send(lines(text) + "%d sync\n" % req.ident)
        return req

    def _lookup(self, kind, name, ops, source=None, per=()):
        key = (kind, name, tuple(ops), source) + ((tuple(per),) if per
                                                  else ())
        if key in self.cache:
            self.cache[key] = self.cache.pop(key)       # most recent
            return self.cache[key]
        for req in self.pending:
            if req.key == key:
                return req
        return None

    @staticmethod
    def _movie(name, source):
        """b2plot tokens pushing a movie variable: the mean (or with "std"
        in source the standard deviation, with ("step", n) the mean of
        every n-th frame) of frames first to last of file 1 (b2movies.nc)
        or 2 (eirenemovies.nc)."""
        stat = source[3] if len(source) > 3 else "mean"
        if isinstance(stat, tuple):
            return "'%s' %d %d %d %d mvfrstep" % ((name,) + tuple(
                source[:3]) + (stat[1],))
        cmd = "mvfrstd" if stat == "std" else "mvframe"
        return "'%s' %d %d %d %s" % ((name,) + tuple(source[:3]) + (cmd,))

    @classmethod
    def _push(cls, name, source, ops, eirene):
        """Tokens of a quantity with its operations, minus the reference of
        source (frames, or "final": the final state) when it has one."""
        words = [cls._head(name, source)] + list(ops)
        ref = source[4] if source and len(source) > 4 else None
        if ref is not None:
            back = None if ref == "final" else source[:1] + tuple(ref)
            words += [cls._head(name, back)] + list(ops) + [
                "em-" if eirene else "m-"]
        return words

    @classmethod
    def _head(cls, name, source):
        """Tokens pushing a label or a derived quantity ({name} operands,
        expression.py), the movie frames standing for them with source."""
        if "{" not in name:
            return cls._movie(name, source) if source else name
        return re.sub(r"\{([^}]+)\}", lambda m: cls._movie(
            m.group(1), source) if source else m.group(1), name)

    def field(self, name, eirene=False, ops=(), source=None, wall=False,
              per=()):
        """Cached Field, or a Request whose result arrives later.

        ops are b2plot operations applied after the label, e.g.
        ("0 -1 sumz",) for the sum over the species; source (file,
        first, last) takes the mean of movie frames instead of the
        final state; wall: a field of the wall stack (at the wall
        elements); per: operations before ops, kept out of the name and
        ops of the result (the density of a source or a flux).
        """
        source = tuple(source) if source else None
        kind = "wfield" if wall else "efield" if eirene else "field"
        found = self._lookup(kind, name, ops, source, per)
        if found is not None:
            return found
        cmd = "guiwfld" if wall else "guiefld" if eirene else "guifield"
        text = " ".join(self._push(name, source, tuple(per) + tuple(ops),
                                   eirene) + [cmd])
        return self._request(kind, name, text + "\n", ops, source, per)

    def faces(self):
        """The faces of the grid (model.Faces) or a Request; None when the
        b2pl.exe of the run has no guifgeom (older than solpsviewer's face
        comparisons)."""
        if not self.has("guifgeom"):
            return None
        found = self._lookup("faces", "", ())
        return found if found is not None else self._request(
            "faces", "", "guifgeom\n")

    def face(self, name):
        """A face array of the plasma state (model.FaceField: fna, fmo,
        fne, fhe, fhi, fht, fch, fhj, fhm, fhp, fna_32, fna_52, fhn) or a
        Request; None without guiface in the b2pl.exe."""
        if not self.has("guiface"):
            return None
        found = self._lookup("face", name, ())
        return found if found is not None else self._request(
            "face", name, "'%s' guiface\n" % name)

    def target_faces(self):
        """The faces of the grid targets (model.TargetFaces) or a
        Request; None without guitface in the b2pl.exe."""
        if not self.has("guitface"):
            return None
        found = self._lookup("tfaces", "", ())
        return found if found is not None else self._request(
            "tfaces", "", "guitface\n")

    def has(self, command):
        """Whether the b2pl.exe of the run has the b2plot command."""
        return any(command == n.strip() for cat, entries in self.catalog
                   if cat == "Matrix functions" for n, _, _ in entries)

    def vector(self, first, second, eirene=False, ops=(), source=None,
               per=()):
        """Vector from two quantities (poloidal and radial for B2.5,
        Cartesian R and Z for EIRENE); ops apply to both; per: the
        operations of each component before ops (densities), kept out
        of the name and ops of the result."""
        source = tuple(source) if source else None
        kind = "evector" if eirene else "vector"
        name = first + " " + second
        found = self._lookup(kind, name, ops, source, per)
        if found is not None:
            return found
        cmd = "guievect" if eirene else "guivect"
        if per:
            words = self._push(first, source, (per[0],) + tuple(ops),
                               eirene) + self._push(
                second, source, (per[1],) + tuple(ops), eirene) + [cmd]
            return self._request(kind, name, " ".join(words) + "\n", ops,
                                 source, per)
        if source and len(source) == 3 and "{" not in first + second:
            swap = "eswap" if eirene else "swap"
            words = ("'%s' '%s' %d %d %d mvframev" % ((first, second)
                                                     + source),) \
                + tuple(ops) + (swap,) + tuple(ops) + (swap, cmd)
        else:
            words = self._push(first, source, ops, eirene) + self._push(
                second, source, ops, eirene) + [cmd]
        return self._request(kind, name, " ".join(words) + "\n", ops,
                             source)

    def _trim_cache(self):
        """Drop the least recently used fields beyond CACHE_BYTES."""
        def nbytes(d):
            return sum(a.nbytes for a in vars(d).values()
                       if isinstance(a, np.ndarray))
        total = sum(nbytes(d) for d in self.cache.values())
        while total > CACHE_BYTES and len(self.cache) > 1:
            total -= nbytes(self.cache.pop(next(iter(self.cache))))

    # ------------------------------------------------------------- events
    def poll(self, budget=None):
        """Decode the waiting events; return the requests completed."""
        import time
        done = []
        t0 = time.monotonic()
        while budget is None or time.monotonic() - t0 < budget:
            try:
                event = self.backend.events.get_nowait()
            except queue.Empty:
                break
            kind = event[0]
            if kind == "message":
                req = self._message(event[1], event[2])
                if req is not None:
                    done.append(req)
            elif kind == "decoded":         # from the local engine
                req = self._handle(event[1])
                if req is not None:
                    done.append(req)
            elif kind == "console":
                self.console.append(event[1])
                if self.pending:
                    self.pending[0].console.append(event[1])
            elif kind == "error":
                self.console.append("protocol error: %s\n" % event[1])
            else:
                self.ended.add(kind)
                if kind == "exit":
                    self.exit_status = event[1]
        del self.console[:-200]
        return done

    def _message(self, op, payload):
        if self._layer is not None and op == 40:
            self._segments.append(struct.unpack_from("=4f", payload))
            return None
        if self._layer is None and op == 41 or op not in (
                1, 2, 3, 4, 5, 41, 70, 71, 72, 73, 74, 75, 77, 78, 79, 80,
                81, 82, 83):
            return None
        return self._handle(protocol.decode(op, payload))

    def _handle(self, m):
        """A decoded message; the request it completes, else None."""
        op = m.op
        if self._layer is not None and op in (40, 41):
            if op == 40:
                self._segments.append((m.xa, m.ya, m.xb, m.yb))
            else:
                pts = np.column_stack((m.x, m.y))
                self._segments.extend(np.hstack((pts[:-1], pts[1:])))
            return None
        if op in (40, 41):
            return None
        if op == OP["RUNINFO"]:
            self.info = m.fields
        elif op == OP["CATALOG"]:
            self.catalog = m.categories
        elif op == OP["GEOMETRY"]:
            self.geometry = make_geometry(m)
        elif op == OP["OVERLAY_BEGIN"]:
            name = m.fields["name"]       # m.name is the message name
            self._layer = (NAMED[m.role] + name if m.role in NAMED else
                           LAYER_ROLES.get(m.role, name))
            self._segments = []
        elif op == OP["OVERLAY_END"]:
            self.layers[self._layer] = np.asarray(self._segments,
                                                  float).reshape(-1, 4)
            self._layer = None
        elif op == OP["TRIMESH"]:
            self.trimesh = TriMesh(np.asarray(m.x, float),
                                   np.asarray(m.y, float),
                                   np.asarray(m.tri).reshape(-1, 3) - 1)
        elif op == OP["PSIMAP"]:
            psin = np.asarray(m.psin, float).reshape(m.nz, m.nr)
            self.psimap = PsiMap(np.asarray(m.r, float),
                                 np.asarray(m.z, float), psin,
                                 (m.ro, m.zo), (m.rs, m.zs))
        elif op in (OP["FIELD"], OP["VECTOR"], OP["FACEGEOM"],
                    OP["FACEFIELD"], OP["TARGETFACES"]):
            self._result = m
        elif op == OP["LEVELS"]:
            self._levels = np.asarray(m.lev, float)
        elif op == OP["MOVIEINFO"]:     # not b2tallies.nc (file 3)
            if m.file in MOVIE_FILES:
                self.movies[m.file] = MovieFile(m.file, m.path,
                                                np.asarray(m.times, float))
        elif op == OP["MOVIEVAR"] and m.file in self.movies:
            self.movies[m.file].variables.append(MovieVar(
                m.file, m.var, m.long, m.units, m.location, m.ncol, m.dim))
        elif op == OP["BYE"]:
            self.bye = True
        elif op == OP["SYNC"]:
            return self._synced(m.id)
        return None

    def _synced(self, ident):
        if not self.pending or self.pending[0].ident != ident:
            return None
        req = self.pending.pop(0)
        m, self._result = self._result, None
        levels, self._levels = self._levels, None
        if req.kind in ("field", "efield", "wfield") and m is not None \
                and m.op == OP["FIELD"]:
            req.result = make_field(req.name, m, req.ops)
            req.result.levels = levels
            req.result.source = req.source
        elif req.kind in ("vector", "evector") and m is not None \
                and m.op == OP["VECTOR"]:
            req.result = make_vector(req.name, m, req.ops)
            req.result.source = req.source
        elif req.kind == "faces" and m is not None and \
                m.op == OP["FACEGEOM"]:
            req.result = make_faces(m)
        elif req.kind == "face" and m is not None and \
                m.op == OP["FACEFIELD"]:
            req.result = make_face_field(m)
        elif req.kind == "tfaces" and m is not None and \
                m.op == OP["TARGETFACES"]:
            req.result = make_target_faces(m)
        elif req.kind == "init":
            req.result = self.geometry
            if self.geometry is not None:
                set_psin(self.geometry, self.psimap)
            if self.trimesh is None:
                self._no_eirene()
        if req.result is not None and req.kind != "init":
            self.cache[req.key] = req.result
            self._trim_cache()
        return req

    def _no_eirene(self):
        """b2plot sends the EIRENE triangles only when it has read the
        EIRENE output (fort.46: none before a run has ended once, nor in a
        run without EIRENE); without it b2plot has no EIRENE data and
        b2pl.exe stops at any EIRENE quantity (its EIRENE arrays are not
        allocated). Its EIRENE quantities are left out of the catalogue
        and the EIRENE movie file (on those triangles) out of the movie
        files."""
        self.eirene = False
        self.catalog = [c for c in self.catalog
                        if c[0] != "Eirene quantities"]
        movie = self.movies.pop(2, None)
        if movie is not None:
            self.left_out.append(
                "%s left out: b2plot read no EIRENE output (fort.46), so "
                "it has no EIRENE triangles" % os.path.basename(movie.path))
