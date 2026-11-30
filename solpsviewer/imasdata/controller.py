"""The IMAS tab of a Tab2D: the entries found, the entry read by the reader
process, the quantities both the entry and the run have (pairs: cell
fields, face fluxes, sources, wall fluxes), their profiles along the
midplanes, the targets, the separatrix around the core and a flux
surface (Profiles), the summary and divertors values (Scalars) and what
the entry holds (Entry). Entries can be of another device: nothing is
compared cell to cell, only along places both grids have."""

import html
import os

import numpy as np

from solpspy.qt import QtWidgets
from .. import catalog
from ..model import Field, split_unit
from ..tools import cellfiles
from ..timedata.marks import Marks
from . import (entries as entry_files, env, faces as ft, grids, pairs,
               scalars, surfaces)
from .client import ReaderClient
from .page import ImasPage, Item

_READER = {}                        # once per session: (cmd, env) or why
COLUMNS = ("dab2", "dmb2", "dib2", "neutrad", "ionrad")
GEOM = ""                           # the key of the faces (guifgeom)
SURFACE = "surface"
SEPARATRIX = "separatrix"
TARGETS = (grids.INNER_TARGET, grids.OUTER_TARGET)


def _number(v):
    return "—" if v is None or not np.isfinite(v) else "%.4g" % v


def _plain(text):
    from solpspy.b2plot import labels
    return labels.tex_to_plain(text)


class ImasTab:
    def __init__(self, tab):
        self.tab = tab
        self.page = ImasPage(tab.settings)
        self.client = None
        self.why, self.shown, self.run = "no run", False, None
        self.root = None
        self.backends = {}
        self.marks = Marks(tab)         # the place of the profile, glowing
        self._reset()
        page = self.page
        page.folder_asked.connect(self._folder)
        page.remote_asked.connect(self._remote)
        page.load_asked.connect(self.load)
        page.slice_changed.connect(self._slice)
        page.tab_changed.connect(self._tab_changed)
        page.profiles.chosen.connect(self._profile_chosen)
        page.along.currentIndexChanged.connect(self._along_changed)
        page.abscissa.activated.connect(self._abscissa_chosen)
        page.abscissa.currentIndexChanged.connect(lambda *_: self._profile())
        self._chosen_abscissa = False   # the user picked one: kept
        page.rho.valueChanged.connect(lambda *_: self._surface_changed())
        self._set_remote()

    def _reset(self):
        self.generation = getattr(self, "generation", 0) + 1
        self.entry = self.meta = self.content = self.grid = None
        self.inventory = self.summary = self.table = self.mapping = None
        self.eqmap = None
        self.same = False
        self.values = {}            # key -> entry values (cells or faces)
        self.fields = {}            # b2plot label -> Field of the run
        self.arrays = {}            # face array name -> FaceField ("": faces)
        self.asked = set()          # labels asked for, not delivered yet
        self.waiting = []           # (labels, function) to call when here
        self.profile_item = None
        self.sources_pending = False
        self.run_lines = self.entry_lines = None
        self.run_fs = self.entry_fs = None
        self.surfaces = {}          # (side, rho) -> Surface

    # ------------------------------------------------------------ state
    def available(self):
        ok, why = env.environment()
        if not ok:
            return False, why
        if "cmd" not in _READER:
            cmd, extra = env.reader_python()
            _READER.update(cmd=cmd, env=extra if cmd else None,
                           why=None if cmd else extra)
        if _READER["cmd"] is None:
            return False, _READER["why"]
        return True, why

    def ok(self):
        return self.client is not None

    def present(self):
        """An IMAS environment (the IMAS variables): else the tab is hidden."""
        return env.environment()[0]

    def close(self):
        if self.client is not None:
            self.client.stop()

    def set_run(self, run):
        """A run opened (or reloaded): the entries listed; the entry read
        before read again (the run's fields may have changed)."""
        self.run = run
        last = self.entry.uri if self.entry is not None else None
        self._reset()
        ok, why = self.available()
        self.why = why
        if not ok:
            self.close()
            self.client = None
            self.page.info.setText(why)
            return
        if self.client is None:
            self.client = ReaderClient(_READER["cmd"], _READER["env"],
                                       self.tab)
            self.client.request("probe", {}, self._probed)
        if self.root is None:
            self.root = entry_files.default_root()
        self._list()
        if last is not None:
            k = next((i for i in range(self.page.entries.count())
                      if self.page.entries.itemData(i).uri == last), -1)
            if k >= 0:
                self.page.entries.setCurrentIndex(k)
                self.load()
                return
        self.page.info.setText("Choose an entry and Load it")
        self._clear_views()

    def _probed(self, result, error):
        self.backends = (result or {}).get("backends", {})
        self.reader_info = result or {}
        self._set_remote()
        self._list()

    def _set_remote(self):
        on = bool(self.backends.get("uda"))
        self.page.remote.setEnabled(on)
        self.page.remote.setToolTip(
            "An entry on a server: an IMAS URI read through the UDA backend"
            " (imas://host:port/uda?path=...&backend=...)" if on else
            "Entries on a server are read through the UDA backend of "
            "IMAS-Core, which the IMAS found here does not have")

    def _list(self):
        path, where = self.root
        found = entry_files.own_entry(self.run.rundir) if self.run else []
        found += entry_files.scan(path)
        backends = self.backends
        combo = self.page.entries
        keep = combo.currentData().uri if combo.currentData() else None
        combo.blockSignals(True)
        combo.clear()
        for e in found:
            combo.addItem(e.text, e)
            k = combo.count() - 1
            if backends and not backends.get(e.backend, True):
                combo.model().item(k).setEnabled(False)
                combo.setItemData(k, "The IMAS found (its Python and "
                                  "imas_core) has no %s backend" %
                                  e.backend.upper(), 3)
            else:
                combo.setItemData(k, e.uri, 3)
        if keep:
            k = next((i for i in range(combo.count())
                      if combo.itemData(i).uri == keep), 0)
            combo.setCurrentIndex(k)
        combo.blockSignals(False)
        text = "%s (%s)" % (path, "IMASDIR" if where == "IMASDIR" else
                            where)
        self.page.root.setText(text if found else text + ": no entries")
        self.page.load.setEnabled(combo.count() > 0)

    def _folder(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self.page, "Folder of IMAS entries, or one entry",
            self.root[0] if self.root else os.path.expanduser("~"))
        if not path:
            return
        if entry_files.backends(path):
            combo = self.page.entries
            for be in entry_files.backends(path):
                e = entry_files.entry(path, be)
                combo.addItem(e.text, e)
                combo.setItemData(combo.count() - 1, e.uri, 3)
            combo.setCurrentIndex(combo.count() - 1)
            self.page.load.setEnabled(True)
            return
        self.root = (path, "chosen")
        self._list()

    def _remote(self, uri=None):
        if uri is None:
            uri, ok = QtWidgets.QInputDialog.getText(
                self.page, "Entry on a server", "IMAS URI (UDA backend)",
                text="imas://host:port/uda?path=/path/of/entry&backend=hdf5")
            if not ok or not uri.strip():
                return
        e = entry_files.remote(uri.strip())
        combo = self.page.entries
        combo.addItem(e.text, e)
        combo.setItemData(combo.count() - 1, e.uri, 3)
        combo.setCurrentIndex(combo.count() - 1)
        self.page.load.setEnabled(True)

    def set_shown(self, on):
        self.shown = on
        self.marks.set_shown(on)
        if on:
            self.page.fit()
            self.redraw()

    def apply_theme(self):
        self.page.apply_theme()
        if self.profile_item is not None:
            self._profile()

    # ------------------------------------------------------------ loading
    def load(self):
        e = self.page.entries.currentData()
        if e is None or self.client is None:
            return
        self._reset()
        self.entry = e
        self._clear_views()
        self.page.info.setText("Reading %s…" % e.text)
        self.tab.status.emit("Reading the IMAS entry %s…" % e.uri)
        self._ask("open", {"uri": e.uri}, self._opened)

    def _ask(self, cmd, args, then):
        """A request to the reader whose reply is dropped when another
        entry (or run) was loaded since."""
        gen = self.generation

        def reply(result, error):
            if gen == self.generation:
                then(result, error)
        self.client.request(cmd, args, reply)

    def _fail(self, what, error):
        self.page.info.setText("%s: %s" % (what, error))
        self.page.info.setToolTip(error)
        self.tab.status.emit("IMAS: %s: %s" % (what, error))

    def _opened(self, meta, error):
        if error:
            return self._fail("Cannot open the entry", error)
        self.meta = meta

        def first(*names):
            return next((n for n in names if n in meta), None)
        self.ids = first("edge_profiles", "plasma_profiles")
        self.transport_ids = first("edge_transport", "plasma_transport")
        self.sources_ids = first("edge_sources", "plasma_sources")
        if self.ids is None:
            self._entry_text()
            return self._fail("No plasma profiles", "the entry has no "
                              "edge_profiles (or plasma_profiles) IDS")
        times = meta[self.ids].get("times", np.zeros(0))
        self.page.set_slices(list(np.asarray(times, float)))
        self._read_slice()

    def _slice(self):
        if self.meta is not None:
            self._read_slice()

    def _args(self, extra=None):
        out = {"ids": self.ids, "slice": self.page.slice(),
               "transport": self.transport_ids,
               "sources": self.sources_ids}
        out.update(extra or {})
        return out

    def _read_slice(self):
        self.values, self.surfaces = {}, {}
        self._ask("content", self._args(), self._content)

    def _content(self, content, error):
        if error:
            return self._fail("Cannot read the fields", error)
        self.content = content
        self._ask("inventory", self._args(
            {"parts": ["transport", "wall"]}), self._inventory)

    def _inventory(self, inv, error):
        self.inventory = inv if error is None else {}
        self._ask("grid", self._args(), self._grid)

    def _grid(self, grid, error):
        if error:
            return self._fail("Cannot read the grid", error)
        self.grid = grids.EntryGrid(grid)
        self._ask("summary", self._args(
            {"have": [n for n in ("summary",) if n in self.meta]}),
            self._summary)

    def _summary(self, summary, error):
        self.summary = summary or {}
        if "equilibrium" in self.meta:
            self._ask("equilibrium", self._args(),
                                self._equilibrium)
        else:
            self._equilibrium(None, None)

    def _equilibrium(self, eq, error):
        self.eqmap = surfaces.EntryMap(eq) if eq else None
        need = set(COLUMNS) | set(scalars.LABELS) | {"pit"}
        self._need(need, lambda: self._need_faces(
            [GEOM] + list(scalars.FACES), self._build))

    # ---------------------------------------------------------- run side
    def _known(self):
        """The cell quantities of the run's b2pl.exe (its catalogue)."""
        return {n.strip() for n, _, _ in dict(self.run.catalog).get(
            "Matrix quantities", [])}

    def _faces_ok(self):
        return self.run is not None and self.run.has("guiface") and \
            self.run.has("guifgeom")

    def _need(self, labels, then):
        """Call then() once the run's fields of labels are here (asked from
        b2plot through the Tab2D, role imas)."""
        known = self._known()
        for lab in labels:
            if lab not in known and lab not in self.fields:
                self.fields[lab] = None     # not in this b2plot
        missing = {lab for lab in labels if lab not in self.fields}
        if not missing:
            then()
            return
        self.waiting.append((("cells", frozenset(labels)), then))
        for lab in missing - self.asked:
            self.asked.add(lab)
            q = catalog.Quantity(lab, lab, "IMAS", "matrix")
            self.tab.request.emit(("imas", q, (), None))

    def _need_faces(self, names, then):
        """Call then() once the run's face arrays (and the faces: GEOM) are
        here; none asked from a b2pl.exe without guiface."""
        if not self._faces_ok():
            for n in names:
                self.arrays.setdefault(n, None)
            then()
            return
        missing = {n for n in names if n not in self.arrays}
        if not missing:
            then()
            return
        self.waiting.append((("faces", frozenset(names)), then))
        for n in missing:
            if ("faces", n) in self.asked:
                continue
            self.asked.add(("faces", n))
            q = catalog.Quantity(n, n or "faces", "IMAS", "faces")
            self.tab.request.emit(("imas", q, (), None))

    def delivered(self, q, data):
        if q.source == "faces":
            self.asked.discard(("faces", q.name))
            self.arrays[q.name] = data
        else:
            self.asked.discard(q.name)
            self.fields[q.name] = data  # None: b2plot has no such field
        ready = []
        for w in self.waiting:
            (kind, names), _ = w
            store = self.arrays if kind == "faces" else self.fields
            if all(n in store for n in names):
                ready.append(w)
        self.waiting = [w for w in self.waiting if w not in ready]
        for _, then in ready:
            then()

    def _run_values(self, pair):
        """The run's values of a pair (per run cell, or per run face for
        face pairs), or None."""
        if isinstance(pair, pairs.FacePair):
            return self._run_face_values(pair)
        total = None
        for lab, col, factor in pair.run:
            f = self.fields.get(lab)
            if f is None:
                return None
            a = np.asarray(f.values, float)
            if col == "sum":
                v = a.sum(0)
            elif col >= a.shape[0]:
                return None
            else:
                v = a[col]
            total = factor * v if total is None else total + factor * v
        if pair.per_volume:
            vol = self.fields.get("vol")
            if vol is None:
                return None
            total = total / np.where(vol.values[0] != 0, vol.values[0],
                                     np.nan)
        if pair.ratio:
            f = self.fields.get(pair.ratio[0])
            if f is None:
                return None
            den = np.asarray(f.values[pair.ratio[1]], float)
            total = total / np.where(den != 0, den, np.nan)
        return total

    def _run_face_values(self, pair):
        faces = self.arrays.get(GEOM)
        if faces is None:
            return None
        if pair.electrons:
            fna, fch = self.arrays.get("fna"), self.arrays.get("fch")
            if fna is None or fch is None:
                return None
            charges = [pairs.charge(s) for s in self.species()]
            total = ft.electron_flux(fna.values, fch.values[0], charges)
        else:
            parts = []
            for name, col, factor in pair.arrays:
                f = self.arrays.get(name)
                if f is None or col >= f.values.shape[0]:
                    return None
                parts.append(factor * f.values[col])
            total = sum(parts)
        if pair.how == "outward":
            return ft.run_outward(faces, [total])
        return ft.run_density(faces, [total], pair.comp)

    def species(self):
        return self.run.info.get("species", []) if self.run else []

    # -------------------------------------------------------------- build
    def _build(self):
        run = self.run
        columns = {lab: [c.strip() for c in self.fields[lab].columns]
                   for lab in COLUMNS if self.fields.get(lab) is not None}
        self.table = pairs.build(self.content, self.species(), columns)
        pairs.build_fluxes(self.table, self.inventory, self.species(),
                           self.arrays.get(GEOM) is not None,
                           getattr(run, "eirene", True))
        known = self._known()
        keep = []
        for p in self.table.pairs:      # b2plot quantities of this b2pl.exe
            lost = sorted(lab for lab in p.labels if lab not in known)
            if lost:
                self.table.missing.append((p.description, "the b2pl.exe of "
                                           "the run has no %s" %
                                           ", ".join(lost)))
            else:
                keep.append(p)
        self.table.pairs = keep
        g = run.geometry
        self.same = grids.same_grid(self.grid, g)
        self.mapping = grids.identity(self.grid, g) if self.same else \
            grids.sampler(self.grid, g)
        self.run_lines = {"outer": grids.run_midplane(run, True),
                          "inner": grids.run_midplane(run, False)}
        targets = grids.run_targets(run)
        self.run_lines.update(targets)
        self.entry_lines = {"outer": grids.entry_midplane(self.grid, True),
                            "inner": grids.entry_midplane(self.grid,
                                                          False)}
        for sub, line in grids.entry_targets(self.grid, targets).items():
            self.entry_lines[sub] = line
        faces = self.arrays.get(GEOM)
        self.run_fs = ft.run_faces(run, faces) if faces is not None else None
        self.entry_fs = ft.entry_faces(self.grid)
        self._fill_along()
        self._info()
        self._entry_text()
        self._scalars()
        self.page.fit()
        self.redraw()
        self.tab.status.emit("IMAS entry read: %d quantities compared" %
                             len(self.table.pairs))
        if self.sources_ids:            # the sources after the rest: slow
            self.sources_pending = True
            self.page.profiles.tree.setToolTip(
                "The sources of the entry are being read")
            self._ask("inventory", self._args(
                {"parts": ["sources"], "kinds": sorted(pairs.SOURCES)}),
                self._sources)

    def _sources(self, inv, error):
        """The source pairs, added to the Profiles when read (the current
        quantity kept)."""
        self.sources_pending = False
        self.page.profiles.tree.setToolTip("")
        if error or not inv or self.table is None:
            return
        self.inventory = dict(self.inventory or {}, sources=inv["sources"])
        extra = pairs.Table()
        pairs.build_fluxes(extra, {"sources": inv["sources"]},
                           self.species(), self.arrays.get(GEOM) is not None,
                           getattr(self.run, "eirene", True))
        known = self._known()
        for p in extra.pairs:
            lost = sorted(lab for lab in p.labels if lab not in known)
            if lost:
                extra.missing.append((p.description, "the b2pl.exe of the "
                                      "run has no %s" % ", ".join(lost)))
            else:
                self.table.pairs.append(p)
        self.table.missing.extend(extra.missing)
        self._fill_table()
        self._entry_text()
        self.tab.status.emit("IMAS entry: %d quantities compared, the "
                             "sources too" % len(self.table.pairs))

    def _info(self):
        e, m = self.entry, self.meta.get(self.ids, {})
        covered = int((self.mapping >= 0).sum())
        grid = "same grid as the run" if self.same else \
            "another grid (%d cells), covering %d of the run's %d cells%s" \
            % (self.grid.size, covered, len(self.mapping),
               "" if covered else " (another device?)")
        text = "%s; DD %s; %s %s; %s" % (
            e.backend.upper() if e.backend != "mdsplus" else "MDSplus",
            m.get("dd", "?"), m.get("code", ""), m.get("version", ""), grid)
        self.page.info.setText(text)
        self.page.info.setToolTip(e.uri + "\n" + text)

    def _clear_views(self):
        self.page.profiles.set_items([], always=pairs.GROUPS[:4])
        self.profile_item = None
        self.page.no_entry()
        self.page.set_rows([])
        self.page.text.setHtml("")

    # ------------------------------------------------------------ Scalars
    def _scalars(self):
        sm = self.summary or {}
        run = self.run
        species = self.species()
        rows, notes, only = [], [], []
        fs = self.run_fs
        q = scalars.cell_quantities(self.fields, species)
        core = scalars.core_faces(fs, run.geometry.region) if fs else None
        names = [("t_e", "Electron temperature (eV)"),
                 ("n_e", "Electron density (m^-3)"),
                 ("t_i_average", "Ion temperature (eV)"),
                 ("zeff", "Effective charge Zeff"),
                 ("n_i_total", "Ion density (m^-3)")]

        def block(title, entry, values):
            out = []
            for k, text in names:
                if entry.get(k) is not None:
                    out.append((text, entry.get(k), values.get(k)))
            for el, v in sorted(entry.get("n_i", {}).items()):
                out.append(("%s density (m^-3)" % el.replace("_", " ")
                            .capitalize(), v, values.get("n_i/" + el)))
            if out:
                rows.append(title)
                for text, e, r in out:
                    rows.append((text, _number(e), _number(r)))
        pair = scalars.separatrix_pair(self.run_lines.get("outer"), fs,
                                       core) if fs else None
        if fs is None:
            pair = grids.separatrix_cells(self.run_lines.get("outer"))
        block("Separatrix at the outer midplane",
              sm.get("separatrix", {}), scalars.separatrix(q, pair))
        run_keys = sorted((k for k in self.run_lines if
                           str(k).startswith("target: ")),
                          key=lambda k: int(k.split(": ")[1]))
        targets = sm.get("targets", [])
        same_count = len(targets) == len(run_keys)
        if targets and not same_count:
            notes.append("The entry has %d targets, the run %d: target "
                         "values of the entry only." % (len(targets),
                                                        len(run_keys)))
        for i, tg in enumerate(targets):
            line = self.run_lines.get(run_keys[i]) if same_count else None
            name = "%s (%s)" % (line.name, tg["name"]) if line else \
                "Target %s" % tg["name"]
            block(name, tg, scalars.target(self.fields, species,
                                           line.strike) if line else {})
            if tg.get("flux_expansion") is not None:
                only.append(("%s: flux expansion" % name,
                              tg["flux_expansion"]))
        k = 0
        for d in sm.get("divertors", []):
            for tg in d.get("targets", []):
                key = run_keys[k] if k < len(run_keys) and \
                    len(run_keys) == sum(len(x.get("targets", []))
                                         for x in sm["divertors"]) else None
                k += 1
                values = {}
                if key is not None and fs is not None:
                    frows = ft.match_segments(fs, run.layers.get(key))
                    values = scalars.divertor(self.arrays, self.arrays.get(
                        GEOM), fs, frows[frows >= 0], self.fields, species)
                title = "Power onto the %s (%s)" % (
                    tg["name"].lower(), d.get("name", ""))
                out = []
                for key2, text in (("power_convected", "Convected (W)"),
                                   ("power_recombination_plasma",
                                    "Recombination of the plasma (W)"),
                                   ("power_currents", "Currents (W)"),
                                   ("current_incident", "Current (A)")):
                    if tg.get(key2) is not None:
                        out.append((text, tg[key2], values.get(key2)))
                for key2, text in (("power_conducted", "conducted (W)"),
                                   ("power_neutrals", "neutrals (W)"),
                                   ("power_recombination_neutrals",
                                    "recombination of the neutrals (W)"),
                                   ("power_radiated", "radiated (W)"),
                                   ("power_incident", "incident (W)"),
                                   ("power_flux_peak",
                                    "peak power flux (W m^-2)"),
                                   ("wetted_area", "wetted area (m^2)")):
                    if tg.get(key2) is not None:
                        only.append(("%s %s: %s" % (tg["name"],
                                                    d.get("name", ""), text),
                                     tg[key2]))
                if out:
                    rows.append(title)
                    rows.extend((t, _number(e), _number(r))
                                for t, e, r in out)
        gl = sm.get("global", {})
        nci = run.info.get("nCi")
        out = []
        if gl.get("power_radiated_outside_lcfs") is not None:
            out.append(("Outside the separatrix (W)",
                        gl["power_radiated_outside_lcfs"],
                        scalars.radiated(self.fields, run.geometry, nci,
                                         True) if nci else None))
        if gl.get("sol_power_radiated") is not None:
            out.append(("In the scrape-off layer (W)",
                        gl["sol_power_radiated"],
                        scalars.radiated(self.fields, run.geometry, nci,
                                         False) if nci else None))
        if out:
            rows.append("Radiated power")
            rows.extend((t, _number(e), _number(r)) for t, e, r in out)
        if gl.get("power_loss") is not None:
            only.append(("Power through the separatrix (W)",
                         gl["power_loss"]))
        for key2, v in sorted(sm.get("wall", {}).items()):
            if v is not None:
                only.append(("Wall: %s" % key2.replace("_", " "), v))
        if only:
            rows.append("Entry only (no run value computed as the "
                        "entry's)")
            rows.extend((t, _number(v), "—") for t, v in only)
        notes.append("Run values as B2.5 computes its summary: the two "
                     "cells of the separatrix face at the outer midplane, "
                     "the vertex of the strike point, "
                     "the power through the target faces. The run's "
                     "sources and radiation are those b2plot reads "
                     "(b2fplasma: the start of the last time step); the "
                     "entry's are recomputed from the final state: on a "
                     "run that has not converged they differ.")
        if fs is None:
            notes.append("The b2pl.exe of the run sends no face arrays "
                         "(guiface): no values on faces; rebuild it "
                         "(gmake b25eirene).")
        self.page.set_rows(rows, " ".join(notes))

    # ------------------------------------------------------- entry values
    def _entry_values(self, pair, then):
        """then(values) once the entry's values of pair are read: per
        entry cell (cell pairs) or per entry face (face pairs, NaN where
        the entry has none)."""
        if pair.key in self.values:
            then(self.values[pair.key])
            return
        if isinstance(pair, pairs.FacePair):
            subs = [grids.OUTER_TARGET, grids.INNER_TARGET] if \
                pair.kind == "wall" else [self._face_subset(pair)]
            reqs = [dict(pair.entry, subset=s) for s in subs]
        else:
            reqs = [args for args in pair.entry]
        parts, done = [None] * len(reqs), [0]

        def got(k):
            def cb(result, error):
                parts[k] = result if error is None else None
                done[0] += 1
                if done[0] < len(parts):
                    return
                self._entry_done(pair, reqs, parts, error, then)
            return cb
        for k, args in enumerate(reqs):
            if "root" in args:
                self._ask("values", self._args(args), got(k))
            else:
                self._ask("cells", self._args(args), got(k))

    def _face_subset(self, pair):
        """The face subset the transport fluxes are read on: all faces,
        else the x- or y-aligned ones."""
        return 2 if 2 in self.grid.subsets else min(
            s for s in (3, 4) if s in self.grid.subsets)

    def _entry_done(self, pair, reqs, parts, error, then):
        if isinstance(pair, pairs.FacePair):
            out = np.full(len(self.grid.face_nodes), np.nan)
            for args, v in zip(reqs, parts):
                objs = self.grid.subsets.get(args["subset"])
                if v is None or objs is None or len(objs) != len(v):
                    continue
                out[objs - 1] = v
            if not np.isfinite(out).any():
                out = None
        elif any(p is None for p in parts):
            out = None
        else:
            out = np.sum([np.asarray(p, float) for p in parts], 0)
        self.values[pair.key] = out
        if out is None:
            self._fail("Cannot read %s" % pair.description,
                       error or "no values")
            return
        then(out)

    # ----------------------------------------------------------- Profiles
    def _tab_changed(self):
        if self.page.tab() == "Profiles" and self.profile_item is not None:
            self._profile()

    def _places(self):
        """Every place of both the entry and the run: (text, key) for the
        Along menu."""
        out = []
        for key, text in (("outer", "Outer midplane"),
                          ("inner", "Inner midplane")):
            if self.run_lines.get(key) is not None and \
                    self.entry_lines.get(key) is not None:
                out.append((text, (key, key)))
        for sub in TARGETS:
            line = self.entry_lines.get(sub)
            if line is None:
                continue
            run_key = line.match
            if run_key is None:         # another device: by name
                want = "inner" if sub == grids.INNER_TARGET else "outer"
                run_key = next((k for k, ln in self.run_lines.items()
                                if str(k).startswith("target: ") and
                                want in ln.name.lower()), None)
            if run_key is not None:
                out.append((self.run_lines[run_key].name, (sub, run_key)))
        if any(isinstance(p, pairs.FacePair) and p.comp == 1 and
               p.kind == "faces" for p in self.table.pairs):
            out.append(("Separatrix around the core",
                        (SEPARATRIX, SEPARATRIX)))
        if self.eqmap is not None and self.run.psimap is not None:
            out.append(("Flux surface", (SURFACE, SURFACE)))
        return out

    @staticmethod
    def _at(pair, place):
        """Whether the pair has a profile at the place (Along key[0])."""
        kind = "cells"
        if isinstance(pair, pairs.FacePair):
            kind = "wall" if pair.kind == "wall" else (
                "radial" if pair.comp == 1 else "poloidal")
        if place in ("outer", "inner"):
            return kind in ("cells", "poloidal", "radial")
        if place in TARGETS:
            return kind in ("cells", "poloidal", "wall")
        if place == SEPARATRIX:
            return kind == "radial"
        return place == SURFACE and kind == "cells"

    def _fill_along(self):
        """The places, none chosen: the table greyed out until one is."""
        combo = self.page.along
        combo.blockSignals(True)
        combo.clear()
        combo.setPlaceholderText("Choose a place")  # not an item
        for text, key in self._places():
            combo.addItem(text, key)
        combo.setCurrentIndex(-1)
        combo.setEnabled(True)
        combo.setToolTip(self.page.along_tip)
        combo.blockSignals(False)
        self._fill_abscissa()
        self._fill_table()

    def _fill_table(self):
        """The quantities with a profile at the place chosen (none without
        a place: every group greyed out), the one chosen kept if it has
        one there."""
        part = self.page.profiles
        where = self.page.along.currentData()
        groups = list(pairs.GROUPS[:4]) + [
            g for g in dict.fromkeys(p.group for p in self.table.pairs)
            if g not in pairs.GROUPS[:4]] if self.table else \
            list(pairs.GROUPS[:4])
        items = [Item(p) for p in self.table.pairs
                 if self._at(p, where[0])] if self.table and where else []
        old = self.profile_item
        part.set_items(items, keep=True, always=groups)
        self.profile_item = None
        if where is None and self.table is not None:
            part.show_plot(False, "Choose a place in Along: its quantities "
                           "become active")
        same = None
        if old is not None:
            same = next((q for q in items if q.pair.key == old.pair.key),
                        None)
            if same is not None:
                part.select(same)
                self._profile_chosen(same)
        if same is None:
            self.redraw()               # nothing chosen: no field drawn

    def _profile_chosen(self, item):
        self.profile_item = item
        if item is None:
            return
        pair = item.pair
        if isinstance(pair, pairs.FacePair):
            self._need_faces([GEOM] + sorted(pair.faces), lambda:
                             self._entry_values(pair,
                                                lambda v: self._profile()))
        else:
            self._need(pair.labels, lambda: self._entry_values(
                pair, lambda v: self._profile()))

    def _rho_ok(self):
        return self.eqmap is not None and self.run is not None and \
            self.run.psimap is not None

    def _fill_abscissa(self):
        where = self.page.along.currentData()
        combo = self.page.abscissa
        keep = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        combo.setEnabled(where is not None)
        combo.setToolTip(self.page.abscissa_tip if where is not None else
                         "Choose a place in Along first")
        combo.setPlaceholderText("Choose a place first")
        if where is None:
            pass
        elif where[0] == SURFACE:
            combo.addItem("Normalised poloidal length", "poloidal")
            if self._pitch_ok():
                combo.addItem("Normalised parallel length", "parallel")
        elif where[0] == SEPARATRIX:
            combo.addItem("Normalised poloidal length from the X-point",
                          "poloidal")
        else:                           # rho_p first where both know it
            target = str(where[1]).startswith("target: ")
            if self._rho_ok():
                combo.addItem("rho_p", "rho")
            combo.addItem("Distance from the strike point (m)" if target
                          else "Distance from the separatrix (m)",
                          "distance")
        k = combo.findData(keep) if self._chosen_abscissa else -1
        combo.setCurrentIndex(max(k, 0) if combo.count() else -1)
        combo.blockSignals(False)
        self.page.show_rho(where is not None and where[0] == SURFACE)

    def _abscissa_chosen(self, *_):
        self._chosen_abscissa = True

    def _pitch_ok(self):
        return self.eqmap is not None and self.eqmap.b0r0 is not None and \
            self.fields.get("pit") is not None

    def _along_changed(self, *_):
        self._fill_abscissa()
        self._fill_table()

    def _surface_changed(self):
        where = self.page.along.currentData()
        if where is not None and where[0] == SURFACE:
            self._profile()

    def _lines(self, pair, where):
        """(entry points, run points) of a place: each (x, values getter
        input) as FaceLine / cell Line / Surface; None where not known."""
        place = where[0]
        is_face = isinstance(pair, pairs.FacePair)
        if place == SURFACE:
            return self._surface("entry"), self._surface("run")
        if place == SEPARATRIX:
            return self._separatrix("entry"), self._separatrix("run")
        el, rl = self.entry_lines.get(where[0]), self.run_lines.get(where[1])
        if not is_face:
            return el, rl
        if el is None or rl is None or self.run_fs is None:
            return None, None
        if place in TARGETS:
            erows = np.asarray(self.grid.subsets.get(place, []), int) - 1
            rrows = ft.match_segments(self.run_fs, self.run.layers.get(
                where[1], np.zeros((0, 4))))
            sp_e, sp_r = np.asarray(el.where, float), \
                np.asarray(rl.where, float)
            dir_e = getattr(el, "direction", None)
            if dir_e is None:
                dir_e = rl.direction
            return (ft.target_line(self.entry_fs, erows, sp_e, dir_e,
                                   el.name),
                    ft.target_line(self.run_fs, rrows, sp_r, rl.direction,
                                   rl.name))
        outer = where[0] == "outer"
        k = 1 if pair.comp == 1 else 0
        ee = ft.midplane_lines(self.entry_fs, el, outer, el.where[0])
        rr = ft.midplane_lines(self.run_fs, rl, outer, rl.where[0])
        if pair.kind == "wall":
            return None, None
        return (ee[0] if k else ee[1]), (rr[0] if k else rr[1])

    def _separatrix(self, side):
        if side == "entry":
            eg, fs = self.grid, self.entry_fs
            core = set((eg.subsets.get(grids.CORE, np.zeros(0, int)) -
                        1).tolist())
            rows = [f - 1 for f in eg.subsets.get(16, []) if
                    (fs.cells[f - 1] >= 0).all() and
                    ((fs.cells[f - 1][0] in core) ^
                     (fs.cells[f - 1][1] in core))]
            xs = eg.subsets.get(6)
            xp = eg.nodes[xs[0] - 1] if xs is not None and len(xs) else None
        else:
            fs = self.run_fs
            if fs is None:
                return None
            rows = scalars.core_faces(fs, self.run.geometry.region)
            xp = self.run.geometry.xpoints[0] if len(
                self.run.geometry.xpoints) else None
        return ft.separatrix_line(fs, rows, xp)

    def _surface(self, side):
        rho = round(float(self.page.rho.value()), 4)
        key = (side, rho)
        if key in self.surfaces:
            return self.surfaces[key]
        level = rho ** 2
        if side == "entry":
            m = self.eqmap
            lines = surfaces.contour(m.r, m.z, m.psin, level)
            finder = grids.entry_finder(self.grid)
            sp = self.grid.subsets.get(grids.INNER_STRIKE)
            start = self.grid.nodes[sp[0] - 1] if sp is not None and \
                len(sp) else None
            xs = self.grid.subsets.get(6)
            xp = self.grid.nodes[xs[0] - 1] if xs is not None and len(xs) \
                else None
            pitch = (lambda pts, cells: m.pitch(pts[:, 0], pts[:, 1])) \
                if m.b0r0 is not None else None
        else:
            p = self.run.psimap
            g = self.run.geometry
            lines = surfaces.contour(p.r, p.z, p.psin, level)
            tf = g.finder

            def finder(r, z):
                t = np.asarray(tf(r, z))
                return np.where(t >= 0, g.tri_cell[np.maximum(t, 0)], -1)
            inner = next((ln for k, ln in self.run_lines.items()
                          if str(k).startswith("target: ") and
                          "inner" in ln.name.lower()), None)
            start = inner.where if inner is not None else None
            xp = g.xpoints[0] if len(g.xpoints) else None
            pit = self.fields.get("pit")
            pitch = (lambda pts, cells: np.asarray(pit.values[0],
                                                   float)[cells]) \
                if pit is not None else None
        step = 0.002 * float(np.ptp(self.run.geometry.vx, axis=0).max())
        s = surfaces.surface(lines, finder, start, xp, pitch, step)
        self.surfaces[key] = s
        return s

    def _profile(self):
        item, part = self.profile_item, self.page.profiles
        where = self.page.along.currentData()
        if item is None or where is None:
            if item is not None:
                part.show_plot(False, "No place where both have %s" %
                               item.text)
            return
        pair = item.pair
        ev, rv = self.values.get(pair.key), self._run_values(pair)
        if ev is None or rv is None:
            part.show_plot(False, "No values of %s" % item.text)
            return
        el, rl = self._lines(pair, where)
        if el is None or rl is None:
            part.show_plot(False, "No profile of %s here" % item.text)
            return
        mode = self.page.abscissa.currentData() or "distance"
        xe, ye = self._xy(el, ev, mode, "entry", pair)
        xr, yr = self._xy(rl, rv, mode, "run", pair)
        if xe is None or xr is None:
            part.show_plot(False, "No profile of %s here" % item.text)
            return
        oe, orr = np.argsort(xe), np.argsort(xr)
        xe, ye, xr, yr = xe[oe], ye[oe], xr[orr], yr[orr]
        name, unit = split_unit(pair.description)
        xlabel = self.page.abscissa.currentText()
        place = self.page.along.currentText()
        if where[0] == SURFACE:
            place = "flux surface rho_p = %.3f" % self.page.rho.value()
        line0 = 1.0 if mode == "rho" else None if mode in (
            "poloidal", "parallel") else 0.0

        def draw(ax, options):
            ax.plot(xe, ye, "o-", ms=3, label="Entry")
            ax.plot(xr, yr, "s--", ms=3, label="Run")
            if line0 is not None:
                ax.axvline(line0, color="0.6", lw=0.8)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("%s (%s)" % (_plain(name), _plain(unit)) if unit
                          else _plain(name))
            ax.set_title("%s, %s" % (_plain(name), place.lower()))
            ax.legend()
            options.apply(ax)
        rows = [("entry", float(x), float(y)) for x, y in zip(xe, ye)] + \
            [("run", float(x), float(y)) for x, y in zip(xr, yr)]
        part.view.set_figure(draw, ("source", xlabel, item.text), rows,
                             name=pair.key.replace("/", "_"))
        part.show_plot(True, "%s along the %s" % (item.text, place.lower()))
        self.redraw()                   # the run's field, the place

    def _xy(self, line, values, mode, side, pair):
        """Abscissa and values of a place line on one side."""
        v = np.asarray(values, float)
        if isinstance(line, surfaces.Surface):
            x = line.parallel if mode == "parallel" else line.poloidal
            if x is None:
                return None, None
            y = v[line.cells]
            return x, y
        if isinstance(line, ft.FaceLine):
            y = ft.values_on(line, v)
            if mode == "rho":
                if side == "entry":
                    mids = np.array([self.entry_fs.mid[f].mean(0)
                                     for f in line.faces])
                    p = self.eqmap.values(mids[:, 0], mids[:, 1])
                else:
                    mids = np.array([self.run_fs.mid[f].mean(0)
                                     for f in line.faces])
                    p = self.run.psimap.values(mids[:, 0], mids[:, 1])
                return surfaces.rhop(p), y
            return line.x, y
        y = v[line.cells]
        if mode == "rho":
            # psi_N of each side's map at the cell centres
            if side == "entry":
                c = self.grid.centres[line.cells]
                p = self.eqmap.values(c[:, 0], c[:, 1])
            else:
                c = self.run.geometry.centres[line.cells]
                p = self.run.psimap.values(c[:, 0], c[:, 1])
            return surfaces.rhop(p), y
        return line.x, y

    # -------------------------------------------------------------- plot
    def redraw(self):
        if self.shown:
            self.tab.redraw()

    def draw(self):
        """The plot of the page (Tab2D._redraw on the IMAS tab): the run's
        field of the profile chosen, its place glowing."""
        tab = self.tab
        field = self._run_field()
        if field is None:
            self.marks.clear()
            tab._show_empty()
            tab.canvas.draw_idle()
            return
        field, unit, title = field
        from dataclasses import replace
        style = replace(tab.quantity.style(), column=0)
        try:
            tab.plot.show(field, style, unit, None)
        except Exception as err:
            tab.status.emit("Cannot draw %s: %s" % (title, err))
            return
        tab.plot.set_labels(tab.quantity.labels_box.style(), title,
                            tab.label_values())
        if tab.plot.mappable is not None:
            norm = tab.plot.mappable.norm
            tab.quantity.set_range(norm.vmin, norm.vmax)
        place = self._place_points()
        if place is None:
            self.marks.clear()
        else:
            self.marks.show(place=("line", place[0]), label=place[1])
        tab.canvas.draw_idle()

    def _run_field(self):
        """(Field, unit, title) of the run's values of the profile chosen
        on its cells (fluxes: the mean of the faces of each cell where the
        component has an area; wall fluxes: of its faces on the wall), or
        None."""
        item = self.profile_item
        if item is None or self.run is None:
            return None
        pair = item.pair
        v = self._run_values(pair)
        if v is None:
            return None
        name, unit = split_unit(pair.description)
        title = "%s, run" % _plain(name)
        if isinstance(pair, pairs.FacePair):
            fs, faces = self.run_fs, self.arrays.get(GEOM)
            if fs is None or faces is None:
                return None
            if pair.kind == "wall":
                ok = (fs.cells < 0).any(1)
            else:
                ok = faces.qalf[:, pair.comp] != 0
            ok &= np.isfinite(v)
            total = np.zeros(len(self.run.geometry.cells))
            count = np.zeros_like(total)
            for k in (0, 1):
                c = fs.cells[:, k]
                use = ok & (c >= 0)
                np.add.at(total, c[use], v[use])
                np.add.at(count, c[use], 1.0)
            v = np.where(count > 0, total / np.where(count > 0, count, 1),
                         np.nan)
            title += " (mean over the faces of each cell)"
        return (Field(pair.key, pair.description, "cells", [""],
                      np.asarray(v, float)[None, :]), unit, title)

    def _place_points(self):
        """(points (n, 2), name) of the run's place of the profile shown:
        the cells or faces along it, or the flux surface."""
        item, where = self.profile_item, self.page.along.currentData()
        if item is None or where is None:
            return None
        if where[0] in TARGETS:         # the target itself: its faces
            line = self.run_lines.get(where[1])
            seg = np.asarray(self.run.layers.get(where[1], np.zeros(
                (0, 4))), float).reshape(-1, 4)
            if line is None or not len(seg):
                return None
            d = np.asarray(line.direction, float)
            s0 = np.asarray(line.where, float)
            ends = np.vstack([seg[:, :2], seg[:, 2:]])
            x = (ends - s0) @ d
            k = np.argsort(x)
            pts = ends[k]
            keep = np.concatenate(([True], np.hypot(*np.diff(
                pts, axis=0).T) > 1e-9))
            return pts[keep], self.page.along.currentText()
        _, rl = self._lines(item.pair, where)
        if rl is None:
            return None
        if isinstance(rl, surfaces.Surface):
            pts = rl.points
        elif where[0] in ("outer", "inner"):   # the line rzomp, rzimp
            k = np.argsort(rl.x)
            c = np.asarray(self.run.geometry.centres)[rl.cells[k]] if \
                not isinstance(rl, ft.FaceLine) else np.array(
                    [self.run_fs.mid[rl.faces[i]].mean(0) for i in k])
            seg = cellfiles.midplane_points(self.run.rundir).get(where[0])
            if seg is not None:
                p0, p1 = (np.asarray(p, float) for p in seg)
                u = (p1 - p0) / (np.hypot(*(p1 - p0)) or 1.0)
                c = p0 + np.outer((c - p0) @ u, u)
            pts = c
        elif isinstance(rl, ft.FaceLine):
            k = np.argsort(rl.x)
            pts = np.array([self.run_fs.mid[rl.faces[i]].mean(0)
                            for i in k])
        else:
            k = np.argsort(rl.x)
            pts = np.asarray(self.run.geometry.centres)[rl.cells[k]]
        name = self.page.along.currentText()
        if where[0] == SURFACE:
            name = "rho_p = %.3f" % self.page.rho.value()
        return pts, name

    # -------------------------------------------------------------- Entry
    def _entry_text(self):
        e = self.entry
        if e is None:
            return
        out = ["<b>%s</b><br>%s<br>" % (html.escape(e.text),
                                        html.escape(e.uri))]
        for k in ("reference_name", "responsible_name", "type", "workflow",
                  "machine"):
            if e.info.get(k):
                out.append("%s: %s<br>" % (k.replace("_", " ").capitalize(),
                                           html.escape(e.info[k])))
        out.append("<br><b>IDSs</b><br>")
        for name, m in sorted((self.meta or {}).items()):
            if "error" in m:
                out.append("%s: %s<br>" % (name, html.escape(m["error"])))
                continue
            out.append("%s: DD %s, %s %s, %d time slice(s)%s<br>" % (
                name, html.escape(m.get("dd", "")),
                html.escape(m.get("code", "")),
                html.escape(m.get("version", "")),
                len(m.get("times", [])),
                (", " + html.escape(m["comment"][:120])) if
                m.get("comment") else ""))
        if self.grid is not None:
            out.append("<br><b>Grid</b><br>%s, %d cells: %s<br>" % (
                html.escape(self.grid.name), self.grid.size,
                "the grid of the run" if self.same else
                "another grid"))
            out.append("Equilibrium: %s<br>" % (
                "the (R, Z) map of the equilibrium IDS: rho_p and flux "
                "surfaces" if self.eqmap is not None else
                "none (no equilibrium IDS with a map): no rho_p"))
        if self.table is not None:
            out.append("<br><b>Compared</b>: %d quantities<br>" %
                       len(self.table.pairs))
            if self.table.missing:
                out.append("<br><b>Not compared</b><br>")
                for what, why in self.table.missing:
                    out.append("%s: %s<br>" % (html.escape(
                        _plain(what)), html.escape(why)))
        info = getattr(self, "reader_info", {})
        if info:
            out.append("<br>Reader: IMAS-Python %s, imas_core %s, %s<br>" % (
                html.escape(str(info.get("imas"))),
                html.escape(str(info.get("imas_core"))),
                html.escape(str(info.get("python")))))
        self.page.text.setHtml("".join(out))
