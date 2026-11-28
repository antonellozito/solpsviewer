"""What the Wall heat section does: the settings of b2plot's wall heat
(wthget into a scratch file when the section opens on a run), the table
of the B2.5 wall elements (the elements of the rows selected highlighted
on the plot), Apply (the settings to b2plot, wthset, then the
temperatures computed and the settings with the summary written back;
the data of the 3D view asked for, the wall heat quantity shown asked
for again), Surface temperature and IR
radiance shown as the wall quantity, the summary."""

import json

import numpy as np
from matplotlib.collections import LineCollection

from .. import catalog
from . import wallheat
from .wallheatsection import WallHeatSection

MARK = "#e040fb"                # the elements of the rows selected


class WallHeatTool:
    """The Wall heat section of Tools (tools.tab its Tab2D)."""

    def __init__(self, tools):
        self.tools, self.tab = tools, tools.tab
        self.section = WallHeatSection(self)
        try:
            self.section.restore(json.loads(
                self.tab.settings.value("wallheat", "") or "{}"))
        except (ValueError, TypeError):
            pass
        self.section.connect_table()
        self.section.hide()
        self.open = False
        self.artists = []               # the highlight on the plot
        self.reset()

    def reset(self):
        """A new run: its settings asked for again, no results."""
        self.settings = None
        self.asked = False
        self.files = None
        self.results = {}               # label -> wall Field
        self.computed = False
        self.summary = None
        self.section.set_computed(False)
        self.highlight([])
        if self.open:
            self._ask()

    def set_open(self, on):
        self.open = on
        self.section.setVisible(on)
        if on:
            self._ask()
        else:
            self.section.table.clearSelection()
            self.highlight([])
        self.tab.settings.setValue("wallheat",
                                   json.dumps(self.section.settings()))

    # ------------------------------------------------------------ b2plot
    def _emit(self, role, tokens, label=""):
        self.tab.request.emit((role, catalog.Quantity(
            tokens, label or tokens, "", "wall"), (), None))

    def _ask(self):
        """The settings of b2plot (defaults of the run), once per run."""
        if self.asked or self.tab.run is None:
            return
        self.asked = True
        self.files = wallheat.paths()
        self._emit("wallheat", wallheat.tokens_get(self.files[1]),
                   "Wall heat settings")

    def deliver(self, want, data):
        """A wall heat request of this tool arrived."""
        tokens = want[1].name
        if tokens.endswith("wthclass"):         # the settings
            try:
                self.settings = wallheat.Settings.read(self.files[1])
            except (OSError, ValueError, IndexError) as err:
                self.tab.status.emit("Wall heat: no settings from b2plot "
                                     "(%s)" % err)
                return
            self.section.options(self.settings.options)
            self.fill()
            self._text()
        elif "wthset" in tokens:                # computed
            try:
                done = wallheat.Settings.read(self.files[1])
            except (OSError, ValueError, IndexError) as err:
                self.tab.status.emit("Wall heat: %s" % err)
                return
            self.summary = (done.summary, done.peak)
            self.computed = True
            self.section.set_computed(True)
            self.follow()                       # the row shown marked again
            self.tab.status.emit("Wall heat: computed (Surface temperature "
                                 "or IR radiance to show it)")
            self._results()
            self._text()
        elif tokens in wallheat.RESULTS:
            self.results[tokens] = data
            self._text()
            if tokens in wallheat.RESULTS and self.tab.wall_wanted is not \
                    None and self.tab.wall_wanted.name in wallheat.RESOLVED:
                self.tab.mode3d.follow()        # along the tiles

    def apply(self):
        """The settings to b2plot, the temperatures computed."""
        if self.settings is None or self.tab.run is None:
            self._ask()
            return
        run = self.tab.run
        bad = wallheat.tile_problem(self.settings, run.layers.get(
            "wall", np.zeros((0, 4))))
        if bad is not None:
            self.tab.status.emit("Wall heat: not computed, %s" % bad)
            return
        self.section.options(self.settings.options)
        self.settings.write(self.files[0])
        # the wall heat quantities computed before are stale
        for key in [k for k in run.cache if k[0] == "wfield" and
                    k[1].startswith(("wth", "'"))]:
            run.cache.pop(key)
        self.results = {}
        self.computed = False
        self.section.set_computed(False)
        self.tab.status.emit("Wall heat: computing…")
        self._emit("wallheat", wallheat.tokens_apply(*self.files),
                   "Wall heat")
        self.tab.settings.setValue("wallheat",
                                   json.dumps(self.section.settings()))

    def _results(self):
        """After a computation: the data of the 3D view; the wall heat
        quantity shown asked for again."""
        for label in wallheat.RESULTS:
            self._emit("wallheat", label)
        tab = self.tab
        q = tab.wall_wanted
        if q is not None and q.name in wallheat.RESOLVED:
            tab.wall_data = None
            tab._fetch_wall()

    def pick(self, q):
        """Surface temperature or IR radiance clicked in the table: shown as
        the wall quantity (in place of the one shown), cleared if it is
        the one shown."""
        if not self.computed:
            return
        self.tab._wall_chosen(None if self.tab.wall_wanted is q else q)

    def apply_theme(self):
        """The greys of the tables in the theme."""
        self.fill()
        self.section.set_computed(self.computed)
        self.follow()

    def follow(self):
        """The wall quantity shown changed: its row marked in the table of
        the quantities (none if it is not one of them)."""
        self.section.mark(self.tab.wall_wanted)

    def resolved(self, name):
        """The wall heat quantity name shown (wthmean, wthirmn) along the
        tile period, for the 3D view: dict(values (n, positions), label,
        sectors, direction, tilt (degrees), gap and thickness (m) of the
        elements), None before its data are here."""
        if name not in wallheat.RESOLVED or self.settings is None or \
                not self.computed:
            return None
        label, text = wallheat.RESOLVED[name]
        need = (label, "wthsect", "wthdir")
        if any(self.results.get(k) is None for k in need):
            return None
        els = self.settings.elements
        if name == "wthirmn":
            o = self.settings.options
            text = "IR radiance, %g to %g µm (W.m^{-2}.sr^{-1})" % (
                o.lambda1, o.lambda2)
        return dict(
            values=np.asarray(self.results[label].values, float).T,
            label=text, key=id(self.results[label]),
            sectors=np.asarray(self.results["wthsect"].values[0], float),
            direction=np.asarray(self.results["wthdir"].values[0], float),
            tilt=np.array([e.tilt for e in els], float),
            gap=np.array([e.gap for e in els], float),
            thickness=np.array([e.thickness for e in els], float))

    # -------------------------------------------------------------- table
    def fill(self):
        if self.settings is None:
            return
        rows = list(wallheat.groups(self.settings,
                                    self.section.by.currentData()).items())
        self.section.fill(self.settings, rows)

    def edited(self, members, name, value):
        if self.settings is None:
            return
        if name == "material":
            value = "" if value == "none" else value
        elif value == "":
            return
        wallheat.set_value(self.settings, members, name, value)
        if name in ("cooling", "sectors", "gap"):  # greyed out, the gap
            self.fill()                            # at least GAP_MIN

    def highlight(self, members):
        """The wall elements members (0-based) marked on the plot, none if
        empty."""
        for a in self.artists:
            if a.axes is not None:
                a.remove()
        self.artists = []
        tab = self.tab
        run = getattr(tab, "run", None)
        if members and self.open and run is not None:
            seg = np.asarray(run.layers.get("wall", np.zeros((0, 4))),
                             float).reshape(-1, 4)
            k = [m for m in members if m < len(seg)]
            if k:
                lines = LineCollection(seg[k].reshape(-1, 2, 2),
                                       colors=MARK, linewidths=5.0,
                                       alpha=0.85, zorder=12,
                                       capstyle="round")
                tab.plot.ax.add_collection(lines)
                self.artists.append(lines)
        if hasattr(tab, "canvas"):
            tab.canvas.draw_idle()

    # ------------------------------------------------------------ summary
    def _text(self):
        s = self.settings
        if s is None:
            self.section.text.setText("")
            return
        ncls = {}
        for e in s.elements:
            ncls[e.cls] = ncls.get(e.cls, 0) + 1
        lines = ["%d wall elements: %s" % (len(s.elements), ", ".join(
            "%d %s" % (n, wallheat.CLASSES[c]) for c, n in sorted(
                ncls.items())))]
        if self.summary is not None and self.summary[0] is not None:
            p = self.summary[0]
            peak = self.summary[1]
            if peak is not None:
                lines.append("Hottest point: %.1f K on element %d at %.3f "
                             "of its tile period" % peak)
            lines.append("Radiation: %.4g MW emitted (%.4g of them "
                         "param.dg), %.4g MW on the wall" % (
                             p[0] / 1e6, p[5] / 1e6, p[1] / 1e6))
            lines.append("Plasma: %.4g MW on the wall (%.4g MW into the "
                         "grid through the core boundary)" % (
                             p[2] / 1e6, p[4] / 1e6))
            lines.append("Neutrals (net: brought less taken back by the "
                         "recycled ions): %.4g MW on the wall" % (
                             p[3] / 1e6))
            lines.append("Total on the wall %.4g MW, on the computed "
                         "elements %.4g MW" % ((p[1] + p[2] + p[3]) / 1e6,
                                               p[6] / 1e6))
        elif not self.computed:
            lines.append("Apply computes the temperatures")
        self.section.text.setText("<br>".join(lines))
