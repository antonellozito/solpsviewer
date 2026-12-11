"""Tracers of the 2D plot (vector plot type Tracers): points moving with
the poloidal flow of the vector quantity (its R and Z components, gridded
over the data), each with a tail of its last positions fading towards
the background, the heads coloured by the magnitude; the tracers, options
and defaults of the 3D view (tools/tracers). Drawn by blitting over the
rest of the plot (kept from its last full draw), about 30 frames a second
while the plot is shown and not paused, and drawn with the rest in the
files saved; on a plot of a figure not on the screen (export, page
composer) drawn once where they are. The speed is relative to the view
(the fastest cross a quarter of it in a second).

In a movie the same tracers go on from frame to frame: the field of a
frame (Field, its scale that of the colour bar) is taken when the frame
is shown (a draw on the screen, the image of a prepared movie), blended
from the field of before over the time a frame is shown, never when a
frame is only drawn into an image; Save movie moves a copy of them over
the images."""

import copy

import numpy as np
from matplotlib import colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, Normalize

from .. import theme
from ..tools import births, vector3d as v3
from ..tools.tracers import FADE, FRAME, Field, Tracers, colour_range
from ..qt import QtCore

FRAME_MS = round(1000 * FRAME)
ZORDER = 5.1                    # over the plasma plot, under the layers


def _on_screen(artist):
    """get_animated of an artist moved by blitting: True but while its
    figure is saved to a file (then drawn with the rest)."""
    def animated():
        fig = artist.figure
        return not (fig is not None and fig.canvas.is_saving())
    return animated


class Tracers2D:
    """The tracers of one vector quantity and style on a Plot2D (movie:
    of the frames of a movie, carried from one to the next); valid False
    while there is nothing to move (zero field, no line to be born
    on)."""

    def __init__(self, plot, key, st, cmap, movie=False):
        self.plot, self.key, self.st, self.cmap = plot, key, st, cmap
        self.movie = movie
        self.paused, self.bg, self.cid = False, None, None
        self.tr, self.valid, self.artists, self.heads = None, False, [], None
        self.fields = {}                # data -> Field, the last few
        self.drawn = None               # Field of the data drawn last
        self.fresh = False              # settle in the next frame shown
        self.clog = st.scale == "log"   # the colour scale of the options
        self.given = None if st.auto else (st.vmin, st.vmax)
        born = st.tr_born
        self.lines = births.lines(plot.run, born, st.seeds) \
            if born in births.LINES else None
        self.blocked = born in births.LINES and not self.lines
        canvas = plot.ax.figure.canvas
        self.live = hasattr(canvas, "isVisible")    # on the screen
        self.timer = QtCore.QTimer()
        self.timer.setInterval(FRAME_MS)
        self.timer.timeout.connect(self._tick)

    def field(self, dkey, tri, nu, nw, box):
        """The Field of the data drawn (dkey: what identifies them; the
        same Field for the same data), on the scale of the colour bar in
        a movie; the tracers started in the first one that is not zero."""
        f = self.fields.get(dkey)
        if f is None:
            xs, ys, comp = v3.resample(tri, (nu, nw, np.zeros_like(nu)),
                                       box)
            f = Field(xs, ys, comp)
            if self.movie:
                lo, hi = colour_range(f, self.given, self.clog)
                f.set_scale(hi, lo if self.clog else None)
            keep = list(self.fields.items())[-3:]
            self.fields = dict(keep + [(dkey, f)])
        self.drawn = f
        if self.tr is None and not self.blocked and f.valid and \
                np.isfinite(f.v98) and f.v98 > 0:
            self._start(f)
        return f

    def _start(self, field):
        st = self.st
        log = bool(st.tr_log)
        lo, hi = colour_range(field, self.given, self.clog)
        self.tr = Tracers(field, int(st.tr_n), int(st.tr_tail), 0.0, 0.0,
                          np.random.default_rng(7), (None, None),
                          births.weight(st.tr_born),
                          FADE if st.tr_fade else 0.0, self.lines,
                          self.vref(), log,
                          0.0 if st.auto else max(float(st.vmin), 0.0),
                          lo if self.clog else None, movie=self.movie)
        self.tr.warm_up(self.vref(), log)
        self.norm = LogNorm(lo, hi) if self.clog else Normalize(lo, hi)
        size = float(st.tr_size)
        self.tails = LineCollection(self._segments(self.tr),
                                    linewidths=0.6 * size,
                                    capstyle="round", animated=True,
                                    zorder=ZORDER)
        self.heads = self.plot.ax.scatter(
            self.tr.hist[0, :, 0], self.tr.hist[0, :, 2],
            s=(1.6 * size) ** 2, c=np.maximum(self.tr.mag, 1e-300),
            cmap=self.cmap, norm=self.norm, linewidths=0.0, animated=True,
            zorder=ZORDER + 0.01)
        self.heads.remove()             # added by attach
        self._colour(self.tr)
        self.artists = [self.tails, self.heads]
        for a in self.artists:          # left to the blits, but saved
            a.set_animated(self.live)
            if self.live:
                a.get_animated = _on_screen(a)
        self.valid = True

    def bar(self):
        """The mappable of the colour bar: the colour range of the field
        drawn (that of its frame in a movie)."""
        lo, hi = colour_range(self.drawn, self.given, self.clog)
        return ScalarMappable(LogNorm(lo, hi) if self.clog else
                              Normalize(lo, hi), self.cmap)

    def vref(self):
        """Reference speed (m/s): a quarter of the view a second."""
        x0, x1, y0, y1 = self.plot.get_view()
        return float(self.st.tr_speed) * max(x1 - x0, y1 - y0) / 4.0

    @staticmethod
    def _segments(tr):
        h = tr.hist                         # (tail, n, 3): newest first
        p = np.stack((h[:, :, 0], h[:, :, 2]), axis=-1)
        return np.stack((p[:-1], p[1:]), axis=2).reshape(-1, 2, 2)

    def _colour(self, tr):
        """Heads by the magnitude (in a movie in the colour range of the
        field the tracers move in), tails fading towards the
        background."""
        if self.movie:
            self.norm.vmin, self.norm.vmax = colour_range(
                tr.field, self.given, self.clog)
        m = np.maximum(np.nan_to_num(tr.mag), 1e-300)
        base = np.asarray(self.cmap(self.norm(m)))[:, :3]
        bg = mcolors.to_rgb(theme.axes_bg())
        c = tr.colors(base, bg)[:(tr.tail - 1) * tr.n]
        self.tails.set_color(np.clip(c, 0.0, 1.0))
        self.heads.set_array(m)

    def _place(self, tr):
        """The artists at the tracers tr."""
        self.tails.set_segments(self._segments(tr))
        self.heads.set_offsets(np.column_stack((tr.hist[0, :, 0],
                                                tr.hist[0, :, 2])))
        self._colour(tr)

    # ---------------------------------------------------------- drawing
    def attach(self):
        """The artists on the axes and the animation running."""
        if not self.valid:
            return []
        ax = self.plot.ax
        for a in self.artists:
            ax.add_collection(a, autolim=False)
        if not self.live:
            return list(self.artists)
        canvas = ax.figure.canvas
        if self.cid is None:
            self.cid = canvas.mpl_connect("draw_event", self._drawn)
        if not getattr(canvas, "held", False):  # else: the frame shown
            self.bg = None                      # stays under them
        self.timer.start()
        return list(self.artists)

    def detach(self):
        """The animation stopped (the artists are removed by the plot)."""
        if not self.valid or not self.live:
            return
        self.timer.stop()
        canvas = self.plot.ax.figure.canvas
        if self.cid is not None:
            canvas.mpl_disconnect(self.cid)
            self.cid = None
        if not getattr(canvas, "held", False):
            self.bg = None

    def _drawn(self, event):
        """After a full draw on the screen (the tracers left out): the
        background kept, the field of the frame drawn taken, the tracers
        drawn over it once the draw is over (not from inside the paint of
        the canvas); nothing while a movie is drawn (canvas held)."""
        canvas = self.plot.ax.figure.canvas
        if getattr(canvas, "held", False):
            return
        self.bg = canvas.copy_from_bbox(self.plot.ax.bbox)
        self.show(self.drawn)
        QtCore.QTimer.singleShot(0, self._blit)

    def show(self, field):
        """The frame of field shown: the tracers move towards it (blended
        over the time a frame of the movie is shown), or settle in it if
        a movie starts there (restart)."""
        if not self.movie or self.tr is None or field is None:
            return
        if self.fresh and field is not self.tr.target:
            self.fresh = False
            self._settle(field)
        else:
            self.tr.go_to(field, self.plot.frame_span())

    def restart(self, now):
        """A movie starts at its first position: the tracers in a steady
        state of its frame, now (it is the frame shown) or when it is
        shown."""
        if not self.movie or self.tr is None:
            return
        self.fresh = not now
        if now:
            self._settle(self.tr.target)
            if self.live and self.tails.axes is not None:
                self._blit()

    def _settle(self, field):
        self.tr.settle_in(field, self.vref(), bool(self.st.tr_log))
        self._place(self.tr)

    def redrawn(self, field=False):
        """The plot under the tracers changed without a full draw (a frame
        repainted, the image of a prepared movie restored): its new
        background kept, the field of the frame (default: the one drawn)
        taken, the tracers drawn over it."""
        if not self.valid or not self.live or self.tails.axes is None:
            return
        canvas = self.plot.ax.figure.canvas
        self.bg = canvas.copy_from_bbox(self.plot.ax.bbox)
        self.show(self.drawn if field is False else field)
        self._blit()

    def _blit(self):
        ax = self.plot.ax
        if self.bg is None or self.tails.axes is None:
            return
        canvas = ax.figure.canvas
        canvas.restore_region(self.bg)
        ax.draw_artist(self.tails)
        ax.draw_artist(self.heads)
        held = getattr(canvas, "held", False)
        if held:                        # a movie playing while drawn
            canvas.setUpdatesEnabled(True)
        canvas.blit(ax.bbox)
        if held:
            canvas.setUpdatesEnabled(False)

    def _tick(self):
        canvas = self.plot.ax.figure.canvas
        if self.paused or self.bg is None or not canvas.isVisible():
            return
        self.tr.step(FRAME, self.vref(), bool(self.st.tr_log))
        self._place(self.tr)
        self._blit()

    def set_paused(self, on):
        self.paused = bool(on)

    # ------------------------------------------------------ movie file
    def film(self, frames, steps):
        """Images of a movie file with the tracers: frames [(image, Field)]
        (the images of the frames, BufferRegion of the canvas, and their
        fields), each repeated steps times while a copy of the tracers
        moves (blended from one field to the next as on the screen);
        a generator of RGBA arrays."""
        if not self.valid:
            return
        ax, canvas = self.plot.ax, self.plot.ax.figure.canvas
        tr = copy.deepcopy(self.tr)
        log = bool(self.st.tr_log)
        first = True                    # the movie starts: steady state
        try:
            for image, field in frames:
                if self.movie and field is not None and first:
                    tr.settle_in(field, self.vref(), log)
                elif self.movie and field is not None:
                    tr.go_to(field, steps * FRAME)
                first = False
                for _ in range(steps):
                    tr.step(FRAME, self.vref(), log)
                    canvas.restore_region(image)
                    self._place(tr)
                    ax.draw_artist(self.tails)
                    ax.draw_artist(self.heads)
                    yield np.asarray(canvas.buffer_rgba()).copy()
        finally:
            self._place(self.tr)
