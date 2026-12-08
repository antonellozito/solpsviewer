"""The place of the wall under the mouse on the wall profile, shown on the
2D plot and in the 3D view: an arrow inside the wall, normal to it,
pointing at that place (2D: over everything, drawn by blitting over the
rest of the plot, kept from its last full draw; 3D: on the poloidal cut
planes shown)."""

from matplotlib import patheffects

from .. import theme
from ..plot3d.data import _inward

LENGTH = 0.07                   # of the smaller side of the view (2D)
ZORDER = 1e6                    # over everything


class WallPointer:
    """The arrow of the tab for WallProfile.pointed."""

    def __init__(self, tab):
        self.tab = tab
        self.arrow, self.bg, self.normals = None, None, (None, None)
        self.at = None
        tab.canvas.mpl_connect("draw_event", self._drawn)

    def point(self, at):
        """(element, fraction along it) of the wall elements of the
        profile, or None: the arrow there, or none."""
        self.at = at
        place = self._place(at)
        mode = self.tab.mode3d
        if mode.on():
            self._hide2d()
            if mode.view is not None:
                mode.view.scene.pointer(place)
                mode.view.render()
            return
        self._show2d(place)

    def _place(self, at):
        """(point, inward unit normal) on the wall, or None."""
        elements = self.tab.wall_profile.elements
        if at is None or elements is None or self.tab.run is None:
            return None
        seg = elements[2]
        k, t = at
        if k >= len(seg):
            return None
        if self.normals[0] is not seg:      # once per profile
            self.normals = (seg, _inward(self.tab.plot, seg))
        a, b = seg[k, :2], seg[k, 2:]
        return a + t * (b - a), self.normals[1][k]

    # ------------------------------------------------------------- 2D
    def _show2d(self, place):
        if place is None:
            self._hide2d()
            return
        ax = self.tab.plot.ax
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        p, n = place
        tail = p + n * LENGTH * min(abs(x1 - x0), abs(y1 - y0))
        if self.arrow is None or self.arrow.axes is not ax:
            self.arrow = ax.annotate(
                "", xy=p, xytext=tail, zorder=ZORDER, annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>,head_width=0.45,"
                                "head_length=0.9", lw=2.2, shrinkA=0,
                                shrinkB=0, color=theme.text()))
            self.arrow.set_animated(True)
            self.arrow.arrow_patch.set_path_effects([patheffects.withStroke(
                linewidth=4.5, foreground=theme.figure_bg())])
            self.bg = None
        self.arrow.xy = tuple(p)
        self.arrow.set_position(tuple(tail))
        self.arrow.arrow_patch.set_color(theme.text())
        self.arrow.set_visible(True)
        self._blit()

    def _hide2d(self):
        if self.arrow is not None and self.arrow.get_visible():
            self.arrow.set_visible(False)
            self._blit()

    def _drawn(self, event):
        """After a full draw (the arrow left out): the rest kept, the
        arrow drawn over it."""
        canvas = self.tab.canvas
        self.bg = canvas.copy_from_bbox(canvas.figure.bbox)
        if self.arrow is not None and self.arrow.get_visible():
            self.arrow.axes.draw_artist(self.arrow)
            canvas.blit(canvas.figure.bbox)

    def _blit(self):
        canvas = self.tab.canvas
        if not canvas.isVisible() or getattr(canvas, "held", False):
            return
        if self.bg is None:
            canvas.draw_idle()          # _drawn keeps the rest, draws it
            return
        canvas.restore_region(self.bg)
        if self.arrow is not None and self.arrow.get_visible() and \
                self.arrow.axes is not None:
            self.arrow.axes.draw_artist(self.arrow)
        canvas.blit(canvas.figure.bbox)
