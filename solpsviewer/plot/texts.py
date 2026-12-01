"""Texts of the 2D plot: title, axis labels, extra label, global header
and the colour bars, as the b2plot label commands; colour bars with
compact ticks (the power of ten above the bar), the label inside the bar
and an empty placeholder when nothing is plotted."""

from dataclasses import replace

import re
import numpy as np
from matplotlib.colors import LogNorm, SymLogNorm
from matplotlib.ticker import LogFormatterSciNotation, LogLocator, MaxNLocator

from solpspy.b2plot import labels
from solpspy import theme

PLACEHOLDER = "Plasma quantity"
TICK_DIGITS = 4                 # most digits of a colour-bar tick label
BAR_ROOM = 2.5                  # room for them beside a bar (font sizes)
WALL_PLACEHOLDER = "Wall quantity"
VECTOR_PLACEHOLDER = "Vector quantity"
OVERLAY_BAR = (0.15, 0.06, 0.7, 0.035)  # in the plot box (axes fraction)


def fit_size(s, size, width, bold=False):
    """Font size, at most size, with which the text s fits in width points
    (long run paths in the standard label)."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    if not s.strip():
        return size
    try:
        w = TextPath((0, 0), s, size=size, prop=FontProperties(
            weight="bold" if bold else "normal")).get_extents().width
    except (ValueError, RuntimeError):     # text mathtext cannot parse
        return size
    return size if w <= width else max(size * width / w, 4.0)


def short_labels(values):
    """Labels of the values with the fewest decimals that keep them
    apart and within 1 % of their range."""
    v = np.asarray(values, float)
    tol = 0.01 * (v.max() - v.min()) if len(v) > 1 else 0.0
    for d in range(7):
        texts = ["0" if float("%.*f" % (d, x)) == 0 else "%.*f" % (d, x)
                 for x in v]
        if len(set(texts)) == len(texts) and all(
                abs(float(t) - x) <= tol for t, x in zip(texts, v)):
            break
    return texts


def _detach(bar):
    """Detach a colour bar from its mappable (which may be reused)."""
    if bar is not None:
        cid = getattr(bar.mappable, "colorbar_cid", None)
        if cid is not None:
            bar.mappable.callbacks.disconnect(cid)
        bar.mappable.colorbar = None


def _empty(ax):
    """A colour-bar slot emptied: matplotlib wraps the axes locator of the
    slot in each new colour bar, so stale ones (with extension triangles)
    would shrink the next bars; the locator and the box are reset."""
    ax.cla()
    ax.set_axes_locator(None)
    ax.set_position(ax.get_position(original=True))


class TextMixin:
    """Labels and colour bars of Plot2D."""

    def _drop_colorbar(self):
        _detach(self.cbar)
        self.cbar = None
        _empty(self.cax)

    def _drop_wall_bar(self):
        """The wall strip colour bar away: its placeholder in a fixed plot,
        else the slot and its room (nothing to do when the placeholder is
        there: every frame of a movie)."""
        if self.wbar is None and self.wax in self.placeholders:
            return
        _detach(self.wbar)
        self.wbar = None
        _empty(self.wax)
        self.wax.set_visible(False)
        if self.wall_bar:
            self.wall_bar = False
            self._place()
        self._placeholder(self.wax, WALL_PLACEHOLDER)

    def _drop_vector_bar(self):
        """The vector colour bar away: its placeholder in a fixed plot,
        else the slot and its room (nothing to do when the placeholder is
        there)."""
        if self.vbar is None and self.vax in self.placeholders:
            return
        _detach(self.vbar)
        self.vbar = None
        _empty(self.vax)
        self.vax.set_visible(False)
        if self.vector_bar:
            self.vector_bar = False
            self._place()
        self._placeholder(self.vax, VECTOR_PLACEHOLDER)

    def vector_colorbar(self, mappable, label):
        """The colour bar of the vector magnitude, between those of the
        plasma and of the wall quantity."""
        if not self.vector_bar:
            self.vector_bar = True
            self._place()
        _empty(self.vax)
        self.placeholders.discard(self.vax)
        self.vax.set_visible(True)
        self.vbar = self.fig.colorbar(mappable, cax=self.vax)
        self._style_bar(self.vbar, label)

    def _empty_slots(self):
        """Placeholders in the vector and wall slots without a bar."""
        for bar, cax, text in ((self.vbar, self.vax, VECTOR_PLACEHOLDER),
                               (self.wbar, self.wax, WALL_PLACEHOLDER)):
            if bar is None and cax not in self.placeholders:
                self._placeholder(cax, text)

    def _drop_overlay_bar(self):
        """The colour bar of the overlay away (with its axes)."""
        _detach(self.obar)
        self.obar = None
        if self.oax is not None:
            self.oax.remove()
            self.oax = None

    def overlay_colorbar(self, mappable, label):
        """The colour bar of the overlay inside the plot box: horizontal,
        at its bottom, the name of the quantity on it."""
        self._drop_overlay_bar()
        self.oax = self.ax.inset_axes(OVERLAY_BAR, zorder=7.0)
        self.obar = self.fig.colorbar(mappable, cax=self.oax,
                                      orientation="horizontal")
        self._style_bar(self.obar, label)

    def _placeholder(self, cax=None, text=PLACEHOLDER):
        """Empty colour-bar slot of a fixed plot (hidden otherwise)."""
        cax = self.cax if cax is None else cax
        if not self.fixed:
            cax.set_visible(False)
            return
        face, frame, color = theme.placeholder()
        _empty(cax)
        if cax is not self.cax:         # the vector and wall slots: kept
            self.placeholders.add(cax)  # until a bar or a new theme
        cax.set_visible(True)
        cax.set_facecolor(face)
        cax.set_xticks([])
        cax.set_yticks([])
        for spine in cax.spines.values():
            spine.set_color(frame)
        cax.text(0.5, 0.5, text, rotation=90, ha="center", va="center",
                 fontsize=9.0, color=color, transform=cax.transAxes)

    def _colorbar(self, data, st):
        self._drop_colorbar()
        if self.mappable is None or not st.colorbar or any(
                m[0] == "cells" for m in getattr(self, "masks", ())):
            self._placeholder()     # nothing, or a cell mask over it
            return
        self.cax.set_visible(True)
        self.cbar = self.fig.colorbar(self.mappable, cax=self.cax,
                                      extendfrac=0.0)   # always a rectangle
        self._style_bar(self.cbar, self.unit)

    def wall_colorbar(self, mappable, label):
        """The colour bar of the wall strip, right of the colour bar of the
        quantity."""
        if not self.wall_bar:
            self.wall_bar = True
            self._place()
        _empty(self.wax)
        self.placeholders.discard(self.wax)
        self.wax.set_visible(True)
        self.wbar = self.fig.colorbar(mappable, cax=self.wax)
        self._style_bar(self.wbar, label)

    def _style_bar(self, bar, label, size=None):
        """Ticks (compact), frame and the label inside the bar, in the
        colours of the theme."""
        vertical = bar.orientation == "vertical"
        axis = bar.ax.yaxis if vertical else bar.ax.xaxis
        fs = size or 10.0 * self.label_style.size
        color = theme.label_color(self.label_style.color)
        norm = bar.mappable.norm
        if isinstance(norm, LogNorm):
            bar.locator = LogLocator()
            bar.formatter = LogFormatterSciNotation()
            bar.update_ticks()
        elif not isinstance(norm, SymLogNorm):
            self._compact_ticks(bar, axis, vertical, fs, color)
        bar.ax.tick_params(labelsize=0.9 * fs * getattr(bar, "tick_factor",
                                                         1.0), colors=color)
        bar.outline.set_edgecolor(color)
        bar.set_label("")
        text = labels.any_to_mathtext(re.sub(      # plain units: m^-2 too
            r"\^(-?\d+)", r"^{\1}", label or ""))
        if text.strip():            # smaller if longer than the bar
            box = bar.ax.get_position()
            w, h = self.inches() * 72.0
            bar.label_factor = fit_size(text, fs, 0.95 * (
                box.height * h if vertical else box.width * w)) / fs
            bar.ax.text(0.5, 0.5, text, rotation=90 if vertical else 0,
                        ha="center", va="center", color=color,
                        fontsize=fs * bar.label_factor,
                        transform=bar.ax.transAxes, gid="bar-label",
                        bbox=dict(boxstyle="round,pad=0.15",
                                  facecolor=theme.figure_bg(),
                                  edgecolor="none", alpha=0.6))

    @staticmethod
    def _compact_ticks(bar, axis, vertical, fs, color):
        """Short tick labels: the values divided by a power of ten written
        above (or right of) the bar when they are large or small, with the
        fewest decimals that keep them apart (nice values, then plainer
        ones, when they would have more than TICK_DIGITS digits), in a
        smaller font if they would not fit beside the bar."""
        lo, hi = sorted(bar.mappable.get_clim())
        top = np.nanmax(np.abs([lo, hi])) if np.isfinite([lo, hi]).any() \
            else np.nan
        p = int(np.floor(np.log10(top))) if top > 0 and (
            top >= 1e3 or top < 1e-2) else 0
        tol = 1e-9 * max(hi - lo, abs(hi), 1e-300)
        for locator in (None, MaxNLocator(nbins=6),
                        MaxNLocator(nbins=6, steps=[1, 2, 5, 10])):
            if locator is not None:
                bar.locator = locator
            bar.update_ticks()
            ticks = np.asarray(bar.get_ticks(), float)
            ticks = ticks[(ticks >= lo - tol) & (ticks <= hi + tol)]
            texts = short_labels(ticks / 10.0 ** p)
            if max([sum(c.isdigit() for c in t) for t in texts] + [0]) \
                    <= TICK_DIGITS:
                break
        bar.set_ticks(ticks, labels=texts)
        axis.get_offset_text().set_visible(False)
        room = BAR_ROOM * fs if vertical else np.inf
        bar.tick_factor = min([fit_size(t, 0.9 * fs, room) / (0.9 * fs)
                               for t in texts] + [1.0])
        if p:
            bar.ax.text(*((0.5, 1.01) if vertical else (1.01, 0.5)),
                        r"$\times 10^{%d}$" % p, transform=bar.ax.transAxes,
                        ha="center" if vertical else "left",
                        va="bottom" if vertical else "center",
                        fontsize=0.9 * fs, color=color, clip_on=False,
                        gid="bar-exponent")

    def set_labels(self, ls, title, values=None, header=True):
        """Texts, sizes and colours of a LabelStyle; title is the automatic
        title, values expand ${NAME}; header False leaves the global
        header to the page (composer)."""
        self._label_args = (ls, title, values, header)
        for a in self.label_artists:
            a.remove()
        self.label_artists, self.label_style = [], ls
        fs = 10.0 * ls.size
        color = theme.label_color(ls.color)
        kw = dict(color=color, fontweight="bold" if ls.bold else "normal")

        def text(s):
            return labels.tex_to_mathtext(labels.expand(s, values))
        pw, pts = self.inches() * 72.0
        head = ls.header.strip() and header and not self.fixed
        self._top_pts = (1.8 * fs if head else 0.0) + (
            1.5 * fs if ls.extra.strip() else 0.0)
        self._place()
        wide = 0.98 * self.rect[2] * pw
        box = self.ax.get_position()
        mid = 0.5 * (box.x0 + box.x1)   # the title is centred on the axes
        half = min(mid - self.rect[0], self.rect[0] + self.rect[2] - mid)
        s = text(ls.title or title)
        for ax in (self.ax,):
            ax.set_title(s, fontsize=fit_size(s, 1.1 * fs, 1.96 * half * pw,
                                              ls.bold), **kw)
            ax.set_xlabel(text(ls.xlabel or "R (m)"), fontsize=fs, **kw)
            ax.set_ylabel(text(ls.ylabel or "Z (m)"), fontsize=fs, **kw)
            ax.tick_params(labelsize=0.9 * fs, colors=color)
            for spine in ax.spines.values():
                spine.set_color(color)
            ax.axis("on" if ls.axes else "off")
        x, y, w, h = self.rect
        if self.fixed:      # header and extra label on one line
            line = "     ".join(text(t) for t in (ls.header, ls.extra)
                                if t.strip() and (header or t is ls.extra))
            if line:        # over the title (pad 6 points)
                above = max(19.5, 6.0 + 1.2 * self.ax.title.get_fontsize())
                self.label_artists.append(self.fig.text(
                    x + 0.5 * w, self.ax.get_position().y1 + above / pts,
                    line, ha="center", va="bottom", fontsize=fit_size(
                        line, 0.9 * fs, wide, ls.bold), **kw))
            ls = replace(ls, header="", extra="")
        top = y + h
        if ls.extra.strip():
            s = text(ls.extra)
            self.label_artists.append(self.fig.text(
                x + 0.5 * w, top - (self._top_pts - 0.2 * fs) / pts, s,
                ha="center", va="bottom", fontsize=fit_size(
                    s, 0.9 * fs, wide, ls.bold), **kw))
        if head:
            s = text(ls.header)
            self.label_artists.append(self.fig.text(
                x + 0.5 * w, top - 0.4 * fs / pts, s, ha="center",
                va="top", fontsize=fit_size(s, 1.2 * fs, wide, ls.bold),
                **kw))
        for bar in (self.cbar, self.vbar, self.wbar, self.obar):
            if bar is not None:
                for t in bar.ax.texts:
                    t.set(color=color, fontsize=fs * getattr(
                        bar, "label_factor", 1.0) if t.get_gid() ==
                        "bar-label" else 0.9 * fs)
                bar.ax.tick_params(labelsize=0.9 * fs * getattr(
                    bar, "tick_factor", 1.0), colors=color)
                bar.outline.set_edgecolor(color)
