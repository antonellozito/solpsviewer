"""Smooth movies of the 2D tab: on Play, every position played (Play
frames of the time box) is drawn once (its frames read by b2plot, the
plot drawn as for one frame) and kept as an image of the canvas with what
the sections of the tools showed for it (chords, statistics: shown with
it); the movie then shows these images at the frame rate. They are kept
while nothing that changes the plot changes (quantities, options, view,
layers, window size, run). When all of them do not fit in the memory
free, a buffer of as many as fit: the next ones drawn first, then refilled
ahead of the one shown while the movie plays (those played dropped). The
tracers are not in the images: they keep moving over the image shown, in
the field of its frame (kept with it); Save movie draws them in. With
the 3D view on, no images: the frames are read and drawn one by one and
the 3D view follows them; Save movie records the 3D view (movie3d)."""

import json
import re
import subprocess

import numpy as np

from ..qt import QtCore, QtWidgets, Qt
from ..tools.tracers import FRAME
from . import movie3d, moviefile, state

SHARE = 0.5                     # of the memory available, for the images
PRIME = 30                      # images drawn before a buffered movie plays
LEAST = 10                      # buffer smaller than this: played live


def available():
    """Bytes of memory available now (Linux: MemAvailable; macOS: the
    free, inactive, speculative and purgeable pages of vm_stat), or None
    where it is not known."""
    try:
        with open("/proc/meminfo") as f:
            m = re.search(r"MemAvailable:\s+(\d+) kB", f.read())
        if m:
            return int(m.group(1)) * 1024
    except OSError:
        pass
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    page = re.search(r"page size of (\d+) bytes", out)
    pages = [re.search(r"Pages %s:\s+(\d+)" % k, out) for k in (
        "free", "inactive", "speculative", "purgeable")]
    if not page or not all(pages):
        return None
    return int(page.group(1)) * sum(int(p.group(1)) for p in pages)


def budget():
    """Bytes of images at most, else the movie is played live: SHARE of
    the memory available when Play is pressed (2 GB if not known)."""
    free = available()
    return int(SHARE * free) if free else 2 * 2 ** 30
LIVE = ("time_box.pos", "time_box.play", "time_box.fps", "time_box.loop",
        "time_box.play_")      # the positions played: images kept


class MovieFrames:
    """The images of the positions of a Tab2D, drawn before playing."""

    def __init__(self, tab):
        self.tab = tab
        self.images, self.snaps, self.key = {}, {}, None
        self.fields = {}                # tracer field of each image
        self.todo, self.back = [], None
        self.done = None                # after the images: write a file
        self.capacity = None            # images at most (None: all)
        self.filling = False            # buffer refilled while playing
        self._poll = QtCore.QTimer(tab)
        self._poll.setSingleShot(True)
        self._poll.setInterval(5)
        self._poll.timeout.connect(self._step)
        self._fill = QtCore.QTimer(tab)
        self._fill.setSingleShot(True)
        self._fill.setInterval(20)
        self._fill.timeout.connect(self._refill)

    def _key(self):
        """What the images depend on: the plot settings without the
        position, the playing options and the automatic ranges, the masks,
        the canvas size and resolution, the run."""
        tab = self.tab
        st = state.capture(tab)
        panel = st["panel"]
        st["panel"] = {k: v for k, v in panel.items()
                       if not k.startswith(LIVE) and not (
                           k.endswith((".vmin", ".vmax")) and panel.get(
                               k.rsplit(".", 1)[0] + ".auto"))}
        #   automatic ranges show the frame on the screen: left out
        canvas = tab.canvas
        return (json.dumps(st, sort_keys=True, default=str),
                tuple(tab.mask_keys), canvas.get_width_height(physical=True),
                id(tab.run))

    def prepare(self, done=None):
        """Play pressed: True if the images are there (play them), False
        if not even a buffer fits in memory (play live), None while they
        are drawn (then start() of the time box, or done())."""
        self.done = done
        tab, tb = self.tab, self.tab.time_box
        key = self._key()
        if key != self.key:
            self.images, self.snaps, self.key = {}, {}, key
            self.fields = {}
        if done is None and tab.mode3d.on():
            return False                # the 3D view follows the frames
            #                             read and drawn one by one
        positions = tb.played()
        w, h = tab.canvas.get_width_height(physical=True)
        frame, cap = w * h * 4, budget()
        self.capacity, self.filling = None, False
        tb.buffering = False
        ahead, fit = positions, int(cap // frame)
        if fit < (len(positions) if done is not None else LEAST):
            tab.status.emit("Too many frames to draw beforehand (%.1f GB, "
                            "%.1f GB of memory free for them): the movie "
                            "is %s; fewer with Play frames (every k-th)" % (
                                len(positions) * frame / 2 ** 30,
                                cap / 2 ** 30, "not saved" if done
                                is not None else "played as the "
                                "frames are read"))
            return False
        if done is None:                # Play: from the first images on
            self.capacity = min(fit, len(positions))
            ahead = self._ahead()
            self._trim(ahead)
            tb.buffering = True
        first = ahead[:PRIME] if self.capacity else ahead
        self.todo = [p for p in first if p not in self.images]
        if not self.todo:
            self._started()
            return True
        self.back = tb.pos.value()
        tab.canvas.hold(True)           # nothing shown while drawn
        tab.ask_frames(ahead[:self.capacity] if self.capacity else
                       self.todo)       # b2plot reads them all at once
        self._next()
        return None

    def _ahead(self):
        """The positions in the order they are played from the one shown
        (around again with Loop)."""
        tb = self.tab.time_box
        ps = tb.played()
        i = ps.index(tb.play_start())
        return ps[i:] + (ps[:i] if tb.loop.isChecked() else [])

    def _trim(self, ahead):
        """Only the images of the buffer kept, the next ones to play (all
        of them where they all fit)."""
        if self.capacity >= len(self.tab.time_box.played()):
            return
        keep = set(ahead[:self.capacity])
        for p in [p for p in self.images if p not in keep]:
            del self.images[p]
            self.snaps.pop(p, None)
            self.fields.pop(p, None)

    def cancel(self):
        """Pause while the images are drawn or the buffer refilled."""
        tb = self.tab.time_box
        self._fill.stop()
        busy = bool(self.todo) or self.filling or tb.drawing is not None
        self.todo, self.filling = [], False
        self._poll.stop()
        tb.drawing, tb.buffering = None, False
        self.tab.tools.hold(False)
        if busy:
            self.tab.canvas.hold(False)
            self.tab.canvas.draw_idle()     # the position it stopped at

    def _started(self):
        """The images to start with there: the movie plays (a buffer is
        refilled meanwhile)."""
        tb = self.tab.time_box
        if self.capacity:
            self.filling = True
            self._fill.start()
        tb.start()

    def _next(self):
        tb = self.tab.time_box
        if not self.todo:
            n = len(tb.played())
            self.tab.status.emit(
                "Movie ready: %d frames" % len(self.images) if not
                self.capacity else "Movie playing: %d of %d frames drawn, "
                "the others while it plays%s" % (
                    len(self.images), n, "" if self.capacity >= n else
                    " (%d at most in memory, those played dropped)"
                    % self.capacity))
            if not self.capacity:
                tb.drawing = None
                self.tab.canvas.hold(False)
            if self.back is not None and self.show(self.back):
                tb.jump(self.back)      # from where Play was pressed
            if self.done is not None:
                done, self.done = self.done, None
                tb.rest()               # the plot drawn again soon
                done()
            else:
                self._started()
            return
        self.tab.tools.hold(True)       # its results: of the frame drawn
        tb.draw_position(self.todo[0])  # read and drawn, not shown
        self._poll.start()

    def _step(self):
        """The position drawn: its image and what the tools show kept,
        then the next one."""
        tab, tb = self.tab, self.tab.time_box
        if not self.todo:
            return
        p = self.todo[0]
        if tb.drawing != p or not tab._shown():
            self._poll.start()          # still read or drawn
            return
        tab.plot.fast_draw(blit=False)      # only what changes, not shown
        self.images[p] = tab.canvas.copy_from_bbox(tab.figure.bbox)
        self.snaps[p] = tab.tools.snapshot()
        t = tab.plot.tracers2d          # the tracers: not in the image,
        self.fields[p] = t.drawn if t is not None else None  # its field
        self.todo.pop(0)
        if self.filling:                # the image and tools shown back
            shown = tb.pos.value()
            if shown in self.images:
                tab.canvas.restore_region(self.images[shown])
                if tab.plot.tracers2d is not None:  # they go on over it
                    tab.plot.tracers2d.redrawn(None)
            tab.tools.hold(False)
            if self.snaps.get(shown) is not None:
                tab.tools.show_snapshot(self.snaps[shown])
            self._fill.start()
            return
        tab.tools.hold(False)
        n = len(tb.played()) if not self.capacity else min(
            PRIME, len(tb.played()))
        tab.status.emit("Preparing the movie: %d of %d frames drawn, then "
                        "played at %d fps" % (len(self.images), n,
                                              tb.fps.value()))
        self._next()

    def _refill(self):
        """While a buffered movie plays: the next missing image ahead of
        the one shown drawn, those played dropped."""
        tb = self.tab.time_box
        if not self.filling or not tb.play.isChecked():
            return
        ahead = self._ahead()
        self._trim(ahead)
        p = next((p for p in ahead[:self.capacity] if p not in
                  self.images), None)
        if p is None:                   # full: again once it played on
            self._fill.start()
            return
        self.todo = [p]
        self.tab.tools.hold(True)
        tb.draw_position(p)
        self._poll.start()

    def save(self, path=None):
        """Save movie: the file (and its format) asked unless path is
        given, the images of the positions played (Play frames) drawn
        first where missing, then written at the frame rate (with the 3D
        view on, the 3D view of each). Returns the path or None."""
        tab, tb = self.tab, self.tab.time_box
        exts = [e for e, _ in moviefile.formats()]
        if path is None:
            q = tab._plotted()
            name = re.sub(r"[^A-Za-z0-9_.+-]+", "_", q.label if q else
                          "movie") + exts[0]
            path = tab._file("Save movie", name, moviefile.filters())
            if path is None:
                return None
        if "." + path.rsplit(".", 1)[-1].lower() not in exts:
            path += exts[0]
        tb.play.setChecked(False)
        if tab.mode3d.on() and tab.mode3d.view is not None:
            return movie3d.save(tab, path)      # the 3D view shown
        self.path = path
        ready = self.prepare(done=self._write)
        if ready is True:
            self._write()
        elif ready is False:
            return None
        return path

    def _write(self):
        """The images of all positions played written to the movie file
        (with loop on, LOOPS times in a row); with tracers each image
        repeated to make about 30 frames a second while the tracers move
        over it, as on the screen (from a steady state of the first
        frame, going on from one repetition to the next)."""
        tab, tb = self.tab, self.tab.time_box
        ps = [p for p in tb.played() if p in self.images]
        if not ps:
            return
        loops = moviefile.LOOPS if tb.loop.isChecked() else 1
        seq = ps * loops
        fps, steps = tb.fps.value(), 1
        t = tab.plot.tracers2d
        moving = t is not None and t.valid and t.live and \
            t.tails.axes is not None
        if moving:
            steps = max(1, int(round(1.0 / (FRAME * fps))))
            frames = t.film([(self.images[p], self.fields.get(p))
                             for p in seq], steps)
        else:
            frames = (np.asarray(memoryview(self.images[p])) for p in seq)
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            n = moviefile.write(self.path, frames, fps * steps)
        except (OSError, ValueError) as err:
            tab.status.emit("Cannot write the movie: %s" % err)
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
            if moving:                  # the canvas: its frame again
                tab.canvas.draw_idle()
        tab.status.emit("Movie written to %s (%d frames, %d fps%s%s)" % (
            self.path, n, fps * steps, "; each of the %d positions %d "
            "times, the tracers moving" % (len(ps), steps) if moving
            else "", "; the movie %d times (loop)" % loops if loops > 1
            else ""))

    def show(self, p, check=False):
        """The image of position p on the canvas; False if there is none
        (a change of the plot stops the movie first: Tab2D) or, with
        check, if the plot changed since it was drawn (the slider moved by
        hand)."""
        region = self.images.get(p)
        if region is None or check and self._key() != self.key:
            return False
        canvas = self.tab.canvas
        canvas.restore_region(region)
        if canvas.held:                 # drawing the buffer meanwhile
            canvas.setUpdatesEnabled(True)
        canvas.blit(self.tab.figure.bbox)
        if canvas.held:
            canvas.setUpdatesEnabled(False)
        if self.tab.plot.tracers2d is not None:     # over it, in its field
            self.tab.plot.tracers2d.redrawn(self.fields.get(p))
        if self.snaps.get(p) is not None:
            self.tab.tools.show_snapshot(self.snaps[p])
        return True
