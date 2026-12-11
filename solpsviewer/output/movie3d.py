"""Save movie with the 3D view on: the 3D view of each position played
(Play frames of the time box; with loop on, all of them LOOPS times in a
row), read and drawn in turn and taken once the view shows it; with
tracers, taken about 30 times a second of the movie while they move (from
a steady state of the first frame, blended from one frame to the next as
on the screen, going on from one repetition to the next). The images go
to the file as they are taken (none kept)."""

import time

from ..qt import QtCore, QtWidgets, Qt
from ..tools.tracers import FRAME
from . import moviefile

WAIT = 300.0                    # s at most for the frames of a position


def _wait(cond, timeout):
    """Events processed (not the mouse and keys) until cond() or the
    timeout; cond()."""
    end = time.monotonic() + timeout
    loop = QtCore.QEventLoop()
    timer = QtCore.QTimer()
    timer.setInterval(10)
    timer.timeout.connect(lambda: loop.quit() if cond() or
                          time.monotonic() > end else None)
    timer.start()
    if not cond():
        loop.exec(QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
    timer.stop()
    return cond()


def _images(tab, positions, steps, moving, missed):
    """The images of the 3D view (RGB arrays): each position set on the
    slider, steps images once the view shows it, the tracers moved by a
    FRAME before each; missed gets the position not shown in time (the
    images stop there)."""
    tb, view = tab.time_box, tab.mode3d.view
    for k, p in enumerate(positions):
        tb.pos.setValue(p)
        if not _wait(tb.ready, WAIT):
            missed.append(p)
            return
        if k == 0 and moving:           # as if that frame had lasted
            view.scene.restart(True)
        for _ in range(steps):
            if moving:
                view.scene.step(FRAME)
            yield view.grab()


def save(tab, path):
    """The movie of the 3D view written to path at the frame rate of the
    time box; path, or None if nothing was written."""
    tb, view = tab.time_box, tab.mode3d.view
    loops = moviefile.LOOPS if tb.loop.isChecked() else 1
    positions = tb.played() * loops
    if not tab._shown():
        tab.status.emit("Movie not saved: nothing plotted")
        return None
    fps, back, paused = tb.fps.value(), tb.pos.value(), view.paused
    moving = view.scene.tracers is not None and not paused
    steps = max(1, int(round(1.0 / (FRAME * fps)))) if moving else 1
    missed = []
    view.set_paused(True)               # moved here, not by the clock
    QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        n = moviefile.write(path, _images(tab, positions, steps, moving,
                                          missed), fps * steps)
    except (OSError, ValueError) as err:
        tab.status.emit("Cannot write the movie: %s" % err)
        return None
    finally:
        QtWidgets.QApplication.restoreOverrideCursor()
        view.set_paused(paused)
        tb.pos.setValue(back)
    if not n:
        tab.status.emit("Movie not saved: position %d not drawn in %d s" % (
            missed[0] if missed else positions[0], WAIT))
        return None
    tab.status.emit("Movie of the 3D view written to %s (%d frames, %d fps"
                    "%s%s%s)" % (path, n, fps * steps, "; each of the %d "
                                 "positions %d times, the tracers moving" % (
                                     len(positions) // loops, steps) if
                                 moving else "", "; the movie %d times "
                                 "(loop)" % loops if loops > 1 else "",
                                 "; stopped at position %d, not drawn in "
                                 "%d s" % (missed[0], WAIT) if missed
                                 else ""))
    return path
