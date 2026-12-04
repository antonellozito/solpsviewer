"""Plot settings of the 2D tab as a dictionary: the quantity, its
species and plot type, every option of the quantity panel, the layers and
the view, what the Run tracing tabs show; kept over Reload run and live
updates."""

from ..panels.layers import ColorButton
from solpspy.qt import QtWidgets, Qt

SKIP = {"search", "play", "slider", "tree", "info", "current", "partial",
        "base", "plasma_species", "vector_species", "wall_species",
        "overlay_species", "choices_box"}
PANELS = __package__.rsplit(".", 1)[0] + ".panels"
VALUES = (ColorButton, QtWidgets.QComboBox, QtWidgets.QAbstractButton,
          QtWidgets.QAbstractSpinBox, QtWidgets.QLineEdit,
          QtWidgets.QListWidget, QtWidgets.QTabBar)


def _widgets(obj, prefix="", seen=None):
    """(path, widget) of the value widgets of obj: its attributes, the
    items of its lists and dicts, the boxes and rows of the panels
    package inside them."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return
    seen.add(id(obj))
    items = obj.items() if isinstance(obj, dict) else enumerate(obj) \
        if isinstance(obj, (list, tuple)) else vars(obj).items()
    for key, w in items:
        if isinstance(key, str) and (key.startswith("_") or key in SKIP):
            continue
        path = "%s%s" % (prefix, key)
        if isinstance(w, VALUES):
            yield path, w
        elif isinstance(w, (list, tuple, dict)) or \
                type(w).__module__.startswith(PANELS):
            yield from _widgets(w, path + ".", seen)


def _get(w):
    if isinstance(w, ColorButton):
        return w.color()
    if isinstance(w, QtWidgets.QComboBox):
        return w.currentText()
    if isinstance(w, QtWidgets.QAbstractButton):
        return w.isChecked() if w.isCheckable() else None
    if isinstance(w, QtWidgets.QAbstractSpinBox):
        return w.value()
    if isinstance(w, QtWidgets.QLineEdit):
        return w.text()
    if isinstance(w, QtWidgets.QTabBar):
        return w.currentIndex()
    return [i for i in range(w.count())
            if w.item(i).checkState() == Qt.Checked]


def _set(w, v):
    w.blockSignals(True)
    if isinstance(w, ColorButton):
        w.set_color(v)
    elif isinstance(w, QtWidgets.QComboBox):
        i = w.findText(v)
        if i >= 0:
            w.setCurrentIndex(i)
        elif w.isEditable():
            w.setEditText(v)
    elif isinstance(w, QtWidgets.QAbstractButton):
        w.setChecked(bool(v))
    elif isinstance(w, QtWidgets.QAbstractSpinBox):
        w.setValue(v)
    elif isinstance(w, QtWidgets.QLineEdit):
        w.setText(v)
    elif isinstance(w, QtWidgets.QTabBar):
        if w.isTabEnabled(v):
            w.setCurrentIndex(v)
    else:
        for i in range(w.count()):
            w.item(i).setCheckState(Qt.Checked if i in v else Qt.Unchecked)
    w.blockSignals(False)


def _values(obj):
    return {p: v for p, v in ((p, _get(w)) for p, w in _widgets(obj))
            if v is not None}


def capture(tab):
    """The plot settings of a Tab2D."""
    panel = tab.quantity
    entry = panel.current is not None and panel.current.source == "entry"
    return {"quantity": tab.wanted.name if tab.wanted else None,
            "entry": [panel.current.name, panel.choices_box.labels()] if
            entry else None,
            "vector": tab.vector_wanted.name if tab.vector_wanted else None,
            "wall": tab.wall_wanted.name if tab.wall_wanted else None,
            "overlay": tab.overlay_wanted.name if tab.overlay_wanted
            else None,
            "species": panel.species.currentText(),
            "vector_species": panel.vector_species.text(),
            "wall_species": panel.wall_species.text(),
            "overlay_species": panel.overlay_species.text(),
            "kind": panel.kind(),
            "seeds": [[float(x), float(y)] for x, y in panel.streams.seeds],
            "view": [float(v) for v in tab.plot.get_view()],
            "panel": _values(panel), "layers": _values(tab.layers.rows),
            "run": tab.run.rundir if tab.run is not None else "",
            "tracing": tab.tracing.capture()}


def restore(tab, st, view=True):
    """Apply plot settings to a Tab2D (one fetch at the end); False if the
    run has no such quantity."""
    panel = tab.quantity
    for obj, values in ((panel, st.get("panel", {})),
                        (tab.layers.rows, st.get("layers", {}))):
        for path, w in _widgets(obj):
            if path in values:
                _set(w, values[path])
    for key in tab.layers.rows:
        tab.layers._emit(key)
    panel.time_box._layout(emit=False)
    tab._tab = panel.time_box.source.currentIndex()
    tab.show_page()                     # the page of the tab restored
    panel.streams.seeds = [tuple(p) for p in st.get("seeds", [])]
    for menu, key in zip(panel.menus(), ("species", "vector_species",
                                         "wall_species", "overlay_species")):
        menu.wanted = st.get(key)
    tab._set_quantities()
    if st.get("tracing"):               # what the Run tracing tabs show
        tab.tracing.restore(st["tracing"])
    if panel.time_box.page() is not None:   # no quantity plotted there
        if view and st.get("view"):
            tab.plot.set_view(st["view"])
        return True
    extra = [kind for kind in ("vector", "wall") if st.get(kind)]
    for kind in extra:
        panel.select_extra(kind, st[kind])
    q = st.get("quantity")
    if st.get("entry"):                 # a quantity with choices
        ok = panel.select_entry(*st["entry"])
    else:
        ok = panel.select(q) if q else bool(extra) or panel.select("te")
    panel.set_kind(st.get("kind"))
    panel._kind_changed()
    if st.get("overlay"):               # over the plasma plot
        panel.select_extra("overlay", st["overlay"])
    if view and st.get("view"):
        tab.plot.set_view(st["view"])
    return ok
