"""Lines of sight panel: the lines of sight a device page draws on the 2D
plot (DeviceHost.show_lines), above the layers while its tab is shown, as
the layers are, by the kind of each measurement (look kind): "lines", a row
drawn or not with its name, the colour, width and line style of its lines;
"points", the same row for the places where its channels measured, their
colour, marker size and marker; "both", the row of its lines and under it
one for its places (drawn or not). It lists only what the page draws now."""

from solpspy.qt import QtWidgets, Signal
from .glyphs import LineStyleChooser, MarkerChooser, SizeChooser, \
    WidthChooser
from .layers import ColorButton, MARKER_SIZES, _narrow

LOOK = {"show": True, "colour": "#000000", "width": 1.0, "style": "-",
        "points": True, "marker": "o", "marker_colour": "#000000",
        "marker_size": 4.0, "kind": "lines"}


class SightLinesPanel(QtWidgets.QGroupBox):
    """changed(key, look) after a change of the look of a measurement."""

    changed = Signal(str, object)

    def __init__(self, parent=None):
        super().__init__("Lines of sight", parent)
        self.rows = {}
        self.keys = []
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.body = QtWidgets.QWidget()
        outer.addWidget(self.body)
        self.grid = None
        self.hide()

    def set_items(self, items):
        """items: [(key, name, look {LOOK keys})], in the order shown;
        built again only when the keys or which have places change, else
        the looks set."""
        keys = [(k, look.get("kind", "lines")) for k, _, look in items]
        if keys != self.keys:
            self._build(items)
            self.keys = keys
        for key, _, look in items:
            self._show(key, {**LOOK, **look})
        self.setVisible(bool(items))

    def _build(self, items):
        old = self.body
        self.body = QtWidgets.QWidget()
        self.layout().replaceWidget(old, self.body)
        old.deleteLater()
        grid = QtWidgets.QGridLayout(self.body)
        grid.setContentsMargins(6, 6, 4, 6)     # as the layers
        grid.setHorizontalSpacing(4)
        grid.setColumnStretch(2, 1)
        grid.setColumnStretch(3, 1)
        self.rows, r = {}, 0
        for key, name, look in items:
            kind = look.get("kind", "lines")
            row = {"show": QtWidgets.QCheckBox(name)}
            emit = (lambda *_, k=key: self._emit(k))
            lines = []
            if kind != "points":        # its lines of sight
                row["show"].setToolTip("Its lines of sight (those of the "
                                       "channels read)")
                row.update(colour=ColorButton(), width=WidthChooser(1.0),
                           style=LineStyleChooser("-"))
                row["colour"].setToolTip("Colour of the lines")
                lines.append((row["show"], row["colour"], row["width"],
                              row["style"]))
            if kind != "lines":         # the places of its channels
                if kind == "points":
                    first = row["show"]
                    first.setToolTip("Where its channels measured")
                else:                   # its box under the name above
                    box = row["points"] = QtWidgets.QCheckBox("points")
                    box.setToolTip("Where its channels measured")
                    first = QtWidgets.QWidget()
                    lay = QtWidgets.QHBoxLayout(first)
                    st = box.style()
                    lay.setContentsMargins(
                        st.pixelMetric(st.PixelMetric.PM_IndicatorWidth) +
                        st.pixelMetric(st.PixelMetric.PM_CheckBoxLabelSpacing),
                        0, 0, 0)
                    lay.addWidget(box)
                row.update(marker_colour=ColorButton(),
                           size=SizeChooser(4.0, (2, 3) + MARKER_SIZES,
                                            "Marker size (pt)"),
                           marker=MarkerChooser("o"))
                row["marker_colour"].setToolTip("Colour of the places")
                lines.append((first, row["marker_colour"], row["size"],
                              row["marker"]))
            for widgets in lines:
                for c, w in enumerate(widgets):
                    if c >= 2:
                        _narrow(w)
                    grid.addWidget(w, r, c)
                widgets[1].changed.connect(emit)
                widgets[2].valueChanged.connect(emit)
                widgets[3].currentIndexChanged.connect(emit)
                r += 1
            for k in ("show", "points"):
                if k in row:
                    row[k].toggled.connect(emit)
            self.rows[key] = row

    def _show(self, key, look):
        row = self.rows[key]
        for w in row.values():
            w.blockSignals(True)
        row["show"].setChecked(bool(look["show"]))
        if "colour" in row:
            row["colour"].set_color(look["colour"])
            row["width"].setValue(look["width"])
            row["style"].setCurrentIndex(max(row["style"].findData(
                look["style"]), 0))
        if "points" in row:
            row["points"].setChecked(bool(look["points"]))
        if "marker" in row:
            row["marker_colour"].set_color(look["marker_colour"])
            row["size"].setValue(look["marker_size"])
            row["marker"].setCurrentIndex(max(row["marker"].findData(
                look["marker"]), 0))
        for w in row.values():
            w.blockSignals(False)
        self._enable(key)

    def _enable(self, key):
        row = self.rows[key]
        on = row["show"].isChecked()
        places = on and (row["points"].isChecked() if "points" in row
                         else True)
        for k, w in row.items():
            if k in ("marker_colour", "size", "marker"):
                w.setEnabled(places)
            elif k != "show":
                w.setEnabled(on)

    def look(self, key):
        row = self.rows[key]
        out = {"show": row["show"].isChecked()}
        if "colour" in row:
            out.update(colour=row["colour"].color(),
                       width=row["width"].value(),
                       style=row["style"].currentData())
        if "marker" in row:
            out.update(points=row["points"].isChecked() if "points" in row
                       else True,
                       marker_colour=row["marker_colour"].color(),
                       marker_size=row["size"].value(),
                       marker=row["marker"].currentData())
        return out

    def _emit(self, key):
        self._enable(key)
        self.changed.emit(key, self.look(key))
