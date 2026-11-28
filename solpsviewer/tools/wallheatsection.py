"""Wall heat section of the quantity column (opened with Wall heat, at the
right of Camera): Apply (b2plot computes the temperatures of the B2.5 wall
elements for these settings), under it the table of the two quantities
(greyed out until computed), Surface temperature and IR radiance, one
clicked shown as the wall quantity (2D: the mean over the tile tops; the
3D view: along the tiles, with their gaps and tilts), clicked again
cleared; the discharge (steady, or the loads of the final state held for
a time from a start temperature, then a cool-down without load, the
temperatures at the end of the load or of the cool-down), the IR band,
the data of the B2.5 wall elements in a table (by EIRENE surface or one
by one: material, thickness, backplate temperature, cooling and its
conductance, toroidal tiles, their gap and tilt; the elements of the rows
selected highlighted on the plot) and the summary (the hottest point, the
powers on the wall)."""

from solpspy.qt import QtCore, QtGui, QtWidgets, Qt
from solpspy import theme
from ..panels.layers import left_form
from solpspy.scaling import squeezable
from . import wallheat
from .camerasection import _spin
from .sections import _button, _text

COLUMNS = (("Material", "material"), ("Thickness (mm)", "thickness"),
           ("Backplate (K)", "tback"), ("Cooling", "cooling"),
           ("Cooling conductance (W m⁻² K⁻¹)", "conductance"),
           ("Toroidal tiles", "sectors"), ("Gap (mm)", "gap"),
           ("Toroidal tilt (°)", "tilt"))
MM = ("thickness", "gap")       # shown in mm, kept in m
# the quantities shown, in the rows of their table
SHOWN = ((wallheat.TEMPERATURE, "Surface temperature (K)"),
         (wallheat.RADIANCE, "IR radiance (W m⁻² sr⁻¹)"))
BY = (("EIRENE surface", "surface"), ("Element", "element"))


class _Header(QtWidgets.QHeaderView):
    """The column titles, those of the columns that no row can edit drawn
    as disabled (grey, as the theme draws disabled widgets)."""

    def __init__(self, parent=None):
        super().__init__(Qt.Horizontal, parent)
        self.grey = set()

    def paintSection(self, painter, rect, index):
        if index not in self.grey:
            super().paintSection(painter, rect, index)
            return
        opt = QtWidgets.QStyleOptionHeader()
        self.initStyleOptionForIndex(opt, index)
        opt.rect = rect
        opt.state &= ~QtWidgets.QStyle.State_Enabled
        painter.save()
        self.style().drawControl(QtWidgets.QStyle.CE_Header, opt, painter,
                                 self)
        painter.restore()


class _Quantities(QtWidgets.QTableWidget):
    """The table of the quantities shown: as tall as its title and its
    rows in the fonts and sizes of the moment (the style sheet and the
    scaling come after it is made), the title on the left."""

    def __init__(self, rows, parent=None):
        super().__init__(len(rows), 1, parent)
        self.setHorizontalHeaderLabels(["Wall heat quantity"])
        self.horizontalHeader().setDefaultAlignment(Qt.AlignLeft |
                                                    Qt.AlignVCenter)
        self.horizontalHeader().setStretchLastSection(True)
        self.verticalHeader().hide()
        self.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                           QtWidgets.QSizePolicy.Fixed)
        for r, text in enumerate(rows):
            self.setItem(r, 0, QtWidgets.QTableWidgetItem(text))

    def _height(self):
        self.resizeRowsToContents()
        return (self.horizontalHeader().sizeHint().height() +
                self.verticalHeader().length() + 2 * self.frameWidth())

    def sizeHint(self):
        return QtCore.QSize(super().sizeHint().width(), self._height())

    def minimumSizeHint(self):
        return QtCore.QSize(super().minimumSizeHint().width(),
                            self._height())

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QtCore.QEvent.FontChange,
                            QtCore.QEvent.StyleChange):
            self.updateGeometry()


class WallHeatSection(QtWidgets.QGroupBox):
    """The widgets of the section (WallHeatTool drives them)."""

    def __init__(self, owner, parent=None):
        super().__init__("Wall heat", parent)
        self.owner = owner
        self.rows = []                  # the elements of each table row
        self.apply = _button("Apply", "Compute the temperatures of the "
                             "wall elements for these settings; then show "
                             "the surface temperature or the IR radiance "
                             "(the table under it)", owner.apply)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.apply)
        top.addStretch(1)
        self.quantities = _Quantities([text for _, text in SHOWN])
        self.quantities.setToolTip("Click one to show it as the wall "
                                   "quantity (2D: its mean over the tile "
                                   "tops; the 3D view: along the tiles), "
                                   "again to clear it; greyed out until "
                                   "Apply computed them")
        self.quantities.cellClicked.connect(
            lambda r, _c: owner.pick(SHOWN[r][0]))
        self.set_computed(False)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems(["Steady", "Held"])
        self.mode.setToolTip("Steady: the steady state under the loads of "
                             "the final state; Held: the loads held for a "
                             "time from a start temperature, then a "
                             "cool-down without load")
        self.hold = _spin(0, 1e5, 5.0, 1, 2, " s", "How long the loads "
                          "are held")
        self.tstart = _spin(0, 5000, 300.0, 10, 1, " K", "Temperature at "
                            "the start (0: the backplate temperature of "
                            "each element)")
        self.cool = _spin(0, 1e5, 0.0, 1, 2, " s", "Cool-down without load "
                          "after the loads (radiation and the back contact)")
        self.show = QtWidgets.QComboBox()
        self.show.addItems(["end of the load", "end of the cool-down"])
        self.show.setToolTip("Time of the temperatures shown")
        self.band = QtWidgets.QComboBox()
        for name, a, b in wallheat.PRESETS:
            self.band.addItem(name, (a, b))
        self.band.addItem("Own band", None)
        self.band.setToolTip("Spectral band of the IR radiance")
        self.lam1 = _spin(0.1, 100, 3.0, 0.1, 2, " µm", "Shortest "
                          "wavelength of the band")
        self.lam2 = _spin(0.1, 100, 5.0, 0.1, 2, " µm", "Longest "
                          "wavelength of the band")
        self.by = QtWidgets.QComboBox()
        for text, key in BY:
            self.by.addItem(text, key)
        self.by.setToolTip("Rows of the table: the elements of an EIRENE "
                           "surface, or one by one")
        self.table = QtWidgets.QTableWidget(0, len(COLUMNS))
        self.header = _Header(self.table)
        self.table.setHorizontalHeader(self.header)
        self.table.setHorizontalHeaderLabels([c for c, _ in COLUMNS])
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectRows)
        self.table.setToolTip("Data of the wall elements of each row (a "
                              "value is blank where they differ); the "
                              "elements of the rows selected are "
                              "highlighted on the plot")
        self.table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.Interactive)     # sized by fill
        self.table.setMinimumHeight(160)
        form = left_form(None)
        row = QtWidgets.QHBoxLayout()
        for label, w in (("Discharge", self.mode), ("for", self.hold),
                         ("from", self.tstart)):
            if label != "Discharge":
                row.addWidget(QtWidgets.QLabel(label))
            row.addWidget(w, 1)
        form.addRow("Discharge", row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Cool-down"))
        row.addWidget(self.cool, 1)
        row.addWidget(QtWidgets.QLabel("shown at the"))
        row.addWidget(self.show, 1)
        form.addRow(row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("IR band"))
        row.addWidget(self.band, 2)
        row.addWidget(self.lam1, 1)
        row.addWidget(self.lam2, 1)
        form.addRow(row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Elements by"))
        row.addWidget(self.by, 1)
        row.addStretch(1)
        form.addRow(row)
        self.text = _text()
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.quantities)
        lay.addLayout(form)
        lay.addWidget(self.table, 1)
        lay.addWidget(self.text)
        squeezable(self)
        self.mode.currentIndexChanged.connect(self._held)
        self.cool.valueChanged.connect(self._held)
        self.band.currentIndexChanged.connect(self._band)
        self.by.currentIndexChanged.connect(lambda *_: owner.fill())
        self.table.itemSelectionChanged.connect(self._selected)
        self._held()
        self._band()

    def set_computed(self, on):
        """The table of the quantities free once Apply computed them, else
        greyed out (its text in the grey of the theme: the style sheet
        keeps the text colour of disabled tables)."""
        t = self.quantities
        t.setEnabled(on)
        grey = QtGui.QBrush(QtGui.QColor(
            theme.COLORS[theme.name()]["disabled_text"]))
        for r in range(t.rowCount()):
            t.item(r, 0).setData(Qt.ForegroundRole, None if on else grey)
        if not on:
            self.mark(None)

    def mark(self, q):
        """The row of the wall quantity q shown selected, none if q is not
        one of them."""
        t = self.quantities
        t.blockSignals(True)
        t.clearSelection()
        for r, (qq, _) in enumerate(SHOWN):
            if q is qq:
                t.selectRow(r)
        t.blockSignals(False)

    def _held(self, *_):
        held = self.mode.currentIndex() == 1
        for w in (self.hold, self.tstart, self.cool):
            w.setEnabled(held)
        self.show.setEnabled(held and self.cool.value() > 0)

    def _band(self, *_):
        """A preset band sets the wavelengths, Own band frees them."""
        band = self.band.currentData()
        for w, v in zip((self.lam1, self.lam2), band or (None, None)):
            if v is not None:
                w.blockSignals(True)
                w.setValue(v)
                w.blockSignals(False)
        for w in (self.lam1, self.lam2):
            w.setEnabled(band is None)

    def options(self, opts):
        """The options of the widgets into opts (wallheat.Options)."""
        opts.mode = self.mode.currentIndex()
        opts.show = self.show.currentIndex()
        opts.hold = self.hold.value()
        opts.tstart = self.tstart.value()
        opts.cool = self.cool.value()
        a, b = self.lam1.value(), self.lam2.value()
        opts.lambda1, opts.lambda2 = min(a, b), max(a, b)
        opts.gyro = 1           # the ions on their orbits, as many as
        return opts             # b2plot takes by default

    def fill(self, settings, rows):
        """The table: rows [(key, members)] of the elements of settings."""
        t = self.table
        t.blockSignals(True)
        t.clearSelection()
        t.setRowCount(len(rows))
        self.rows = [members for _, members in rows]
        grey = QtGui.QBrush(QtGui.QColor(
            theme.COLORS[theme.name()]["disabled_text"]))
        free_cols = set()               # columns some row can edit
        wide = {}                       # the combo boxes: their columns
        for r, (_, members) in enumerate(rows):
            cooling = wallheat.common(settings, members, "cooling")
            tiles = wallheat.common(settings, members, "sectors")
            for c, (_, name) in enumerate(COLUMNS):
                if name in ("material", "cooling"):
                    box = QtWidgets.QComboBox()
                    box.addItems(wallheat.MATERIALS + ("none",) if
                                 name == "material" else wallheat.COOLING)
                    v = wallheat.common(settings, members, name)
                    v = "none" if v == "" else v
                    if v is None:
                        box.insertItem(0, "")
                        box.setCurrentIndex(0)
                    else:
                        if box.findText(v) < 0:
                            box.addItem(v)
                        box.setCurrentText(v)
                    box.currentTextChanged.connect(
                        lambda text, m=members, n=name:
                        self.owner.edited(m, n, text))
                    t.setCellWidget(r, c, box)
                    wide[c] = max(wide.get(c, 0), box.sizeHint().width())
                    free_cols.add(c)
                    continue
                v = wallheat.common(settings, members, "contact" if
                            name == "conductance" else name)
                text = "" if v is None else (
                    "%g" % (v * 1e3) if name in MM else "%g" % v)
                item = QtWidgets.QTableWidgetItem(text)
                item.setData(Qt.UserRole, (members, name))
                free = (cooling == "active" if name == "conductance" else
                        tiles is not None and tiles > 0 if name == "gap"
                        else True)
                if name == "gap" and free:
                    item.setToolTip("At least %g mm with tiles" % (
                        wallheat.GAP_MIN * 1e3))
                if free:
                    free_cols.add(c)
                else:                   # greyed out, not editable
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                    item.setForeground(grey)
                t.setItem(r, c, item)
        self.header.grey = set(range(len(COLUMNS))) - free_cols
        self.header.viewport().update()
        t.resizeColumnsToContents()
        for c, w in wide.items():       # not covering the next column
            t.setColumnWidth(c, max(t.columnWidth(c), w))
        t.blockSignals(False)
        self.owner.highlight([])

    def connect_table(self):
        self.table.itemChanged.connect(self._item)

    def _item(self, item):
        data = item.data(Qt.UserRole)
        if not data or not item.text().strip():
            return
        members, name = data
        try:
            v = float(item.text())
        except ValueError:
            return
        self.owner.edited(members, name, v * 1e-3 if name in MM else v)

    def _selected(self):
        """The elements of the rows selected, highlighted on the plot."""
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        self.owner.highlight([k for r in rows if r < len(self.rows)
                              for k in self.rows[r]])

    def settings(self):
        return dict(mode=self.mode.currentIndex(),
                    show=self.show.currentIndex(), hold=self.hold.value(),
                    tstart=self.tstart.value(), cool=self.cool.value(),
                    band=self.band.currentIndex(), lam1=self.lam1.value(),
                    lam2=self.lam2.value(), by=self.by.currentIndex())

    def restore(self, d):
        for w, key in ((self.mode, "mode"), (self.show, "show"),
                       (self.by, "by"), (self.band, "band")):
            if key in d and 0 <= int(d[key]) < w.count():
                w.setCurrentIndex(int(d[key]))
        for w, key in ((self.hold, "hold"), (self.tstart, "tstart"),
                       (self.cool, "cool"), (self.lam1, "lam1"),
                       (self.lam2, "lam2")):
            if key in d:
                w.setValue(float(d[key]))
        self._band()
