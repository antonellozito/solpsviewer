"""The page of the IMAS tab in the quantity column: the header (where the
entries are, the entry chosen, what it is, its time slice, the tabs) stays
over the scrolling part; under it Scalars (a table: entry and run, in
groups), Profiles (along the midplanes, the targets, the separatrix around
the core and a flux surface) and Entry (what the entry holds and what is
not compared)."""

from solpspy.b2plot import labels
from solpspy.qt import QtGui, QtWidgets, Qt, Signal
from solpspy.scaling import squeezable
from ..timedata.page import OneRow, Part

TABS = (("Scalars", "The values of the summary and divertors IDSs: the "
         "separatrix at the outer midplane, the targets, "
         "the power onto them and the radiated power, against the run's, "
         "computed as B2.5 computes them"),
        ("Profiles", "The fields and fluxes of the entry and of the run "
         "along the midplanes, the targets, the separatrix around the "
         "core and a flux surface"),
        ("Entry", "What the entry holds, and what is not compared"))
HEAD = ("Quantity", "Entry", "Run")


class Item:
    """A pair of the table as the trees list it."""

    def __init__(self, pair):
        self.pair = pair
        self.name = pair.key        # what catalog.components reads
        self.group = pair.group
        self.text = labels.tex_to_plain(pair.description)
        faces = getattr(pair, "arrays", None)
        if faces is not None:
            names = sorted({a for a, _, _ in faces} |
                           ({"fna", "fch"} if pair.electrons else set()))
            self.label = "faces: " + ", ".join(names)
        else:
            terms = ["%s[%s]" % (lab, col) if col else lab
                     for lab, col, _ in pair.run]
            expr = " + ".join(terms) if len(terms) < 4 else \
                "sum of %d %s" % (len(terms), pair.run[0][0])
            if pair.per_volume:
                expr = "(%s) / vol" % expr if len(terms) > 1 else \
                    expr + "/vol"
            if pair.ratio:
                expr += " / " + pair.ratio[0]
            self.label = expr
        self.description = pair.description


class FitText(QtWidgets.QTextBrowser):
    """A text as high as its content: the column scrolls, not the text."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.document().documentLayout().documentSizeChanged.connect(
            self._fit)

    def _fit(self, *_):
        h = int(self.document().size().height()) + 2 * self.frameWidth() \
            + 4
        if h != self.minimumHeight():
            self.setFixedHeight(h)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()


class ImasPage(QtWidgets.QWidget):
    """The page; header: the part over the scrolling one."""

    folder_asked = Signal()
    remote_asked = Signal()
    load_asked = Signal()
    slice_changed = Signal()
    tab_changed = Signal()

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.header = QtWidgets.QWidget()
        hl = QtWidgets.QVBoxLayout(self.header)
        hl.setContentsMargins(0, 4, 0, 4)
        hl.setSpacing(4)
        row = QtWidgets.QHBoxLayout()
        self.root = OneRow()
        self.folder = QtWidgets.QPushButton("Folder…")
        self.folder.setToolTip("Entries in another folder: a folder of "
                               "entries (as IMASDIR) or one entry")
        self.folder.clicked.connect(self.folder_asked)
        self.remote = QtWidgets.QPushButton("Remote…")
        self.remote.clicked.connect(self.remote_asked)
        row.addWidget(QtWidgets.QLabel("Entries in"))
        row.addWidget(self.root, 1)
        row.addWidget(self.folder)
        row.addWidget(self.remote)
        hl.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        self.entries = QtWidgets.QComboBox()
        self.entries.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.entries.setMinimumContentsLength(12)
        self.load = QtWidgets.QPushButton("Load")
        self.load.setToolTip("Read the entry chosen")
        self.load.clicked.connect(self.load_asked)
        row.addWidget(self.entries, 1)
        row.addWidget(self.load)
        hl.addLayout(row)
        self.info = OneRow()
        hl.addWidget(self.info)
        row = QtWidgets.QHBoxLayout()
        self.slice_label = QtWidgets.QLabel("Time slice")
        self.slices = QtWidgets.QComboBox()
        self.slices.currentIndexChanged.connect(
            lambda *_: self.slice_changed.emit())
        row.addWidget(self.slice_label)
        row.addWidget(self.slices, 1)
        hl.addLayout(row)
        self.tabs = QtWidgets.QTabBar()
        self.tabs.setExpanding(True)
        self.tabs.setDrawBase(True)
        for i, (text, tip) in enumerate(TABS):
            self.tabs.addTab(text)
            self.tabs.setTabToolTip(i, tip)
        self.tabs.currentChanged.connect(self._tab)
        hl.addWidget(self.tabs)
        self.set_slices([])

        # the pages under the tabs, only the one of the tab shown (a
        # stacked widget would keep the height of the tallest)
        self.pages = []
        # Scalars
        self.table = QtWidgets.QTableWidget(0, len(HEAD))
        self.table.setHorizontalHeaderLabels(HEAD)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(
            0, QtWidgets.QHeaderView.Stretch)
        for c in range(1, len(HEAD)):
            self.table.horizontalHeader().setSectionResizeMode(
                c, QtWidgets.QHeaderView.ResizeToContents)
        self.scalar_note = QtWidgets.QLabel()
        self.scalar_note.setWordWrap(True)
        w = QtWidgets.QWidget()
        sl = QtWidgets.QVBoxLayout(w)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(self.table, 1)
        sl.addWidget(self.scalar_note)
        self.pages.append(w)
        # Profiles
        w = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(w)
        pl.setContentsMargins(0, 0, 0, 0)
        grid = QtWidgets.QGridLayout()
        self.along_tip = ("Where the profile is taken: the cells (or "
                          "faces) along a midplane, next to a target, on "
                          "the separatrix around the core, or along a flux "
                          "surface; the quantities of the place become "
                          "active")
        self.abscissa_tip = ("The coordinate of the profile; ρₚ where "
                             "both the entry (its equilibrium IDS) and the "
                             "run (rzpsi.dat) know the flux")
        self.along = QtWidgets.QComboBox()
        self.abscissa = QtWidgets.QComboBox()
        self.rho = QtWidgets.QDoubleSpinBox()
        self.rho.setDecimals(3)
        self.rho.setRange(0.5, 1.5)
        self.rho.setSingleStep(0.005)
        self.rho.setValue(1.01)
        self.rho.setKeyboardTracking(False)
        self.rho.setToolTip("rho_p of the flux surface")
        self.rho_label = QtWidgets.QLabel("rho_p")
        grid.addWidget(QtWidgets.QLabel("Along"), 0, 0)
        grid.addWidget(self.along, 0, 1)
        grid.addWidget(self.rho_label, 0, 2)
        grid.addWidget(self.rho, 0, 3)
        grid.addWidget(QtWidgets.QLabel("Coordinate"), 1, 0)
        grid.addWidget(self.abscissa, 1, 1, 1, 3)
        grid.setColumnStretch(1, 1)
        pl.addLayout(grid)
        self.profiles = Part("Field", "profile", settings)
        self.profiles.species.hide()
        self.profiles.view.options.xaxes = False    # Coordinate chooses it
        pl.addWidget(self.profiles)
        self.pages.append(w)
        # Entry
        self.text = FitText()
        self.text.setOpenLinks(False)
        self.pages.append(self.text)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        for w in self.pages:
            lay.addWidget(w)
            squeezable(w)
        self.show_rho(False)
        self.no_entry()
        self._tab(0, emit=False)

    def no_entry(self):
        """Along and Abscissa before an entry is read: say so, inactive."""
        for combo, text in ((self.along, "Load an entry first"),
                            (self.abscissa, "Choose a place first")):
            combo.blockSignals(True)
            combo.clear()
            combo.setPlaceholderText(text)      # shown, not an item
            combo.setCurrentIndex(-1)
            combo.setEnabled(False)
            combo.setToolTip("Load an entry first (Load, above)")
            combo.blockSignals(False)
        self.show_rho(False)

    def _tab(self, i, emit=True):
        for k, w in enumerate(self.pages):
            w.setVisible(k == i)
        if emit:
            self.tab_changed.emit()

    def tab(self):
        return TABS[self.tabs.currentIndex()][0]

    def show_rho(self, on):
        self.rho.setVisible(on)
        self.rho_label.setVisible(on)

    def set_slices(self, times):
        self.slices.blockSignals(True)
        self.slices.clear()
        for k, t in enumerate(times):
            self.slices.addItem("%d: t = %.6g s" % (k, t), k)
        self.slices.setCurrentIndex(max(len(times) - 1, 0))
        self.slices.blockSignals(False)
        on = len(times) > 1
        self.slices.setVisible(on)
        self.slice_label.setVisible(on)

    def slice(self):
        k = self.slices.currentData()
        return int(k) if k is not None else 0

    def set_rows(self, rows, note=""):
        """rows: (quantity, entry, run) texts, or a group title (a str)."""
        self.table.clearSpans()
        self.table.setRowCount(len(rows))
        bold = QtGui.QFont(self.table.font())
        bold.setBold(True)
        for r, row in enumerate(rows):
            if isinstance(row, str):
                item = QtWidgets.QTableWidgetItem(row)
                item.setFont(bold)
                item.setFlags(Qt.ItemIsEnabled)
                self.table.setItem(r, 0, item)
                for c in range(1, len(HEAD)):
                    self.table.setItem(r, c, QtWidgets.QTableWidgetItem(""))
                self.table.setSpan(r, 0, 1, len(HEAD))
                continue
            for c, text in enumerate(row):
                item = QtWidgets.QTableWidgetItem(text)
                if c:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(r, c, item)
        self.table.resizeRowsToContents()
        height = self.table.horizontalHeader().height() + 4 + sum(
            self.table.rowHeight(r) for r in range(len(rows)))
        self.table.setMinimumHeight(min(max(height, 60), 600))
        self.scalar_note.setText(note)

    def fit(self):
        self.profiles.fit()

    def apply_theme(self):
        self.profiles.apply_theme()
