"""Save plot: output format (png, jpg, eps, pdf, svg),
content type (vector or raster), resolution, colour space (rgb, cmyk,
gray) and export theme (light or dark). Vector output keeps the drawing;
raster output is the figure rendered at the resolution, written as an
image or wrapped in a PDF, EPS or SVG file; an image rendered elsewhere
(the 3D view) is written the same way (save_image)."""

import base64
import io
import os

import numpy as np
from matplotlib import colors as mcolors
from matplotlib.figure import Figure

from solpspy.scaling import Scaled
from solpspy.qt import QtCore, QtGui, QtWidgets

FORMATS = ("png", "jpg", "eps", "pdf", "svg")
VECTOR = ("eps", "pdf", "svg")
FILTERS = {"png": "PNG image (*.png)", "jpg": "JPEG image (*.jpg)",
           "eps": "EPS file (*.eps)", "pdf": "PDF file (*.pdf)",
           "svg": "SVG file (*.svg)"}


def defaults(fmt="png"):
    fmt = "jpg" if fmt == "jpeg" else fmt if fmt in FORMATS else "png"
    return dict(format=fmt, content="vector" if fmt in VECTOR else "raster",
                dpi=600, color="rgb")


class PrintDialog(Scaled, QtWidgets.QDialog):
    """The options of Save plot; options() after Export. vector False:
    raster content only (an image rendered elsewhere)."""

    def __init__(self, dark=False, parent=None, title="Save plot",
                 vector=True):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.vector = vector
        d = defaults()
        lay = QtWidgets.QGridLayout(self)
        lay.setContentsMargins(18, 14, 18, 14)
        lay.setHorizontalSpacing(10)
        lay.setVerticalSpacing(9)
        self.format = QtWidgets.QComboBox()
        self.format.addItems(FORMATS)
        self.content = QtWidgets.QComboBox()
        self.dpi = QtWidgets.QLineEdit(str(d["dpi"]))
        self.color = QtWidgets.QComboBox()
        self.theme = QtWidgets.QComboBox()
        self.theme.addItems(["light", "dark"])
        self.theme.setCurrentIndex(1 if dark else 0)
        for row, (text, w) in enumerate((
                ("Output format", self.format), ("Content type", self.content),
                ("Resolution", self.dpi), ("Color space", self.color),
                ("Export theme", self.theme))):
            lay.addWidget(QtWidgets.QLabel(text), row, 0)
            lay.addWidget(w, row, 1)
        lay.addWidget(QtWidgets.QLabel("dpi"), 2, 2)
        buttons = QtWidgets.QHBoxLayout()
        ok = QtWidgets.QPushButton("Export")
        close = QtWidgets.QPushButton("Close")
        ok.clicked.connect(self._accept)
        close.clicked.connect(self.reject)
        buttons.addStretch(1)
        buttons.addWidget(ok)
        buttons.addWidget(close)
        lay.addLayout(buttons, 5, 0, 1, 3)
        self.format.currentTextChanged.connect(lambda *_: self._refresh(True))
        self.content.currentTextChanged.connect(lambda *_: self._refresh())
        self._refresh(True)
        self.scaled()

    def _refresh(self, format_changed=False):
        """Choices allowed by the format."""
        fmt = self.format.currentText()
        contents = ["vector", "raster"] if fmt in VECTOR and self.vector \
            else ["raster"]
        colors = ["rgb", "gray"] if fmt == "svg" else ["rgb", "cmyk", "gray"]
        content = contents[0] if format_changed else \
            self.content.currentText()
        color = self.color.currentText() or "rgb"
        for combo, items, value in ((self.content, contents, content),
                                    (self.color, colors, color)):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(items)
            combo.setCurrentText(value if value in items else items[0])
            combo.blockSignals(False)
        vector = self.content.currentText() == "vector"
        if vector:
            self.dpi.setText("vector")
        elif self.dpi.text() == "vector":
            self.dpi.setText(str(defaults()["dpi"]))
        self.dpi.setEnabled(not vector)

    def _accept(self):
        if self.content.currentText() != "vector":
            try:
                float(self.dpi.text())
            except ValueError:
                QtWidgets.QMessageBox.warning(
                    self, self.windowTitle(), "Resolution must be a number of "
                    "dpi.")
                return
        self.accept()

    def options(self):
        vector = self.content.currentText() == "vector"
        return dict(format=self.format.currentText(),
                    content=self.content.currentText(),
                    dpi=defaults()["dpi"] if vector else max(
                        72, int(round(float(self.dpi.text())))),
                    color=self.color.currentText(),
                    theme=self.theme.currentText())


def with_suffix(path, fmt):
    stem, ext = os.path.splitext(path)
    return path if ext.lower() == "." + fmt else stem + "." + fmt


def save(figure, path, options):
    """Write figure with the options of the dialog (the theme already
    applied; grey vector output changes the colours of the figure, which
    the caller draws again); returns a note on what could not be
    honoured, or ""."""
    fmt, content = options["format"], options["content"]
    color, dpi = options["color"], int(options["dpi"])
    if content == "vector" and fmt in VECTOR:
        note = _vector_colors(figure, color)
        figure.savefig(path, format=fmt, dpi=dpi,
                       facecolor=figure.get_facecolor())
        return note
    image, note = _raster(figure, fmt, color, dpi)
    _write(image, path, fmt, dpi)
    return note


def save_image(image, path, options):
    """Write an image rendered elsewhere (QImage, e.g. the 3D view) with
    the options of the dialog: its colour space, the format (PDF, EPS and
    SVG hold the image), the resolution; returns a note on what could not
    be honoured, or ""."""
    fmt, dpi = options["format"], int(options["dpi"])
    image = QtGui.QImage(image)
    per_m = int(round(dpi / 0.0254))
    image.setDotsPerMeterX(per_m)
    image.setDotsPerMeterY(per_m)
    image, note = _colours(image, fmt, options["color"])
    _write(image, path, fmt, dpi)
    return note


def _write(image, path, fmt, dpi):
    if fmt in ("png", "jpg"):
        if not image.save(path, "JPG" if fmt == "jpg" else "PNG"):
            raise OSError("cannot write %s" % path)
    elif fmt == "svg":
        _svg_with_image(image, path)
    else:
        _wrapped(image, path, fmt, dpi)


def save_pages(figures, path, options):
    """Pages with the options of the dialog: a PDF holds all pages, other
    formats get one file per page (name_p2.png, ...). Returns the files
    and a note."""
    fmt, notes = options["format"], set()
    if fmt == "pdf" and len(figures) > 1:
        from matplotlib.backends.backend_pdf import PdfPages
        dpi = int(options["dpi"])
        with PdfPages(path) as pdf:
            for fig in figures:
                if options["content"] == "vector":
                    notes.add(_vector_colors(fig, options["color"]))
                    pdf.savefig(fig, dpi=dpi, facecolor=fig.get_facecolor())
                else:
                    image, note = _raster(fig, fmt, options["color"], dpi)
                    notes.add(note)
                    pdf.savefig(_image_figure(image, dpi), dpi=dpi,
                                pad_inches=0.0)
        return [path], " ".join(sorted(n for n in notes if n))
    files = []
    stem, ext = os.path.splitext(path)
    for i, fig in enumerate(figures):
        name = path if i == 0 else "%s_p%d%s" % (stem, i + 1, ext)
        notes.add(save(fig, name, options))
        files.append(name)
    return files, " ".join(sorted(n for n in notes if n))


def _vector_colors(figure, color):
    if color == "gray":
        _grayscale(figure)
    return "CMYK vector export is not supported; RGB colours written." \
        if color == "cmyk" else ""


def _raster(figure, fmt, color, dpi):
    """The figure rendered at dpi in the colour space: (QImage, note)."""
    buf = io.BytesIO()
    figure.savefig(buf, format="png", dpi=dpi,
                   facecolor=figure.get_facecolor())
    return _colours(QtGui.QImage.fromData(buf.getvalue()), fmt, color)


def _colours(image, fmt, color):
    """The image in the colour space: (QImage, note)."""
    note = ""
    if color == "gray":
        image = image.convertToFormat(QtGui.QImage.Format_Grayscale8)
    elif color == "cmyk":
        cmyk = getattr(QtGui.QImage.Format, "Format_CMYK8888", None)
        converted = image.convertToFormat(cmyk) if cmyk is not None and \
            fmt == "eps" else None
        if converted is None or converted.isNull():
            note = "CMYK is not supported for this format; RGB colours " \
                "written."
        else:
            image = converted
    return image, note


def _rgba(image):
    image = image.convertToFormat(QtGui.QImage.Format_RGBA8888)
    bits = image.constBits()
    a = np.frombuffer(bits, np.uint8, count=image.sizeInBytes())
    return a.reshape(image.height(), image.bytesPerLine())[
        :, :4 * image.width()].reshape(image.height(), image.width(),
                                       4).copy()


def _svg_with_image(image, path):
    """A self-contained SVG file with the image embedded."""
    data = QtCore.QByteArray()
    buf = QtCore.QBuffer(data)
    buf.open(QtCore.QIODevice.WriteOnly)
    image.save(buf, "PNG")
    buf.close()
    w, h = max(image.width(), 1), max(image.height(), 1)
    with open(path, "w") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n'
                '<svg xmlns="http://www.w3.org/2000/svg" version="1.1" '
                'width="%d" height="%d" viewBox="0 0 %d %d">\n'
                '  <image width="%d" height="%d" href="data:image/png;'
                'base64,%s"/>\n</svg>\n' % (
                    w, h, w, h, w, h,
                    base64.b64encode(bytes(data)).decode("ascii")))


def _image_figure(image, dpi):
    """A figure of the size of the image with the image as its content."""
    rgba = _rgba(image)
    h, w = rgba.shape[:2]
    fig = Figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(rgba)
    ax.set_axis_off()
    return fig


def _wrapped(image, path, fmt, dpi):
    """The image as the only content of a PDF or EPS page."""
    fig = _image_figure(image, dpi)
    fig.savefig(path, format=fmt, dpi=dpi, facecolor=fig.get_facecolor(),
                pad_inches=0.0)


def _gray(value):
    try:
        r, g, b, a = mcolors.to_rgba(value)
    except ValueError:
        return value
    v = 0.299 * r + 0.587 * g + 0.114 * b
    return (v, v, v, a)


def _gray_array(value):
    try:
        a = np.array(mcolors.to_rgba_array(value), float)
    except ValueError:
        return value
    if a.size:
        a[:, :3] = (a[:, :3] @ np.array([0.299, 0.587, 0.114]))[:, None]
    return a


def _grayscale(figure):
    """The colours of a figure as grey levels."""
    figure.set_facecolor(_gray(figure.get_facecolor()))
    for t in figure.texts:
        t.set_color(_gray(t.get_color()))
    for ax in figure.axes:
        ax.set_facecolor(_gray(ax.get_facecolor()))
        for item in [ax.title, ax.xaxis.label, ax.yaxis.label] + \
                list(ax.texts) + ax.get_xticklabels() + ax.get_yticklabels():
            item.set_color(_gray(item.get_color()))
        for spine in ax.spines.values():
            spine.set_color(_gray(spine.get_edgecolor()))
        for line in ax.lines:
            line.set_color(_gray(line.get_color()))
        for a in list(ax.patches) + list(ax.collections):
            mapped = getattr(a, "get_array", lambda: None)() is not None \
                and getattr(a, "colors", None) is None
            if mapped:              # colours from a colour map
                a.set_cmap("gray")
                continue
            for get, put in (("get_facecolor", "set_facecolor"),
                             ("get_edgecolor", "set_edgecolor")):
                if hasattr(a, get):
                    getattr(a, put)(_gray_array(getattr(a, get)()))
        for image in ax.images:
            image.set_cmap("gray")
