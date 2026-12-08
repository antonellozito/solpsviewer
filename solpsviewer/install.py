"""The build of pip install, named by pyproject.toml of the repository:
pip install <clone> puts the package into that Python with the Fortran
kernels built for it (kernels.build; without a Fortran compiler or numpy
the Python versions are used), pip install -e <clone> runs the clone
itself and builds the kernels there; both install or update the data
libraries of the devices asked for (--config-settings devices=AUG) in
that Python (libraries). The hooks of PEP 517 and PEP 660, standard
library only: nothing is downloaded for the build itself."""

import base64
import csv
import hashlib
import io
import os
import sys
import sysconfig
import tarfile
import tempfile
import zipfile

from . import __version__, environment, libraries, solps
from .kernels import build as kernels_build
from .kernels import tag as kernels_tag

HERE = os.path.dirname(os.path.realpath(__file__))
TOP = os.path.dirname(HERE)
DIST = "solpsviewer-" + __version__
INFO = DIST + ".dist-info"
SUMMARY = "The graphical interface of SOLPS-ITER runs"
ENTRY = "[console_scripts]\nsolpsviewer = solpsviewer.launch:main\n"
SDIST = ("pyproject.toml", "README.md", "requirements.txt", "bin", "docs",
         "solpsviewer")


def get_requires_for_build_wheel(config_settings=None):
    return []


get_requires_for_build_editable = get_requires_for_build_wheel
get_requires_for_build_sdist = get_requires_for_build_wheel


def _metadata():
    lines = ["Metadata-Version: 2.1", "Name: solpsviewer",
             "Version: " + __version__, "Summary: " + SUMMARY,
             "Requires-Python: >=%d.%d" % environment.REQUIRED_PYTHON]
    lines += ["Requires-Dist: " + name + (">=" + low if low else "")
              for name, low in solps.modules()]
    lines += ["Description-Content-Type: text/markdown", ""]
    with open(os.path.join(TOP, "README.md")) as f:
        return ("\n".join(lines) + "\n" + f.read()).encode()


def _wheel_text(tag):
    return ("Wheel-Version: 1.0\nGenerator: solpsviewer.install\n"
            "Root-Is-Purelib: %s\nTag: %s\n"
            % ("true" if tag == "py3-none-any" else "false", tag)).encode()


def _info_files(tag):
    return [(INFO + "/METADATA", _metadata()),
            (INFO + "/WHEEL", _wheel_text(tag)),
            (INFO + "/entry_points.txt", ENTRY.encode())]


def _prepare(metadata_directory, tag):
    folder = os.path.join(metadata_directory, INFO)
    os.makedirs(folder, exist_ok=True)
    for name, data in _info_files(tag):
        with open(os.path.join(metadata_directory, name), "wb") as f:
            f.write(data)
    return INFO


def prepare_metadata_for_build_wheel(metadata_directory,
                                     config_settings=None):
    return _prepare(metadata_directory, _platform_tag())


def prepare_metadata_for_build_editable(metadata_directory,
                                        config_settings=None):
    return _prepare(metadata_directory, "py3-none-any")


def _platform_tag():
    """The tag of a wheel with compiled modules for this Python."""
    v = sys.version_info
    py = "%s%d%d" % ({"cpython": "cp"}.get(sys.implementation.name,
                                           sys.implementation.name), v[0],
                     v[1])
    platform = sysconfig.get_platform().split("-")
    if platform[0] == "macosx" and int(platform[1].split(".")[0]) >= 11:
        platform[1] = platform[1].split(".")[0] + ".0"  # pip: minor 0
    platform = "_".join(platform).replace(".", "_")
    return "%s-%s%s-%s" % (py, py, getattr(sys, "abiflags", ""), platform)


def _package_files():
    """(name in the wheel, path) of the package, without the kernels built
    in the clone and the caches; requirements.txt copied into it."""
    out = [("solpsviewer/requirements.txt",
            os.path.join(TOP, "requirements.txt"))]
    built = os.path.join(HERE, "kernels", "bin")
    for folder, dirs, files in os.walk(HERE):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__" and
                         os.path.join(folder, d) != built)
        for name in sorted(files):
            if not name.endswith((".pyc", ".pyo")):
                path = os.path.join(folder, name)
                out.append(("solpsviewer/" + os.path.relpath(
                    path, HERE).replace(os.sep, "/"), path))
    return out


def _write_wheel(wheel_directory, tag, files):
    """files: (name in the wheel, path or bytes); the dist-info added."""
    name = "%s-%s.whl" % (DIST, tag)
    rows = []
    with zipfile.ZipFile(os.path.join(wheel_directory, name), "w",
                         zipfile.ZIP_DEFLATED) as z:
        for arc, data in files + _info_files(tag):
            if not isinstance(data, bytes):
                with open(data, "rb") as f:
                    data = f.read()
            z.writestr(arc, data)
            digest = base64.urlsafe_b64encode(
                hashlib.sha256(data).digest()).rstrip(b"=").decode()
            rows.append((arc, "sha256=" + digest, str(len(data))))
        rows.append((INFO + "/RECORD", "", ""))
        text = io.StringIO()
        csv.writer(text, lineterminator="\n").writerows(rows)
        z.writestr(INFO + "/RECORD", text.getvalue())
    return name


def build_wheel(wheel_directory, config_settings=None,
                metadata_directory=None):
    devices = libraries.asked(config_settings)
    files = _package_files()
    with tempfile.TemporaryDirectory() as tmp:
        kernels_build.main([], out=tmp)
        folder = "solpsviewer/kernels/bin/%s/" % kernels_tag()
        built = [(folder + n, os.path.join(tmp, n))
                 for n in sorted(os.listdir(tmp))]
        tag = _platform_tag() if built else "py3-none-any"
        name = _write_wheel(wheel_directory, tag, files + built)
    libraries.at_install(devices)
    return name


def build_editable(wheel_directory, config_settings=None,
                   metadata_directory=None):
    devices = libraries.asked(config_settings)
    kernels_build.main([])
    libraries.at_install(devices)
    return _write_wheel(wheel_directory, "py3-none-any",
                        [("solpsviewer.pth", (TOP + "\n").encode())])


def build_sdist(sdist_directory, config_settings=None):
    name = DIST + ".tar.gz"

    def keep(info):
        parts = info.name.split("/")
        if "__pycache__" in parts or info.name.endswith(".pyc") or \
                "/".join(parts[1:4]) == "solpsviewer/kernels/bin":
            return None
        return info

    with tarfile.open(os.path.join(sdist_directory, name), "w:gz") as t:
        for entry in SDIST:
            t.add(os.path.join(TOP, entry), DIST + "/" + entry,
                  filter=keep)
        data = _metadata()
        info = tarfile.TarInfo(DIST + "/PKG-INFO")
        info.size = len(data)
        t.addfile(info, io.BytesIO(data))
    return name
