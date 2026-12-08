"""Linux: the system libraries that the Qt windows of PySide6 need and that
the system lacks (libxcb-cursor.so.0 since Qt 6.5, ...), provided by
solpsviewer itself at its start: prebuilt from conda-forge by a private
micromamba (no root, no compiler, no conda of the user) and copied into a
folder that environment.py puts in the library path of solpsviewer only,
nothing else of the user's environment changed. Only the missing ones are
copied, so that the system libraries are used where they exist. The
folder: qtlibs/lib of the Python (where install_python of SOLPS-ITER puts
them for its local Python), else, when that Python cannot be written to,
one of the user's data folder. Standard library only, any Python 3."""

import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile

from .environment import NAME, QT_LIBS, USER_QT_LIBS, missing_qt_libraries

# conda-forge package of each system library the Qt windows may need,
# by start of the library name (more specific names first)
PACKAGES = (
    ("libxcb-cursor.", "xcb-util-cursor"), ("libxcb-image.", "xcb-util-image"),
    ("libxcb-keysyms.", "xcb-util-keysyms"),
    ("libxcb-render-util.", "xcb-util-renderutil"),
    ("libxcb-icccm.", "xcb-util-wm"), ("libxcb-ewmh.", "xcb-util-wm"),
    ("libxcb-util.", "xcb-util"), ("libxcb", "libxcb"),
    ("libxkbcommon", "libxkbcommon"), ("libX11", "xorg-libx11"),
    ("libXau.", "xorg-libxau"), ("libXdmcp.", "xorg-libxdmcp"),
    ("libXext.", "xorg-libxext"), ("libXrender.", "xorg-libxrender"),
    ("libSM.", "xorg-libsm"), ("libICE.", "xorg-libice"),
    ("libEGL.", "libegl"), ("libGLX.", "libglx"),
    ("libGLdispatch.", "libglvnd"), ("libOpenGL.", "libopengl"),
    ("libGL.", "libgl"), ("libfontconfig.", "fontconfig"),
    ("libfreetype.", "freetype"), ("libdbus-1.", "dbus"),
    ("libglib-2.0.", "libglib"), ("libgthread-2.0.", "libglib"),
    ("libpng16.", "libpng"), ("libz.", "libzlib"), ("libzstd.", "zstd"),
    ("libexpat.", "libexpat"), ("libbz2.", "bzip2"),
    ("liblzma.", "liblzma"), ("libuuid.", "libuuid"),
    ("libpcre2-8.", "pcre2"), ("libbrotli", "brotli"),
    ("libstdc++.", "libstdcxx"), ("libgcc_s.", "libgcc"))
MICROMAMBA = ("https://micro.mamba.pm/api/micromamba/%s/latest",
              "https://github.com/mamba-org/micromamba-releases/releases/"
              "latest/download/micromamba-%s")
ARCH = {"x86_64": "linux-64", "aarch64": "linux-aarch64",
        "arm64": "linux-aarch64", "ppc64le": "linux-ppc64le"}


def _say(text):
    sys.stderr.write("%s: %s\n" % (NAME, text))
    sys.stderr.flush()


def _package(library):
    for start, package in PACKAGES:
        if library.startswith(start):
            return package
    return None


def target():
    """The folder the libraries go to: qtlibs/lib of the Python if it can
    be written to, else the one of the user's data folder."""
    folder = QT_LIBS
    while not os.path.isdir(folder):    # up to sys.prefix
        folder = os.path.dirname(folder)
    return QT_LIBS if os.access(folder, os.W_OK) else USER_QT_LIBS


def _download(url, path):
    """url into path, with urllib or else curl; True if it worked."""
    try:
        import urllib.request
        urllib.request.urlretrieve(url, path)
        return True
    except Exception:
        try:
            return subprocess.call(["curl", "-fsSL", "-o", path, url]) == 0
        except OSError:
            return False


def _micromamba(work):
    """A private micromamba (one static binary) in work, downloaded for
    this machine; None if not possible."""
    arch = ARCH.get(platform.machine())
    if arch is None:
        _say("no prebuilt libraries for the machine type %s"
             % platform.machine())
        return None
    exe = os.path.join(work, "micromamba")
    archive = os.path.join(work, "micromamba.download")
    for url in MICROMAMBA:
        if not _download(url % arch, archive):
            continue
        try:
            if tarfile.is_tarfile(archive):
                with tarfile.open(archive, "r:bz2") as tar:
                    src = tar.extractfile(tar.getmember("bin/micromamba"))
                    with open(exe, "wb") as dst:
                        shutil.copyfileobj(src, dst)
            else:
                shutil.move(archive, exe)
            os.chmod(exe, 0o755)
            return exe
        except Exception:
            pass
        finally:
            if os.path.exists(archive):
                os.remove(archive)
    _say("micromamba could not be downloaded (no internet access?)")
    return None


def _copy(prefix, missing, folder):
    """The missing libraries found in the environment prefix copied into
    folder; True if any was."""
    copied = False
    for name in missing:
        source = os.path.join(prefix, "lib", name)
        if os.path.exists(source):
            shutil.copy2(os.path.realpath(source), os.path.join(folder, name))
            copied = True
    return copied


def provide(missing):
    """Fetches the missing libraries into target(); True when none is
    missing any more (solpsviewer then starts again with them)."""
    folder = target()
    _say("the Qt windows need system libraries that this system lacks (%s):"
         " fetching them once from conda-forge into %s (nothing else is "
         "changed)." % (", ".join(missing), folder))
    try:
        os.makedirs(folder, exist_ok=True)
    except OSError as err:
        _say("%s cannot be created (%s)" % (folder, err))
        return False
    path = os.pathsep.join([folder] + [
        d for d in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
        if d and d != folder])
    work = tempfile.mkdtemp(prefix="solpsviewer-qtlibs-")
    env = dict((k, v) for k, v in os.environ.items()
               if not k.startswith(("CONDA", "MAMBA", "_CONDA", "_MAMBA",
                                    "PYTHON")))
    env["MAMBA_ROOT_PREFIX"] = os.path.join(work, "root")
    prefix = os.path.join(work, "env")
    tried = set()
    exe = None
    try:
        for _ in range(6):
            if _copy(prefix, missing, folder):
                missing = missing_qt_libraries(path)
                if not missing:
                    break
            packages = sorted(set(p for p in map(_package, missing)
                                  if p and p not in tried))
            if not packages:
                break
            exe = exe or _micromamba(work)
            if exe is None:
                break
            action = "install" if os.path.isdir(prefix) else "create"
            if subprocess.call([exe, action, "-y", "-q", "--no-rc",
                                "-r", env["MAMBA_ROOT_PREFIX"], "-p", prefix,
                                "-c", "conda-forge", "--override-channels"]
                               + packages, env=env,
                               stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL) != 0:
                _say("micromamba could not fetch %s" % " ".join(packages))
                break
            tried.update(packages)
        if _copy(prefix, missing, folder):
            missing = missing_qt_libraries(path)
    except (OSError, subprocess.SubprocessError) as err:
        _say("the libraries could not be fetched (%s)" % err)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if missing:
        _say("still not found: %s" % ", ".join(missing))
        for d in (folder, os.path.dirname(folder)):     # left empty
            try:
                os.rmdir(d)
            except OSError:
                break
        return False
    _say("the missing system libraries are in %s" % folder)
    return True
