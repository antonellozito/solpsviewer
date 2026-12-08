"""The data libraries of the devices asked for in an installation made
by pip (pip install <clone> --config-settings devices=AUG, also with -e:
run by install.py, the build, for the Python pip installs into; in
SOLPS-ITER install_solpsviewer AUG clones them into the modules folder of
solpsviewer), standard library only. Run as a script by the build, outside
the build environment of pip, so that it sees the Python as solpsviewer
will run with it. Without devices asked for nothing is installed or
updated (the GUI finds a library installed in its Python by itself,
devices.py).

A library asked for that this Python already has is brought up to date
where it lives: the git clone it was installed from (pip install <clone>:
pulled, then installed again), or the clone it runs from (pip install -e,
or a source folder on the path: pulled only). One installed without a
clone that is still there, and one this Python lacks, is cloned into the
modules folder of solpsviewer (updated if it is already there) and
installed from it.
Each is installed without its own dependencies, then with its reduced
list of requirements. Git runs without questions (an SSH key known to the
server is needed): a library that cannot be fetched or installed is said
and left out, the installation of solpsviewer goes on."""

import importlib.util
import json
import os
import subprocess
import sys
from urllib.parse import unquote, urlparse

LIBRARIES = {"AUG": "pyaug"}    # device: its data library
SOURCES = {"pyaug": ("git@gitlab.mpcdf.mpg.de:azito/pyaug.git",
                     "requirements-reduced.txt")}   # repository, reduced
TOP = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))


def _git(args, cwd=None):
    """The output of git (stripped), None when it fails."""
    try:
        p = subprocess.run(["git"] + args, cwd=cwd, timeout=60,
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           universal_newlines=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout.strip() if p.returncode == 0 else None


def _direct_url(name):
    """(folder, editable) of the local folder pip installed the
    distribution from (direct_url.json), None when there is none."""
    import importlib.metadata
    try:
        text = importlib.metadata.distribution(name).read_text(
            "direct_url.json")
    except Exception:
        return None
    try:
        info = json.loads(text or "")
    except ValueError:
        return None
    url = urlparse(info.get("url", ""))
    if url.scheme != "file" or "dir_info" not in info:
        return None
    return (unquote(url.path),
            bool(info["dir_info"].get("editable", False)))


def _clone_of(folder, name):
    """The top of the git clone holding the files of the library in
    folder (tracked there: not a copy that only lies inside some other
    clone), None when there is none."""
    if not os.path.isdir(folder):
        return None
    top = _git(["rev-parse", "--show-toplevel"], cwd=folder)
    if top is None:
        return None
    for start in (os.path.join("src", name), name, ""):
        mine = os.path.join(folder, start, "__init__.py")
        if os.path.isfile(mine) and _git(
                ["ls-files", "--error-unmatch", mine], cwd=top) is not None:
            return top
    return None


def modules_folder():
    """Where missing libraries are cloned: modules of the solpsviewer
    clone (the one it runs from, or the one pip installed it from), else
    of the user's data folder."""
    if os.path.isfile(os.path.join(TOP, "pyproject.toml")):
        return os.path.join(TOP, "modules")
    found = _direct_url("solpsviewer")
    if found and os.path.isfile(os.path.join(found[0], "pyproject.toml")):
        return os.path.join(found[0], "modules")
    data = os.environ.get("XDG_DATA_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "share")
    return os.path.join(data, "solpsviewer", "modules")


def locate(name):
    """(where, clone, reinstall) of the library in this Python: where it
    is imported from (None: missing), the clone to update (None: to clone
    into the modules folder) and whether to install it again from there
    (False when this Python runs the clone itself)."""
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        return None, None, True
    places = list(spec.submodule_search_locations or []) or \
        [os.path.dirname(spec.origin or "")]
    where = places[0]
    found = _direct_url(name)
    if found:
        clone = _clone_of(found[0], name)
        if clone:
            return where, clone, not found[1]
    clone = _clone_of(where, name)
    if clone:
        return where, clone, False
    return where, None, True


def _python():
    return [sys.executable]


def _say(text):
    print(text, flush=True)     # before the output of git and pip


def _pip(args):
    _say("  " + " ".join(["pip"] + args))
    return subprocess.call(_python() + [
        "-m", "pip", "--disable-pip-version-check", "--quiet"] + args)


def install(device):
    """Installs or updates the library of the device; 0 when it imports
    afterwards."""
    name = LIBRARIES.get(device.upper())
    if name is None:
        _say("Error: no experimental data library is known for the "
              "device %s (known: %s)." % (device, " ".join(LIBRARIES)))
        return 1
    url, reduced = SOURCES[name]
    where, clone, reinstall = locate(name)
    if where is None:
        _say("%s is not installed in %s." % (name, sys.executable))
    else:
        _say("%s is installed in %s (imported from %s)."
              % (name, sys.executable, where))
    if clone is None:
        clone = os.path.join(modules_folder(), name)
        reinstall = True
        if where is not None:
            _say("The clone it was installed from is unknown: it is "
                  "installed again from %s." % clone)
    if os.path.exists(os.path.join(clone, ".git")):
        _say("Updating %s in %s." % (name, clone))
        if subprocess.call(["git", "-C", clone, "pull", "--ff-only",
                            "--quiet"]):
            _say("Error: %s in %s could not be updated. Changes made "
                  "there by hand stop the update." % (name, clone))
            return 1
    elif os.path.exists(clone):
        _say("Error: %s exists but is not a clone of %s. Move it away "
              "and relaunch." % (clone, name))
        return 1
    else:
        _say("Fetching %s from %s into %s." % (name, url, clone))
        os.makedirs(os.path.dirname(clone), exist_ok=True)
        if subprocess.call(["git", "clone", "--quiet", url, clone]):
            _say("Error: %s could not be fetched from %s. Check the "
                  "internet connection and that your SSH key is known "
                  "to that server." % (name, url))
            return 1
    _say("Installing %s%s and its reduced requirements into %s."
          % (name, "" if reinstall else " (run from its clone)",
             sys.executable))
    if reinstall and _pip(["install", "--no-cache-dir", "--no-deps",
                           "--force-reinstall", clone]):
        _say("Error: the installation of %s failed (see above)." % name)
        return 1
    if os.path.isfile(os.path.join(clone, reduced)) and _pip(
            ["install", "--no-cache-dir", "-r",
             os.path.join(clone, reduced)]):
        _say("Error: the requirements of %s failed (see above)." % name)
        return 1
    if subprocess.call(_python() + ["-c", "import " + name],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL):
        _say("Error: %s does not import after the installation (python "
              "-c \"import %s\" shows why)." % (name, name))
        return 1
    _say("Python library %s successfully installed (%s)." % (name, clone))
    return 0


def asked(config_settings):
    """The devices of --config-settings devices=AUG (several: given
    again, or with commas), known ones in upper case; ValueError for an
    unknown one."""
    given = (config_settings or {}).get("devices") or []
    if isinstance(given, str):
        given = [given]
    devices = [d.strip().upper() for g in given for d in g.split(",")
               if d.strip()]
    unknown = [d for d in devices if d not in LIBRARIES]
    if unknown:
        raise ValueError("no experimental data library is known for the "
                         "device %s (known: %s)" % (" ".join(unknown),
                                                    " ".join(LIBRARIES)))
    return list(dict.fromkeys(devices))


def main(devices):
    """The libraries of the devices: installed or updated; 0 always (said
    when not)."""
    for device in devices:
        install(device)
    return 0


def at_install(devices):
    """Run by the build of pip: this file as a script with the Python pip
    installs into, without the build environment of pip (-E, its
    PYTHONPATH and PYTHONNOUSERSITE and the hook variables of this build
    left out: the pip it runs builds the library with its own backend),
    its messages on the terminal (pip shows the output of the build only
    with -v)."""
    if not devices:
        return
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "PYTHONNOUSERSITE") and
           not k.startswith(("_PYPROJECT_HOOKS", "PEP517_"))}
    env.setdefault("GIT_SSH_COMMAND",
                   "ssh -o BatchMode=yes -o ConnectTimeout=15")
    env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        out = open("/dev/tty", "w")
    except OSError:
        out = None
    try:
        subprocess.call([sys.executable, "-E", os.path.realpath(__file__)]
                        + devices, env=env, stdout=out, stderr=out,
                        stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as e:
        print("The data libraries of the devices were not checked: %s" % e)
    finally:
        if out is not None:
            out.close()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
