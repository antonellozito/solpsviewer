"""IMAS data entries on disk, found as B2.5 writes them: under $IMASDIR,
else $HOME/public/imasdb/<database>/<DD major version> (database: $DEVICE,
iter written ITER, else solps-iter), as <root>/<pulse>/<run>/ (HDF5:
master.h5; MDSplus: ids_001.tree); the folders of the other major versions
next to the root (IMASDIR ends with the version) listed too, and the older
MDSplus layout <root>/<run // 10000>/ids_<pulse><run % 10000>.tree. The
scenario description of a folder (ids_<pulse><run>.yaml) names an entry."""

import os
import re
from dataclasses import dataclass, field


@dataclass
class Entry:
    pulse: int
    run: int
    major: str                  # the version folder ("3", "4") or ""
    backend: str                # "hdf5", "mdsplus"
    path: str                   # the folder of the entry
    uri: str
    info: dict = field(default_factory=dict)    # reference_name, ...
    own: bool = False           # the entry of the run (shotnumber.history)

    @property
    def text(self):
        name = self.info.get("reference_name", "")
        if self.backend == "uda":
            return "Remote: " + self.uri
        head = "%d/%d" % (self.pulse, self.run) if self.pulse >= 0 else \
            os.path.basename(self.path.rstrip(os.sep))
        bits = [head, self.backend.upper() if self.backend != "mdsplus"
                else "MDSplus"]
        if self.major:
            bits.append("folder %s" % self.major)
        text = "%s (%s)" % (bits[0], ", ".join(bits[1:]))
        if self.own:
            text = "This run: " + text
        return text + ("  " + name if name else "")


def default_root():
    """The root of the entries as B2.5 takes it, and where it comes from."""
    env = os.environ
    if env.get("IMASDIR"):
        return env["IMASDIR"], "IMASDIR"
    db = env.get("DEVICE") or "solps-iter"
    if db == "iter":
        db = "ITER"
    major = (env.get("IMAS_VERSION") or "4").split(".")[0]
    return os.path.join(os.path.expanduser("~"), "public", "imasdb", db,
                        major), "default"


def roots(root):
    """root and, when it ends with a version folder, the other version
    folders next to it: [(major, path)]."""
    root = os.path.normpath(root)
    base = os.path.basename(root)
    if not base.isdigit():
        return [("", root)]
    parent = os.path.dirname(root)
    try:
        names = sorted(n for n in os.listdir(parent) if n.isdigit() and
                       os.path.isdir(os.path.join(parent, n)))
    except OSError:
        names = [base]
    return [(n, os.path.join(parent, n)) for n in names]


def backends(folder):
    """The backends of the entry in folder (an entry folder can hold an
    HDF5 and an MDSplus entry)."""
    out = []
    if os.path.isfile(os.path.join(folder, "master.h5")):
        out.append("hdf5")
    if os.path.isfile(os.path.join(folder, "ids_001.tree")):
        out.append("mdsplus")
    return out


def describe(folder, pulse, run):
    """reference_name, responsible_name, type, workflow, machine of the
    scenario description of the folder, when there is one."""
    path = os.path.join(folder, "ids_%d%04d.yaml" % (pulse, run))
    if not os.path.isfile(path):
        return {}
    keys = ("reference_name", "responsible_name", "type", "workflow",
            "machine")
    out, current = {}, None
    try:
        lines = open(path, errors="replace").read().splitlines()
    except OSError:
        return {}
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = re.match(r"^(\s*)([A-Za-z_]+):\s*(.*)$", line)
        if m and m.group(2) in keys:
            current = m.group(2)
            if m.group(3).strip():
                out[current] = m.group(3).strip()
                current = None
            continue
        if current and line.startswith((" ", "\t")):
            out[current] = line.strip()
            current = None
        elif m:
            current = None
    return out


def entry(folder, backend, pulse=-1, run=-1, major=""):
    return Entry(pulse, run, major, backend, folder,
                 "imas:%s?path=%s" % (backend, folder),
                 describe(folder, pulse, run) if pulse >= 0 else {})


def remote(uri):
    """An entry on a server: an IMAS URI (UDA backend) as given."""
    e = Entry(-1, -1, "", "uda", uri, uri)
    return e


def scan(root):
    """The entries under root and the version folders next to it."""
    out = []
    for major, folder in roots(root):
        try:
            pulses = sorted((int(n), n) for n in os.listdir(folder)
                            if n.isdigit())
        except OSError:
            continue
        for p, pname in pulses:
            pfolder = os.path.join(folder, pname)
            try:
                runs = sorted((int(n), n) for n in os.listdir(pfolder)
                              if n.isdigit())
            except OSError:
                continue
            for r, rname in runs:
                efolder = os.path.join(pfolder, rname)
                for be in backends(efolder):
                    out.append(entry(efolder, be, p, r, major))
            # older MDSplus layout: <root>/<run // 10000>/ids_<pulse><run>
            for n in os.listdir(pfolder):
                m = re.match(r"^ids_(\d+)\.tree$", n)
                if m and len(m.group(1)) > 4 and p < 10000:
                    num = int(m.group(1))
                    out.append(_legacy(folder, major, num // 10000,
                                       p * 10000 + num % 10000, pfolder))
    return out


def _legacy(root, major, pulse, run_number, folder):
    """An entry of the older MDSplus layout (opened through the legacy URI:
    user = the imasdb folder, database, version)."""
    version_folder = root
    db_folder = os.path.dirname(version_folder)
    imasdb = os.path.dirname(db_folder)
    uri = "imas:mdsplus?user=%s;database=%s;version=%s;pulse=%d;run=%d" % (
        imasdb, os.path.basename(db_folder), major or "3", pulse, run_number)
    return Entry(pulse, run_number, major, "mdsplus", folder, uri)


def own_entry(rundir):
    """The entry of the run: the last path of shotnumber.history (b2mn
    appends the entry it writes), when it exists."""
    path = os.path.join(rundir, "shotnumber.history")
    try:
        lines = [x.strip() for x in open(path).read().splitlines()
                 if x.strip()]
    except OSError:
        return []
    if not lines:
        return []
    folder = lines[-1].split()[-1]
    out = []
    for be in backends(folder):
        e = entry(folder, be)
        e.own = True
        out.append(e)
    return out
