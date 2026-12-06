"""Atomic data files as b2plot opens and reads them: the B2.5 search for
data files (the run folder, the one above, $SOLPSTOP, then the data
areas of $SOLPSTOP), the years of ratadas.filelist and the ADAS adf11
tables (iso-nuclear master files, also with bundled stages: log10
densities in cm-3, log10 temperatures in eV, one block of log10
coefficients per stage or bundle)."""

import functools
import os
import re

import numpy as np

CLASSES = ("/ACD", "/SCD", "/CCD", "/PRB", "/PRC", "/QCD", "/XCD", "/PLT",
           "/PLS", "/ZCD", "/YCD", "/ECD")
DONORS = ("HYDROGEN", "DEUTERIUM", "TRITIUM", "HELIUM")
NAMES = (
    "HYDROGEN HELIUM LITHIUM BERYLLIUM BORON CARBON NITROGEN OXYGEN "
    "FLUORINE NEON SODIUM MAGNESIUM ALUMINIUM SILICON PHOSPHORUS SULPHUR "
    "CHLORINE ARGON POTASSIUM CALCIUM SCANDIUM TITANIUM VANADIUM CHROMIUM "
    "MANGANESE IRON COBALT NICKEL COPPER ZINC GALLIUM GERMANIUM ARSENIC "
    "SELENIUM BROMINE KRYPTON RUBIDIUM STRONTIUM YTTRIUM ZIRCONIUM NIOBIUM "
    "MOLYBDENUM TECHNETIUM RUTHENIUM RHODIUM PALLADIUM SILVER CADMIUM "
    "INDIUM TIN ANTIMONY TELLURIUM IODINE XENON CESIUM BARIUM LANTHANUM "
    "CERIUM PRAESODYMIUM NEODYMIUM PROMETHIUM SAMARIUM EUROPIUM GADOLINIUM "
    "TERBIUM DYSPROSIUM HOLMIUM ERBIUM THULIUM YTTERBIUM LUTETIUM HAFNIUM "
    "TANTALUM TUNGSTEN RHENIUM OSMIUM IRIDIUM PLATINUM GOLD MERCURY "
    "THALLIUM LEAD BISMUTH POLONIUM ASTATINE RADON FRANCIUM RADIUM "
    "ACTINIUM THORIUM PROTACTINIUM URANIUM").split()
STAR = "*" * 30


class DataError(RuntimeError):
    """A data file b2pl.exe stops on (xerrab): the console lines."""


def open_data(folder, name, areas):
    """(path or None, console) of a data file found as B2.5's open_file
    finds it: name, ../name, $SOLPSTOP/name, $SOLPSTOP/<area>/name for
    the areas separated by |."""
    top = os.environ.get("SOLPSTOP", "").strip()
    tries = [os.path.join(folder, name), os.path.join(folder, "..", name),
             top + "/" + name]
    tries += [top + "/" + a + "/" + name for a in areas.split("|") if a]
    for p in tries:
        if os.path.isfile(p):
            return os.path.normpath(p), []
    return None, ["Error in opening %s\n" % name]


def warning(text):
    """An xxdata_11 warning as b2pl.exe prints it."""
    return [" %s xxdata_11 warning %s\n\n  %s\n\n %s program continues %s\n"
            % (STAR, STAR, text, STAR, STAR)]


def stop(text, reason):
    """The console of an xxdata_11 error (b2pl.exe stops)."""
    return DataError(" %s  xxdata_11 error  %s\n\n  %s\n\n %s program "
                     "terminated %s\n%s\n" % (STAR, STAR, text, STAR,
                                              "*" * 29, reason))


def adas_year(folder, reac, elname):
    """(year, tail, console): the year of the adf11 file of type reac for
    the element in ratadas.filelist (the column of reac among acd scd ccd
    prb plt zcd ecd, ycd as zcd), and for a bundle (year > 100) the
    suffix _<last two digits>[_<description>]."""
    ic = ("acd scd ccd prb plt zcd ecd ycd".find(reac[:3]) + 1 + 3) // 4
    if ic == 8:
        ic = 6
    if ic == 0:
        return "none", "", []
    path, console = open_data(folder, "ratadas.filelist",
                              "data.local|modules/B2.5/Database")
    if path is None:
        return "none", "", console
    with open(path, errors="replace") as f:
        lines = f.read().splitlines()[2:]
    for line in lines:
        words = _list_words(line)
        if len(words) < 8 or words[7].rstrip().lower() != elname.lower():
            continue
        year, tail = words[ic - 1].strip(), ""
        if re.fullmatch(r"[+-]?\d+", year) and int(year) > 100:
            iyear = int(year)
            year, tail = "%02d" % (iyear // 100), "_%02d" % (iyear % 100)
            if len(words) > 8:
                tail += "_" + words[8].strip()
        return year, tail, console
    return "none", "", console


def _list_words(line):
    """The items of a list-directed read of character values: quoted
    strings or words separated by blanks or commas."""
    return [a if a else b for a, b in
            re.findall(r"'([^']*)'|([^\s,']+)", line)]


def _int(field):
    """(value, ok) of an integer field as ADAS i4fctn reads it."""
    m = re.fullmatch(r"\s*:?([+-]?\d+)\s*", field)
    return (int(m.group(1)), True) if m else (0, False)


def _reals(lines, start, n, width=10):
    """n reals of 8 fields of the given width per line from lines[start];
    (values, next line)."""
    out = []
    k = start
    while len(out) < n:
        line = lines[k]
        k += 1
        for j in range(8):
            if len(out) == n:
                break
            field = line[j * width:(j + 1) * width].strip()
            out.append(float(field.replace("D", "E").replace("d", "e"))
                       if field else 0.0)
    return np.array(out), k


class Adf11:
    """An adf11 master file of class iclass (1 acd ... 12 ecd) as
    xxdata_11 reads it. iz0, is1min, is1max, ddens, dtev, blocks
    [block, temperature, density], stages (isstgr), ncnct, console."""

    def __init__(self, path, iclass):
        with open(path, errors="replace") as f:
            lines = [ln[:80] for ln in f.read().splitlines()]
        self.console = []
        dashes, partition = 0, False
        top = len(lines)
        for i, line in enumerate(lines):
            low = line.lower()
            if any(s in low for s in ("iprt", "igrd", "---/", "ispp",
                                      "ispb")):
                top = i
                break
            if "--------" in low:
                dashes += 1
            if low[:3] == "//#":
                partition = True
        resolved = (dashes == 2 and not partition) or \
            (dashes == 3 and partition)
        if dashes > 3 or (dashes == 3 and not partition):
            raise stop("header lines faulty", "Faulty header lines")
        if resolved:
            raise DataError(" solpsviewer: resolved adf11 file not read "
                            "here: %s\n" % path)
        # the partitions of the first (top) level: //#nn/p00/ ../p01/ ..
        # with its continuation lines
        level = []
        for ln in lines[:top]:
            if ln[:3] == "//#":
                if level:
                    break
                level.append(ln[3:])
            elif level and "--------" not in ln:
                level.append(ln)
            elif level:
                break
        nparts = len(re.findall(r"(?<![0-9a-z])p\d+/",
                                " ".join(level).lower()))
        first = (lines[0] + " " * 80)[:80].upper()
        self.iz0, ok = _int(first[0:5])
        if not ok:
            raise stop("faulty nuclear charge", "Faulty nuclear charge")
        name = NAMES[self.iz0 - 1] if 1 <= self.iz0 <= 92 else ""
        if name and name not in first:
            self.console += [
                " %s xxdata_11 warning %s\n\n  inconsistent element name "
                "for iz0= %3d\n\n %s program continues %s\n"
                % (STAR, STAR, self.iz0, STAR, STAR)]
        idmax, ok1 = _int(first[5:10])
        itmax, ok2 = _int(first[10:15])
        if not ok1 or idmax <= 0 or idmax > 100:
            raise stop("invalid number of densities",
                       "Invalid number of densities")
        if not ok2 or itmax <= 0 or itmax > 100:
            raise stop("invalid number of temperatures",
                       "Invalid number of temperatures")
        self.is1min, ok1 = _int(first[15:20])
        self.is1max, ok2 = _int(first[20:25])
        found = 0
        for i, c in enumerate(CLASSES):
            if c in first:
                found = i + 1
        if found == 0:
            self.console += warning("no class name given in file")
        elif found != iclass:
            raise stop("file class name %s does not match iclass = %3d"
                       % (CLASSES[found - 1], iclass),
                       "File class name does not match")
        donor = iclass in (3, 5) and \
            any(":" + d in first for d in DONORS)
        if not (ok1 and ok2) or self.is1min > self.is1max or \
                (partition and (self.is1min != 1 or
                                self.is1max != nparts - 1)) or \
                (not partition and (self.is1min < 1 or
                                    self.is1max > self.iz0)):
            raise stop("incorrect ion or partition limits",
                       "Incorrect ion or partition limits")
        k = [i for i, ln in enumerate(lines[:top])
             if "--------" in ln.lower()][-1] + 1
        self.ddens, k = _reals(lines, k, idmax)
        self.dtev, k = _reals(lines, k, itmax)
        blocks, stages = [], []
        dnr_ams, ldmass = 0.0, False
        width = 10
        while k < len(lines):
            low = (lines[k] + " " * 80)[:80].lower()
            if low[1:80] == "-" * 79 or low[1] == " ":
                break
            k += 1
            stages.append(_int(low[57:59])[0])
            if iclass in (3, 5):
                dmass = 0.0
                if low[45:47] in ("mh", "md"):
                    dmass = float(low[48:52])
                if dmass > 0.0 and dnr_ams == 0.0:
                    dnr_ams, ldmass = dmass, True
                elif not (dmass > 0.0 and dmass == dnr_ams):
                    dnr_ams, ldmass = 0.0, False
            block = np.empty((itmax, idmax))
            for it in range(itmax):
                block[it], k = _reals(lines, k, idmax, width)
            blocks.append(block)
        if iclass in (3, 5) and not donor:
            self.console += warning("unspecified CX donor element")
        if iclass in (3, 5) and not ldmass:
            self.console += warning("unspecified CX donor mass")
        if iclass not in (6, 7):
            chk = self.is1min - 1 if iclass == 12 else self.is1min
            for s in stages:
                if s != chk:
                    chk += 1
            good = (iclass not in (10, 11, 12) and chk == self.is1max) or \
                (iclass in (10, 11) and chk == self.is1max + 1) or \
                (iclass == 12 and chk == self.is1max)
            if not good:
                raise stop("inconsistent s1 set in file",
                           "Inconsistent s1 set")
        self.blocks = np.array(blocks)
        self.stages = stages
        self.ncnct = self.is1max + 1 if partition else self.iz0 + 1


@functools.lru_cache(maxsize=64)
def adf11(path, iclass, mtime):
    """Adf11 of the file (cached while the file is unchanged)."""
    return Adf11(path, iclass)
