"""The fields of an entry the GUI compares with the run, each with the
b2plot quantities that give the same values for the run (checked against
an entry that b2_ual_write wrote from the run: equal to the precision of
the b2plot channel). Built from what the entry holds (reader.content) and
what the run has (its species and the columns of its EIRENE quantities):
only the fields present on both sides are offered; the others are listed
with the reason (missing). Units in the catalogue form."""

from dataclasses import dataclass, field

PLASMA = (("electrons/density", "Electron density (m^{-3})", "ne", 0),
          ("electrons/temperature", "Electron temperature (eV)", "te", 0),
          ("t_i_average", "Ion temperature (eV)", "ti", 0),
          ("zeff", "Effective charge Z_{eff}", "zeff", 0),
          ("phi_potential", "Electric potential (V)", "po", 0),
          ("pressure_thermal", "Thermal pressure (Pa)", "pz", 0))
STATE = (("density", "density (m^{-3})", "na"),
         ("velocity/parallel", "parallel velocity (m s^{-1})", "ua"),
         ("z_average", "average charge", "za"),
         ("z_square_average", "average square charge", "za2"))
RADIATION = {0: ("b2ra", "line and recombination radiation"),
             1: ("b2br", "bremsstrahlung"),
             2: ("neutrad", "neutral radiation"),
             3: ("ionrad", "molecular ion radiation")}
GROUPS = ("Plasma", "Ions", "Neutrals", "Radiation", "Particle fluxes",
          "Energy fluxes", "Momentum fluxes", "Wall fluxes")
# the source kinds of edge_sources compared (position in the writer's list,
# from 1): the b2plot labels of each part, per cell volume; the others
# (total, prescribed, time derivative, ohmic, radiation, neutrals) are
# recomputed by the writer or have no b2plot label
SOURCES = {
    2: ("background", {"electrons/particles": [("exne", 0)],
                       "electrons/energy": [("exhe", 0)],
                       "total_ion_energy": [("exhi", 0)],
                       "current": [("exch", 0)],
                       "particles": "exna", "momentum/parallel": "exmo"}),
    5: ("atomic ionisation", {"electrons/energy": [("sheeael", 0)],
                              "total_ion_energy": [("shieapl", 0)],
                              "particles": "snapapl",
                              "momentum/parallel": "smomapl"}),
    6: ("molecular ionisation", {"electrons/energy": [("sheemel", 0)],
                                 "total_ion_energy": [("shiempl", 0)],
                                 "particles": "snapmpl",
                                 "momentum/parallel": "smommpl"}),
    7: ("ionisation", {"electrons/particles": [("rsan", "sum")],
                       "total_ion_energy": [("rsai", "sum")],
                       "particles": "rsan", "energy": "rsai",
                       "momentum/parallel": "rsam"}),
    8: ("recombination", {"electrons/particles": [("rran", "sum")],
                          "total_ion_energy": [("rrai", "sum")],
                          "particles": "rran", "energy": "rrai",
                          "momentum/parallel": "rram"}),
    9: ("charge exchange", {"particles": "rcxn", "energy": "rcxi",
                            "momentum/parallel": "rcxm"}),
    10: ("collisional equipartition", {"electrons/energy": [("shei", 0)],
                                       "total_ion_energy": [("shei", 0)]}),
}
EIRENE_KINDS = (5, 6)               # EIRENE strata labels: runs with EIRENE
SOURCE_SIGN = {(10, "electrons/energy"): -1.0}
SOURCE_UNITS = {"particles": "m^{-3} s^{-1}", "energy": "W m^{-3}",
                "momentum/parallel": "N m^{-3}", "current": "A m^{-3}"}
QE = 1.602176634e-19


@dataclass
class Pair:
    key: str
    group: str
    description: str
    entry: list                 # reader.cells args, summed
    run: list                   # (b2plot label, column, factor), summed
    per_volume: bool = False    # the run's sum divided by the cell volume
    ratio: tuple = None         # (label, column) the run's sum divided by

    @property
    def labels(self):
        out = {lab for lab, _, _ in self.run}
        if self.per_volume:
            out.add("vol")
        if self.ratio:
            out.add(self.ratio[0])
        return out


@dataclass
class FacePair:
    """A flux on the faces: the entry's values (reader.values args without
    the subset) against the face arrays of the run (b2plot guiface: the
    flux through each face, both components), as the writer forms them:
    "density" per projected area (S Qalf) of component comp, "outward"
    max(0, outward sum of both components) per real area (wall);
    electrons: sum Z fna - fch/e, as B2.5 forms the electron flux."""
    key: str
    group: str
    description: str
    entry: dict
    arrays: list                # (face array, column, factor), summed
    comp: int = 0               # 0 poloidal, 1 radial
    how: str = "density"
    electrons: bool = False
    kind: str = "faces"         # "faces" or "wall" (targets only)
    per_volume = False
    ratio = None

    @property
    def labels(self):
        return set()

    @property
    def faces(self):
        out = {a for a, _, _ in self.arrays}
        if self.electrons:
            out |= {"fna", "fch"}
        return out


@dataclass
class Table:
    pairs: list = field(default_factory=list)
    missing: list = field(default_factory=list)  # (field, why)


def plain(name):
    """A species name as the entry writes it: D+1, Ne+10, D2+, HE (b2plot
    writes D^{+1})."""
    return (name or "").replace(" ", "").replace("^{", "").replace(
        "}", "").replace("^", "")


def _key(name):
    return plain(name).lower()


def build(content, species, columns):
    """The Table of an entry content (reader.content) for a run with
    plasma species (b2plot names) and the columns of its EIRENE
    quantities ({label: [names]}: dab2, dmb2, dib2, neutrad, ionrad)."""
    t = Table()
    sp = {_key(s): k for k, s in enumerate(species)}
    have = set(content.get("fields", []))
    for path, text, label, col in PLASMA:
        if path in have:
            t.pairs.append(Pair(path, "Plasma", text,
                                [{"path": path.split("/")}],
                                [(label, col, 1.0)]))
        else:
            t.missing.append((text, "not in the entry"))
    if "n_i_total_over_n_e" in have:
        t.pairs.append(Pair("n_i_total_over_n_e", "Plasma",
                            "Ion density over electron density",
                            [{"path": ["n_i_total_over_n_e"]}],
                            [("ni", 1, 1.0)], ratio=("ne", 0)))
    for ion in content.get("ions", []):
        states = ion["states"]
        matched = [(st, sp.get(_key(st["name"]))) for st in states]
        for st, js in matched:
            name = plain(st["name"])
            if js is None:
                if st["fields"]:
                    t.missing.append((name, "not a B2.5 species of the run"))
                continue
            for path, text, label in STATE:
                if path not in st["fields"]:
                    continue
                parts = path.split("/")
                args = {"path": ["ion", ion["index"], "state", st["index"],
                                 parts[0]]}
                if len(parts) > 1:
                    args["comp"] = parts[1]
                t.pairs.append(Pair("ion/%s/%s" % (name, path), "Ions",
                                    "%s %s" % (name, text), [args],
                                    [(label, js, 1.0)]))
        if ion.get("density") and states and all(js is not None
                                                 for _, js in matched):
            el = plain(ion["name"])
            t.pairs.append(Pair(
                "ion/%s/density" % el, "Ions",
                "%s density, all charge states (m^{-3})" % el,
                [{"path": ["ion", ion["index"], "density"]}],
                [("na", js, 1.0) for _, js in matched]))
    _neutrals(t, content, columns)
    _radiation(t, content, sp, columns)
    return t


def charge(name):
    """The charge of a B2.5 species from its name (D+1: 1, N+7: 7, D0 or
    D: 0); None for a bundle of charge states (N+3-5) or another form."""
    import re
    n = plain(name)
    m = re.fullmatch(r"[A-Za-z]+\+(\d+)", n)
    if m:
        return int(m.group(1))
    return 0 if re.fullmatch(r"[A-Za-z]+0?", n) else None


def build_fluxes(t, inventory, species, faces_ok, eirene):
    """Face fluxes of edge_transport, sources of edge_sources (cell pairs,
    per volume), wall fluxes of the wall IDS, added to Table t.
    faces_ok: the run's b2pl.exe sends face arrays (guiface)."""
    sp = {_key(s): k for k, s in enumerate(species)}
    tr = (inventory or {}).get("transport")
    if tr:
        why = None if faces_ok else "the b2pl.exe of the run sends no " \
            "face arrays (guiface): rebuild it (gmake b25eirene)"
        root = tr["root"]
        base = ["model", tr["model"], "ggd", "T"]
        charges = [charge(s) for s in species]

        def add(key, group, text, path, comp_name, arrays, comp,
                electrons=False):
            if why:
                t.missing.append((text, why))
                return
            args = {"root": root, "path": base + path}
            if comp_name:
                args["comp"] = comp_name
            t.pairs.append(FacePair(key, group, text, args, arrays, comp,
                                    electrons=electrons))
        side = (("flux_pol", "poloidal", 0), ("flux_radial", "radial", 1))
        e = tr.get("electrons", {})
        for c, word, k in side:
            if "particles/" + c in e:
                if None in charges:
                    t.missing.append(("Electron %s particle flux" % word,
                                      "bundled charge states in the run "
                                      "(the electron flux of B2.5 needs "
                                      "their average charge)"))
                else:
                    add("tr/e/particles/" + c, "Particle fluxes",
                        "Electron %s particle flux density (m^{-2} s^{-1})"
                        % word, ["electrons", "particles", c], None, [],
                        k, True)
            if "energy/" + c in e:
                add("tr/e/energy/" + c, "Energy fluxes",
                    "Electron %s energy flux density (W m^{-2})" % word,
                    ["electrons", "energy", c], None, [("fhe", 0, 1.0)], k)
        for c, word, k in side:
            if c in tr.get("total_ion_energy", {}):
                add("tr/i/energy/" + c, "Energy fluxes",
                    "Ion %s energy flux density (W m^{-2})" % word,
                    ["total_ion_energy", c], None, [("fhi", 0, 1.0)], k)
        for ion in tr.get("ions", []):
            states = [(st, sp.get(_key(st["name"]))) for st in ion["states"]]
            for st, js in states:
                name = plain(st["name"])
                if js is None:
                    continue
                path = ["ion", ion["index"], "state", st["index"]]
                for c, word, k in side:
                    if "particles/" + c in st["fields"]:
                        add("tr/%s/particles/%s" % (name, c),
                            "Particle fluxes", "%s %s particle flux "
                            "density (m^{-2} s^{-1})" % (name, word),
                            path + ["particles", c], None,
                            [("fna", js, 1.0)], k)
                if "momentum/parallel" in st["fields"]:
                    add("tr/%s/momentum" % name, "Momentum fluxes",
                        "%s poloidal flux of parallel momentum (N m^{-2})"
                        % name, path + ["momentum", "flux"], "parallel",
                        [("fmo", js, 1.0)], 0)
            if states and all(js is not None for _, js in states):
                el = plain(ion["name"])
                for c, word, k in side:
                    if "particles/" + c in ion.get("fields", {}):
                        add("tr/%s/all/%s" % (el, c), "Particle fluxes",
                            "%s %s particle flux density, all charge "
                            "states (m^{-2} s^{-1})" % (el, word),
                            ["ion", ion["index"], "particles", c], None,
                            [("fna", js, 1.0) for _, js in states], k)
    so = (inventory or {}).get("sources")
    if so:
        root = so["root"]
        for kind in so["kinds"]:
            pos = kind["index"] + 1
            spec = SOURCES.get(pos)
            label = (spec[0] if spec else kind["name"].replace("_", " "))
            if spec is None:
                t.missing.append(("Sources: " + label, "recomputed by the "
                                  "writer, or no b2plot quantity"))
                continue
            if pos in EIRENE_KINDS and not eirene:
                t.missing.append(("Sources: " + label, "the run has no "
                                  "EIRENE output"))
                continue
            group = "Sources: " + label
            base = ["source", kind["index"], "ggd", "T"]
            parts = spec[1]
            for key, text, unit in (
                    ("electrons/particles", "Electron particle source",
                     SOURCE_UNITS["particles"]),
                    ("electrons/energy", "Electron energy source",
                     SOURCE_UNITS["energy"]),
                    ("total_ion_energy", "Ion energy source",
                     SOURCE_UNITS["energy"]),
                    ("current", "Charge source", SOURCE_UNITS["current"])):
                if key not in kind["fields"] or key not in parts:
                    continue
                f = SOURCE_SIGN.get((pos, key), 1.0)
                t.pairs.append(Pair(
                    "src/%d/%s" % (pos, key), group,
                    "%s, %s (%s)" % (text, label, unit),
                    [{"root": root, "path": base + key.split("/"),
                      "subset": 5}],
                    [(lab, col if col != "sum" else "sum", f)
                     for lab, col in parts[key]], per_volume=True))
            for ion in kind["ions"]:
                for st in ion["states"]:
                    js = sp.get(_key(st["name"]))
                    name = plain(st["name"])
                    if js is None:
                        continue
                    for key, word in (("particles", "particle source"),
                                      ("energy", "energy source"),
                                      ("momentum/parallel",
                                       "parallel momentum source")):
                        if key not in st["fields"] or key not in parts:
                            continue
                        args = {"root": root, "path": base + [
                            "ion", ion["index"], "state", st["index"],
                            key.split("/")[0]], "subset": 5}
                        if key == "momentum/parallel":
                            args["comp"] = "parallel"
                        t.pairs.append(Pair(
                            "src/%d/%s/%s" % (pos, name, key), group,
                            "%s %s, %s (%s)" % (name, word, label,
                                                SOURCE_UNITS[key]),
                            [args], [(parts[key], js, 1.0)],
                            per_volume=True))
    w = (inventory or {}).get("wall")
    if w:
        # the writer gives the n-th ion state of the wall IDS the fluxes of
        # B2.5 species n (fill_wall_data): right only where that species
        # is the state itself
        n = 0
        for ion in w["ions"]:
            for st in ion["states"]:
                n += 1
                name = plain(st["name"])
                if not st["fields"]:
                    continue
                if n >= len(species) or _key(species[n]) != _key(name):
                    t.missing.append(("%s wall fluxes" % name,
                                      "the writer filled them with those of "
                                      "B2.5 species %d (%s)" % (
                                          n, plain(species[n]) if
                                          n < len(species) else "none")))
                    continue
                if not faces_ok:
                    t.missing.append(("%s wall fluxes" % name, "the b2pl.exe "
                                      "of the run sends no face arrays"))
                    continue
                path = ["description_ggd", 0, "ggd", "T"]
                for key, arr, text, unit, sub in (
                        ("particles", "fna", "incident particle flux",
                         "m^{-2} s^{-1}", ["particle_fluxes"]),
                        ("kinetic", "fhm", "incident kinetic energy flux",
                         "W m^{-2}", ["energy_fluxes", "kinetic"]),
                        ("recombination", "fhp", "incident recombination "
                         "energy flux", "W m^{-2}",
                         ["energy_fluxes", "recombination"])):
                    if key not in st["fields"]:
                        continue
                    t.pairs.append(FacePair(
                        "wall/%s/%s" % (name, key), "Wall fluxes",
                        "%s %s (%s)" % (name, text, unit),
                        {"root": "wall", "path": path + sub + [
                            "ion", ion["index"], "state", st["index"],
                            "incident"]},
                        [(arr, n, 1.0)], 0, "outward", kind="wall"))
    return t


def _column(columns, label, name):
    names = [_key(c) for c in columns.get(label, [])]
    k = _key(name)
    return names.index(k) if k in names else None


def _neutrals(t, content, columns):
    """EIRENE atoms (dab2, tab2), molecules (dmb2, tmb2) and test ions
    (dib2, tib2) by name; fluid neutrals are B2.5 species (Ions)."""
    for neu in content.get("neutrals", []):
        for st in neu["states"]:
            name = plain(st["name"])
            for dens, temp in (("dab2", "tab2"), ("dmb2", "tmb2")):
                c = _column(columns, dens, name)
                if c is None:
                    continue
                for path, label, text in (
                        ("density", dens, "density (m^{-3})"),
                        ("temperature", temp, "temperature (eV)")):
                    if path in st["fields"]:
                        t.pairs.append(Pair(
                            "neutral/%s/%s" % (name, path), "Neutrals",
                            "%s %s" % (name, text),
                            [{"path": ["neutral", neu["index"], "state",
                                       st["index"], path]}],
                            [(label, c, 1.0)]))
                break
            else:
                if st["fields"]:
                    t.missing.append((name, "no EIRENE species of that "
                                            "name in the run"))
    for ion in content.get("ions", []):
        for st in ion["states"]:
            name = plain(st["name"])
            c = _column(columns, "dib2", name)
            if c is None:
                continue
            for path, label, text in (("density", "dib2", "density "
                                                          "(m^{-3})"),
                                      ("temperature", "tib2",
                                       "temperature (eV)")):
                if path in st["fields"]:
                    t.pairs.append(Pair(
                        "testion/%s/%s" % (name, path), "Neutrals",
                        "%s (test ion) %s" % (name, text),
                        [{"path": ["ion", ion["index"], "state",
                                   st["index"], path]}],
                        [(label, c, 1.0)]))


def _radiation(t, content, sp, columns):
    """Radiation per process and state (b2ra, b2br per B2.5 species;
    neutrad per EIRENE atom; ionrad per test ion, all per cell volume) and
    the total of the parts both sides have."""
    total_e, total_r = [], []
    for proc in content.get("radiation", []):
        p = proc["index"]
        if p not in RADIATION:
            continue
        label, what = RADIATION[p]
        for part in proc["parts"]:
            name = plain(part["name"])
            col = sp.get(_key(part["name"])) if p < 2 else \
                _column(columns, label, name)
            if col is None:
                t.missing.append(("%s %s" % (name, what),
                                  "no matching species in the run"))
                continue
            args = {"path": ["radiation", p, part["kind"], part["index"],
                             "state", part["state"], "emissivity"]}
            t.pairs.append(Pair("rad/%d/%s" % (p, name), "Radiation",
                                "%s, %s (W m^{-3})" % (name, what), [args],
                                [(label, col, 1.0)], per_volume=True))
            total_e.append(args)
            total_r.append((label, col, 1.0))
    if total_e:
        t.pairs.append(Pair("rad/total", "Radiation",
                               "Total radiated power density (W m^{-3})",
                               total_e, total_r, per_volume=True))
