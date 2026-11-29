"""The IMAS reader of solpsviewer: a process of its own, run by a Python
with IMAS-Python and imas_core (the SOLPS-ITER Python where install_imas
put them, or the Python of an IMAS module), so that the GUI needs neither
and a crash of the access layer never ends the GUI. Requests and answers
are JSON lines on stdin and stdout ({"id", "cmd", "args"} ->
{"id", "ok", "result" or "error"}); arrays travel as base64 .npy. Only the
standard library, numpy, imas and imas_core are used here.

Entries of both Data Dictionary major versions are read as they are stored
(lazy, without conversion): the fields read here have the same names in
DD3 and DD4 (only the species names, label in DD3, differ)."""

import base64
import io
import json
import os
import sys

import numpy as np

CELLS = 5                           # grid_subset identifier of all cells
IDS_NAMES = ("dataset_description", "summary", "edge_profiles",
             "edge_sources", "edge_transport", "radiation", "divertors",
             "wall", "equilibrium", "plasma_profiles", "plasma_sources",
             "plasma_transport", "core_profiles")
EMPTY_INT = -999999999


def _array(a):
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(a), allow_pickle=False)
    return {"__array__": base64.b64encode(buf.getvalue()).decode("ascii")}


def _json(obj):
    if isinstance(obj, np.ndarray):
        return _array(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    raise TypeError(type(obj).__name__)


def _text(node):
    try:
        return str(node.value) if hasattr(node, "value") else str(node)
    except Exception:
        return ""


def _name(item):
    """name (DD4, DD3 >= 3.42) or label (older DD3) of a species."""
    for attr in ("name", "label"):
        try:
            v = getattr(item, attr)
        except AttributeError:
            continue
        t = _text(v).strip()
        if t:
            return t
    return ""


def _float(node):
    try:
        v = np.asarray(node.value if hasattr(node, "value") else node,
                       float)
    except Exception:
        return None
    return v


def _scalar(node):
    v = _float(node)
    return float(v.ravel()[0]) if v is not None and v.size else None


# ----------------------------------------------------------------- MDSplus
def _patch_scalar_reads():
    """IMAS-Core's MDSplus backend writes two sizes for a scalar or a
    string (disassembleData: retDims[0] and retDims[1]) where imas_core
    passes room for one: on macOS arm64 the second overwrites the data
    pointer and the read crashes. Scalars and strings are read here with
    room for 64 sizes, through the same al_read_data of the access layer
    library imas_core loaded; everything else as IMAS-Python reads it."""
    import ctypes
    import glob
    import imas_core
    from imas_core import imasdef
    from imas.backends.imas_core import imas_interface
    here = os.path.dirname(imas_core.__file__)
    lib = None
    for folder in (os.path.join(here, os.pardir, "imas_core.libs"), here):
        for pattern in ("libal.5.dylib", "libal.dylib", "libal.so.5",
                        "libal.so", "libal*.dylib", "libal*.so*"):
            found = sorted(glob.glob(os.path.join(folder, pattern)))
            if found:
                lib = found[0]
                break
        if lib:
            break
    if lib is None:
        return False
    al = ctypes.CDLL(lib)

    class Status(ctypes.Structure):
        _fields_ = [("code", ctypes.c_int), ("message", ctypes.c_char * 256)]
    al.al_read_data.restype = Status
    al.al_read_data.argtypes = [ctypes.c_int, ctypes.c_char_p,
                                ctypes.c_char_p,
                                ctypes.POINTER(ctypes.c_void_p),
                                ctypes.c_int, ctypes.c_int,
                                ctypes.POINTER(ctypes.c_int)]
    libc = ctypes.CDLL(None)
    kinds = {imasdef.INTEGER_DATA: ctypes.c_int,
             imasdef.DOUBLE_DATA: ctypes.c_double,
             imasdef.CHAR_DATA: ctypes.c_char}
    ll = imas_interface.ll_interface
    original = ll.read_data

    def read_data(ctx, path, timebase, datatype, dim):
        string = datatype == imasdef.CHAR_DATA and dim == 1
        if not (dim == 0 and datatype in kinds) and not string:
            return original(ctx, path, timebase, datatype, dim)
        size = (ctypes.c_int * 64)()
        if string:
            ptr = ctypes.c_void_p()
        else:
            val = kinds[datatype]()
            ptr = ctypes.c_void_p(ctypes.addressof(val))
        st = al.al_read_data(ctx, path.encode(), timebase.encode(),
                             ctypes.byref(ptr), datatype, dim, size)
        if st.code < 0:
            raise RuntimeError(st.message.decode(errors="replace"))
        if not string:
            v = val.value
            return st.code, v.decode() if isinstance(v, bytes) else v
        if not ptr.value or size[0] <= 0:
            return st.code, ""
        text = ctypes.string_at(ptr, size[0]).decode("utf-8", "replace")
        libc.free(ptr)
        return st.code, text

    ll.read_data = read_data
    return True


# ------------------------------------------------------------------ reader
class Reader:
    def __init__(self):
        self.entry = None
        self.uri = None
        self.cache = {}             # (ids, occurrence) -> lazy IDS
        self.positions = {}         # subset -> its place in the last list
        self.patched = False

    # requests
    def probe(self):
        import imas
        import imas_core
        from imas_core import _al_lowlevel as ll, imasdef
        backends = {}
        for be in ("hdf5", "mdsplus", "uda"):
            try:
                ll.al_begin_dataentry_action(
                    "imas:%s?path=/nonexistent_solpsviewer_probe/1" % be,
                    imasdef.OPEN_PULSE)
                backends[be] = True
            except Exception as err:
                backends[be] = "not available" not in str(err)
        return {"imas": getattr(imas, "__version__", "?"),
                "imas_core": getattr(imas_core, "__version__", "?"),
                "dd": imas.IDSFactory().version, "backends": backends,
                "python": sys.executable}

    def open(self, uri):
        import imas
        self.close()
        if uri.startswith("imas:mdsplus") and not self.patched:
            self.patched = _patch_scalar_reads()
        self.entry = imas.DBEntry(uri, "r")
        self.uri = uri
        out = {}
        for name in IDS_NAMES:
            try:
                occ = [int(o) for o in self.entry.list_all_occurrences(name)]
            except Exception:
                occ = []
            for o in occ:
                try:
                    ids = self._ids(name, o)
                    vp = ids.ids_properties.version_put
                    info = {"dd": _text(vp.data_dictionary),
                            "al": _text(vp.access_layer),
                            "comment": _text(ids.ids_properties.comment),
                            "date": _text(ids.ids_properties.creation_date),
                            "code": _text(ids.code.name),
                            "version": _text(ids.code.version)}
                    try:
                        info["times"] = np.asarray(ids.time, float)
                    except Exception:
                        info["times"] = np.zeros(0)
                    out["%s/%d" % (name, o) if o else name] = info
                except Exception as err:
                    out["%s/%d" % (name, o) if o else name] = {
                        "error": str(err)}
        return out

    def close(self):
        if self.entry is not None:
            try:
                self.entry.close()
            except Exception:
                pass
        self.entry, self.uri, self.cache = None, None, {}
        self.positions = {}

    def _ids(self, name, occurrence=0):
        key = (name, occurrence)
        if key not in self.cache:
            self.cache[key] = self.entry.get(name, occurrence, lazy=True,
                                             autoconvert=False)
        return self.cache[key]

    def _profiles(self, args):
        """The IDS of the plasma profiles: edge_profiles, else (DD4
        entries that fill only it) plasma_profiles."""
        name = args.get("ids", "edge_profiles")
        return self._ids(name, int(args.get("occurrence", 0)))

    def _named(self, kind, args):
        """edge_<kind>, else plasma_<kind> (DD4 entries of other codes),
        None when the entry has neither."""
        name = args.get(kind)
        if name:
            return self._ids(name, int(args.get("occurrence", 0)))
        return None

    def _subset(self, quantity, sub, comp=None):
        """The values of a GGD quantity on grid subset sub, or None. The
        writers keep the subsets of every quantity in one order: the place
        found last for sub is tried first (one read instead of many)."""
        try:
            items = list(quantity)
        except TypeError:
            return None
        pos = self.positions.get(sub)
        order = list(range(len(items)))
        if pos is not None and pos < len(items):
            order.remove(pos)
            order.insert(0, pos)
        for k in order:
            q = items[k]
            try:
                if int(q.grid_subset_index) != sub:
                    continue
                v = np.asarray(getattr(q, comp or "values"), float)
            except Exception:
                continue
            if v.size:
                self.positions[sub] = k
                return v
        return None

    def _node(self, args):
        """The node of path (a list from the IDS root; the string "T"
        stands for the time slice) of IDS args["root"]."""
        node = self._ids(args["root"], int(args.get("occurrence", 0)))
        t = int(args.get("slice", 0))
        for p in args["path"]:
            p = t if p == "T" else p
            node = node[p] if isinstance(p, int) else getattr(node, p)
        return node

    def values(self, args):
        """Values of one GGD quantity on one grid subset (in the order of
        its elements): root, path, subset, comp (vector component)."""
        return self._subset(self._node(args), int(args["subset"]),
                            args.get("comp"))

    def _subset_cells(self, quantity, comp=None):
        """The values of a GGD quantity on the cells subset, or None."""
        return self._subset(quantity, CELLS, comp)

    def content(self, args):
        """What the profiles and radiation of a time slice hold: the
        species (names, element, charge states) and, for each field the
        GUI can compare, whether it has values on the cells."""
        t = int(args.get("slice", 0))
        ep = self._profiles(args)
        out = {"ids": args.get("ids", "edge_profiles"), "fields": [],
               "ions": [], "neutrals": [], "radiation": []}
        if len(ep.ggd) <= t:
            return out
        g = ep.ggd[t]
        have = out["fields"]
        for key, q in (("electrons/density", g.electrons.density),
                       ("electrons/temperature", g.electrons.temperature),
                       ("t_i_average", g.t_i_average), ("zeff", g.zeff),
                       ("phi_potential", g.phi_potential),
                       ("n_i_total_over_n_e", g.n_i_total_over_n_e),
                       ("pressure_thermal", g.pressure_thermal)):
            if self._subset_cells(q) is not None:
                have.append(key)
        for i, ion in enumerate(g.ion):
            el = ion.element[0] if len(ion.element) else None
            rec = {"index": i, "name": _name(ion),
                   "z_n": float(el.z_n) if el is not None else 0.0,
                   "a": float(el.a) if el is not None else 0.0,
                   "density": self._subset_cells(ion.density) is not None,
                   "states": []}
            for k, st in enumerate(ion.state):
                rec["states"].append({
                    "index": k, "name": _name(st),
                    "z_min": float(st.z_min), "z_max": float(st.z_max),
                    "fields": [f for f, q, c in (
                        ("density", st.density, None),
                        ("temperature", st.temperature, None),
                        ("z_average", st.z_average, None),
                        ("z_square_average", st.z_square_average, None),
                        ("velocity/parallel", st.velocity, "parallel"))
                        if self._subset_cells(q, c) is not None]})
            out["ions"].append(rec)
        for j, neu in enumerate(g.neutral):
            rec = {"index": j, "name": _name(neu),
                   "density": self._subset_cells(neu.density) is not None,
                   "states": []}
            for k, st in enumerate(neu.state):
                rec["states"].append({
                    "index": k, "name": _name(st),
                    "fields": [f for f, q in (("density", st.density),
                                              ("temperature",
                                               st.temperature))
                               if self._subset_cells(q) is not None]})
            out["neutrals"].append(rec)
        try:
            rad = self._ids("radiation", int(args.get("occurrence", 0)))
            for p, proc in enumerate(rad.process):
                if len(proc.ggd) <= t:
                    continue
                rg = proc.ggd[t]
                rec = {"index": p, "name": _text(proc.identifier.name),
                       "description": _text(proc.identifier.description),
                       "parts": []}
                for kind in ("ion", "neutral"):
                    for i, part in enumerate(getattr(rg, kind)):
                        for k, st in enumerate(part.state):
                            if self._subset_cells(st.emissivity) is not None:
                                rec["parts"].append(
                                    {"kind": kind, "index": i, "state": k,
                                     "name": _name(st) or _name(part)})
                out["radiation"].append(rec)
        except Exception:
            pass
        return out

    def _present(self, quantity, subsets, comp=None):
        """The first of subsets on which the quantity has values, or 0."""
        for sub in subsets:
            if self._subset(quantity, sub, comp) is not None:
                return sub
        return 0

    def inventory(self, args):
        """What the transport, sources and wall IDSs of a time slice hold,
        as the GUI compares them: the face fluxes of edge_transport (or
        plasma_transport), the source kinds of edge_sources (or
        plasma_sources) on the cells, the ion fluxes of the wall IDS; each
        field with the subset that holds it."""
        t = int(args.get("slice", 0))
        parts = args.get("parts") or ("transport", "sources", "wall")
        out = {"transport": None, "sources": None, "wall": None}
        faces = (2, 3, 4, 13, 14)
        tr = self._named("transport", args) if "transport" in parts \
            else None
        if tr is not None and len(tr.model) and len(tr.model[0].ggd) > t:
            g = tr.model[0].ggd[t]
            rec = {"root": args["transport"], "model": 0,
                   "model_name": _text(tr.model[0].identifier.name),
                   "electrons": {}, "total_ion_energy": {}, "ions": []}
            for part, node in (("particles", g.electrons.particles),
                               ("energy", g.electrons.energy)):
                for c in ("flux_pol", "flux_radial"):
                    sub = self._present(getattr(node, c), faces)
                    if sub:
                        rec["electrons"]["%s/%s" % (part, c)] = sub
            for c in ("flux_pol", "flux_radial"):
                sub = self._present(getattr(g.total_ion_energy, c), faces)
                if sub:
                    rec["total_ion_energy"][c] = sub
            for i, ion in enumerate(g.ion):
                irec = {"index": i, "name": _name(ion), "fields": {},
                        "states": []}
                for c in ("flux_pol", "flux_radial"):
                    sub = self._present(getattr(ion.particles, c), faces)
                    if sub:
                        irec["fields"]["particles/" + c] = sub
                for k, st in enumerate(ion.state):
                    srec = {"index": k, "name": _name(st), "fields": {}}
                    for c in ("flux_pol", "flux_radial"):
                        sub = self._present(getattr(st.particles, c), faces)
                        if sub:
                            srec["fields"]["particles/" + c] = sub
                    sub = self._present(st.momentum.flux, faces, "parallel")
                    if sub:
                        srec["fields"]["momentum/parallel"] = sub
                    irec["states"].append(srec)
                rec["ions"].append(irec)
            out["transport"] = rec
        so = self._named("sources", args) if "sources" in parts else None
        if so is not None:
            rec = {"root": args["sources"], "kinds": []}
            wanted = args.get("kinds")      # positions from 1 read
            for k, src in enumerate(so.source):
                if len(src.ggd) <= t:
                    continue
                g = src.ggd[t]
                krec = {"index": k, "id": int(src.identifier.index)
                        if src.identifier.index.has_value else 0,
                        "name": _text(src.identifier.name), "fields": {},
                        "ions": [], "read": True}
                if wanted is not None and k + 1 not in wanted:
                    krec["read"] = False    # listed, its arrays not read
                    rec["kinds"].append(krec)
                    continue
                for key, node, c in (
                        ("electrons/particles", g.electrons.particles, None),
                        ("electrons/energy", g.electrons.energy, None),
                        ("total_ion_energy", g.total_ion_energy, None),
                        ("current", g.current, None)):
                    if self._subset(node, CELLS, c) is not None:
                        krec["fields"][key] = CELLS
                for i, ion in enumerate(g.ion):
                    # what the first state of the ion holds (not zero):
                    # the writers fill every state alike (one read per
                    # part instead of one per state: much faster)
                    irec = {"index": i, "name": _name(ion), "states": []}
                    have = {}
                    if len(ion.state):
                        st = ion.state[0]
                        for key, node, c in (
                                ("particles", st.particles, None),
                                ("energy", st.energy, None),
                                ("momentum/parallel", st.momentum,
                                 "parallel")):
                            v = self._subset(node, CELLS, c)
                            if v is not None and np.any(v):
                                have[key] = CELLS
                    for kk, st in enumerate(ion.state):
                        irec["states"].append({"index": kk,
                                               "name": _name(st),
                                               "fields": dict(have)})
                    krec["ions"].append(irec)
                rec["kinds"].append(krec)
            out["sources"] = rec
        try:
            if "wall" not in parts:
                return out
            w = self._ids("wall", int(args.get("occurrence", 0)))
            dg = w.description_ggd[0]
            if len(dg.ggd) > t:
                g = dg.ggd[t]
                rec = {"root": "wall", "ions": []}
                targets = (13, 14)
                for i, ion in enumerate(g.particle_fluxes.ion):
                    irec = {"index": i, "name": _name(ion), "states": []}
                    for kk, st in enumerate(ion.state):
                        srec = {"index": kk, "name": _name(st), "fields": {}}
                        for key, node in (
                                ("particles", st.incident),
                                ("kinetic", g.energy_fluxes.kinetic.ion[i]
                                 .state[kk].incident
                                 if i < len(g.energy_fluxes.kinetic.ion) and
                                 kk < len(g.energy_fluxes.kinetic.ion[i]
                                          .state) else None),
                                ("recombination",
                                 g.energy_fluxes.recombination.ion[i]
                                 .state[kk].incident
                                 if i < len(g.energy_fluxes.recombination
                                            .ion) and
                                 kk < len(g.energy_fluxes.recombination
                                          .ion[i].state) else None)):
                            if node is None:
                                continue
                            sub = self._present(node, targets)
                            if sub:
                                srec["fields"][key] = sub
                        irec["states"].append(srec)
                    rec["ions"].append(irec)
                out["wall"] = rec
        except Exception:
            pass
        return out

    def cells(self, args):
        """Values on the cells subset of one field: path a list of
        attribute names and indices from ggd[slice] of the profiles (or of
        radiation.process[p].ggd[slice] with "radiation")."""
        t = int(args.get("slice", 0))
        path = list(args["path"])
        if path[0] == "radiation":
            node = self._ids("radiation", int(args.get("occurrence", 0)))
            node = node.process[int(path[1])].ggd[t]
            path = path[2:]
        else:
            node = self._profiles(args).ggd[t]
        comp = args.get("comp")
        for p in path:
            node = node[p] if isinstance(p, int) else getattr(node, p)
        return self._subset_cells(node, comp)

    def grid(self, args):
        """The grid of a time slice: nodes (R, Z), the cells with their
        nodes and faces (cells with nodes only: the internal ones), the
        faces with their nodes, classical indices, the subsets used."""
        ep = self._profiles(args)
        t = int(args.get("slice", 0))
        g = ep.grid_ggd[min(t, len(ep.grid_ggd) - 1)]
        sp = g.space[0]
        dims = sp.objects_per_dimension
        nodes = np.array([[float(o.geometry[0]), float(o.geometry[1])]
                          for o in dims[0].object])
        faces = [np.asarray(o.nodes, int) for o in dims[1].object]
        cell_nodes, cell_faces, ixy = [], [], []
        for o in dims[2].object:
            n = np.asarray(o.nodes, int)
            cell_nodes.append(n)
            cell_faces.append(np.array([int(b.index) for b in o.boundary],
                                       int))
            geo = np.asarray(o.geometry, float)
            ixy.append(geo[:2] if geo.size >= 2 else [-2.0, -2.0])

        def flat(rows):
            lens = np.array([len(r) for r in rows], int)
            return (np.concatenate(rows) if len(rows) and lens.sum()
                    else np.zeros(0, int)), lens
        cn, cl = flat(cell_nodes)
        cf, cfl = flat(cell_faces)
        fn, fl = flat(faces)
        subsets = {}
        for s in g.grid_subset:
            idx = int(s.identifier.index)
            subsets[str(idx)] = np.array(
                [int(el.object[0].index) for el in s.element], int)
        # B2.5 writes the projected areas and the area of each face
        # (edge_areas: S |Qalf0|, S |Qalf1|, S) and the volume of each cell
        # (third of its geometry)
        fgeo = np.full((len(faces), 3), np.nan)
        for k, o in enumerate(dims[1].object):
            v = np.asarray(o.geometry, float)
            fgeo[k, :min(3, v.size)] = v[:3]
        vol = np.array([np.asarray(o.geometry, float)[2]
                        if len(o.geometry) > 2 else np.nan
                        for o in dims[2].object])
        content = [_text(dims[k].geometry_content.name)
                   for k in range(min(3, len(dims)))]
        return {"identifier": _text(g.identifier.name),
                "identifier_index": int(g.identifier.index),
                "nodes": nodes, "cell_nodes": cn, "cell_lens": cl,
                "cell_faces": cf, "cell_face_lens": cfl,
                "face_nodes": fn, "face_lens": fl,
                "ixy": np.array(ixy, float), "subsets": subsets,
                "face_geometry": fgeo,
                "cell_volume": vol, "geometry_content": content}

    def summary(self, args):
        """The scalars the GUI compares: summary (separatrix at the outer
        midplane, the divertor targets, global and SOL
        powers), divertors (the power split of each target) and the global
        quantities of the wall; each value None when not in the entry."""
        t = int(args.get("slice", 0))
        out = {"separatrix": {}, "targets": [],
               "global": {}, "divertors": [], "wall": {},
               "boundary_type": None}

        def at(node):
            v = _float(node)
            return float(v[t]) if v is not None and v.size > t and \
                np.isfinite(v[t]) and v[t] > -9e40 else None

        def value(node, key):
            try:
                n = getattr(node, key)
                return at(n.value if hasattr(n, "value") else n)
            except Exception:
                return None

        def elements(node):
            out_ = {}
            try:
                ni = node.n_i
            except AttributeError:
                return out_
            for child in ni:
                name = child.metadata.name
                v = at(child.value) if hasattr(child, "value") else None
                if v is not None:
                    out_[name] = v
            return out_
        if "summary" in (args.get("have") or ["summary"]):
            try:
                sm = self._ids("summary", int(args.get("occurrence", 0)))
            except Exception:
                sm = None
        else:
            sm = None
        if sm is not None:
            rec = out["separatrix"]
            for k in ("t_e", "n_e", "t_i_average", "zeff", "n_i_total"):
                rec[k] = value(sm.local.separatrix, k)
            rec["n_i"] = elements(sm.local.separatrix)
            try:
                targets = sm.local.divertor_target
            except AttributeError:
                targets = sm.local.divertor_plate
            for tg in targets:
                rec = {"name": _text(tg.name.value if hasattr(tg.name,
                                                               "value")
                                     else tg.name)}
                for k in ("t_e", "n_e", "t_i_average", "zeff", "n_i_total",
                          "flux_expansion"):
                    rec[k] = value(tg, k)
                rec["n_i"] = elements(tg)
                out["targets"].append(rec)
            for k in ("power_loss", "power_radiated_outside_lcfs"):
                out["global"][k] = value(sm.global_quantities, k)
            out["global"]["sol_power_radiated"] = value(
                sm.scrape_off_layer, "power_radiated")
            try:
                v = _float(sm.boundary.type.value)
                out["boundary_type"] = int(v[t]) if v is not None and \
                    v.size > t else None
            except Exception:
                pass

        def data(node, key):
            try:
                n = getattr(node, key)
                return at(n.data if hasattr(n, "data") else n)
            except Exception:
                return None
        keys = ("power_conducted", "power_convected", "power_currents",
                "power_recombination_plasma", "current_incident",
                "power_neutrals", "power_recombination_neutrals",
                "power_incident", "power_radiated", "power_flux_peak",
                "wetted_area", "flux_expansion")
        try:
            dv = self._ids("divertors", int(args.get("occurrence", 0)))
            for d in dv.divertor:
                drec = {"name": _text(d.name), "targets": []}
                for tg in d.target:
                    rec = {"name": _text(tg.name)}
                    for k in keys:
                        rec[k] = data(tg, k)
                    drec["targets"].append(rec)
                out["divertors"].append(drec)
        except Exception:
            pass
        try:
            w = self._ids("wall", int(args.get("occurrence", 0)))
            gq = w.global_quantities
            for k in ("power_incident", "power_conducted", "power_convected",
                      "power_currents", "power_recombination_plasma",
                      "power_neutrals", "power_radiated",
                      "power_recombination_neutrals"):
                out["wall"][k] = value(gq, k)
            out["wall"]["first_wall_power_flux_peak"] = data(
                w, "first_wall_power_flux_peak")
        except Exception:
            pass
        return out

    def equilibrium(self, args):
        """psi on the (R, Z) map of the equilibrium IDS with the axis and
        boundary values (psi_N = (psi - axis) / (boundary - axis) holds in
        any COCOS), the magnetic axis and the vacuum field b0 r0; None
        without a usable map."""
        t = int(args.get("slice", 0))
        try:
            eq = self._ids("equilibrium", int(args.get("occurrence", 0)))
        except Exception:
            return None
        if not len(eq.time_slice):
            return None
        ts = eq.time_slice[min(t, len(eq.time_slice) - 1)]
        gq = ts.global_quantities
        pa, pb = _float(gq.psi_axis), _float(gq.psi_boundary)
        if pa is None or pb is None or not pa.size or not pb.size:
            return None
        pa, pb = float(pa), float(pb)
        if not (np.isfinite(pa) and np.isfinite(pb)) or pa == pb or \
                abs(pa) > 9e40 or abs(pb) > 9e40:
            return None
        for p2 in ts.profiles_2d:
            try:
                if int(p2.grid_type.index) != 1:     # rectangular
                    continue
                r = np.asarray(p2.grid.dim1, float)
                z = np.asarray(p2.grid.dim2, float)
                psi = np.asarray(p2.psi, float)
            except Exception:
                continue
            if psi.shape != (len(r), len(z)) or len(r) < 3 or len(z) < 3:
                continue
            out = {"r": r, "z": z, "psi": psi, "psi_axis": pa,
                   "psi_boundary": pb,
                   "axis": [_scalar(gq.magnetic_axis.r),
                            _scalar(gq.magnetic_axis.z)],
                   "b0": None, "r0": None}
            try:
                b0 = _float(eq.vacuum_toroidal_field.b0)
                out["b0"] = float(b0[min(t, b0.size - 1)])
                out["r0"] = float(eq.vacuum_toroidal_field.r0)
            except Exception:
                pass
            return out
        return None


def main():
    import logging
    logging.disable(logging.WARNING)
    reader = Reader()
    out = sys.stdout
    sys.stdout = sys.stderr         # stray prints of the libraries
    for line in sys.stdin:
        try:
            req = json.loads(line)
        except ValueError:
            continue
        ident = req.get("id")
        try:
            result = getattr(reader, req["cmd"])(**(
                {"uri": req["args"]["uri"]} if req["cmd"] == "open" else
                {} if req["cmd"] in ("probe", "close") else
                {"args": req.get("args", {})}))
            reply = {"id": ident, "ok": True, "result": result}
        except Exception as err:
            reply = {"id": ident, "ok": False,
                     "error": "%s: %s" % (type(err).__name__, err)}
        out.write(json.dumps(reply, default=_json) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
